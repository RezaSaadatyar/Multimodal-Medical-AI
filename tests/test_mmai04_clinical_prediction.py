# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Focused synthetic scientific checks; never execute full notebooks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

SRC = (Path(__file__).resolve().parents[1]
       / 'multimodal_clinical_prediction_decision_modelling/code/src')
sys.path.insert(0, str(SRC))

from clinical_tasks import (simulate_clinical, govern_features, group_split,
                            attach_split, validate_split, FEATURES, MASKS,
                            save_table, save_json, load_clinical, task_spec)
from clinical_evaluation import (binary_metrics, regression_metrics,
                                 fit_calibration, apply_calibration,
                                 select_threshold, records, summarise,
                                 validate_predictions, paired_brier_difference,
                                 grouped_bootstrap_brier, decision_curve,
                                 risk_coverage, calibration_bins)
from risk_models import oversample
from multimodal_models import ClinicalFusion, scaled_arrays, fit_head
from survival import (km_curve, step_at, cumulative_incidence, landmark,
                      simulate_survival, cox_breslow, cox_survival, hazard_loss,
                      harrell_c, horizon_metrics, neural_survival, HORIZONS)
from multitask import simulate_events, prepare_tokens, ClinicalTransformer, masked_loss
from feature_acquisition import (simulate_acquisition, RevealModel, entropy,
                                 allowed, episode, train_bandit, COSTS)


@pytest.fixture(scope='module')
def clinical():
    f = simulate_clinical(80, seed=42)
    return attach_split(f, group_split(f))


def test_future_release_and_invalid_order_are_ineligible():
    f = simulate_clinical(4)
    f.loc[0, 'tabular_released_h'] = 1
    f.loc[1, 'tabular_released_h'] = f.loc[1, 'tabular_measured_h'] - 1
    g = govern_features(f)
    assert not g.loc[:1, 'tabular_available'].any()
    assert g.loc[:1, FEATURES['tabular']].isna().all().all()


def test_unknown_labels_preserved():
    f = simulate_clinical(4)
    f.loc[0, 'target'] = np.nan
    assert pd.isna(govern_features(f).loc[0, 'target'])


def test_group_split_disjoint_and_reordered_alignment(clinical):
    split = clinical[['record_id', 'patient_id', 'split']]
    validate_split(split)
    shuffled = split.sample(frac=1, random_state=4)
    assert attach_split(clinical.drop(columns='split'), shuffled).split.equals(clinical.split)
    bad = split.copy()
    bad.loc[bad.index[0], 'split'] = {'train':'test','test':'train','validation':'train'}[bad.split.iloc[0]]
    with pytest.raises(ValueError, match='overlap'):
        validate_split(bad)


def test_wrong_patient_key_rejected(clinical):
    split = clinical[['record_id','patient_id','split']].copy()
    split.loc[0,'patient_id'] = 'wrong'
    with pytest.raises(ValueError, match='alignment'):
        attach_split(clinical.drop(columns='split'), split)


def test_train_only_modality_scaling(clinical):
    x,m,stats = scaled_arrays(clinical)
    changed = clinical.copy()
    changed.loc[changed.split=='test',FEATURES['tabular']] += 1000
    _,_,after = scaled_arrays(changed)
    assert stats == after
    assert np.all(x[~m] == 0)


def test_balanced_resample_does_not_mutate_original():
    x = np.arange(10).reshape(5,2);y=np.array([0,0,0,1,1])
    before=x.copy();xx,yy=oversample(x,y)
    assert np.array_equal(x,before) and np.bincount(yy).tolist()==[3,3]
    assert len(xx)==6


def test_metric_known_example_and_undefined():
    d=binary_metrics([0,0,1,1],[.1,.7,.4,.9],.5)
    assert (d['tn'],d['fp'],d['fn'],d['tp'])==(1,1,1,1)
    assert d['recall']==d['specificity']==.5
    assert np.isclose(d['brier'],(.01+.49+.36+.01)/4)
    assert np.isnan(binary_metrics([0,0],[.1,.2])['auroc'])
    assert np.isclose(regression_metrics([1,3],[2,3])['mae'],.5)


def test_probability_calibration_and_threshold():
    y=np.array([0,0,1,1]);p=np.array([.1,.2,.8,.9])
    config=fit_calibration(y,p);cal=apply_calibration(p,config)
    th=select_threshold(y,cal)
    assert np.all((cal>=0)&(cal<=1)) and np.array_equal(cal>=th,y.astype(bool))
    with pytest.raises(ValueError):fit_calibration([0,0],[.1,.2])


def test_prediction_contract_and_paired_uncertainty(clinical):
    f=clinical.query("split == 'test'").dropna(subset=['target'])
    a=records(f,'a',np.full(len(f),.2),np.full(len(f),.2),.5)
    b=records(f,'b',np.full(len(f),.2),np.full(len(f),.2),.5)
    table=pd.concat([a,b],ignore_index=True);validate_predictions(table)
    assert len(summarise(table))==2
    assert paired_brier_difference(a,b)==(0.,0.,0.)
    lo,hi=grouped_bootstrap_brier(a);assert 0<=lo<=hi<=1
    with pytest.raises(ValueError):paired_brier_difference(a.iloc[:-1],b)
    with pytest.raises(ValueError, match="evaluation contexts"):
        paired_brier_difference(a, b.assign(cohort="simulated_shift"))

    invalid_threshold = a.copy()
    invalid_threshold.loc[invalid_threshold.index[0], "threshold"] = np.nan
    with pytest.raises(ValueError, match="target or threshold"):
        validate_predictions(invalid_threshold)

    bad=pd.concat([a,a]);
    with pytest.raises(ValueError,match='Duplicate'):validate_predictions(bad)


def test_decision_curve_and_coverage_known_examples():
    y=[0,1];p=[.1,.9]
    assert decision_curve(y,p,[.5]).model.iloc[0]==.5
    assert risk_coverage(y,p).iloc[0].error==0
    assert calibration_bins(y,p).n.sum()==2


@pytest.mark.parametrize('kind',['tabular','image','ecg','text','concat','gated','attention'])
def test_fusion_forward_backward_and_mask(kind):
    torch.manual_seed(4);net=ClinicalFusion(kind);net.eval()
    x=torch.randn(3,4,4,requires_grad=True);mask=torch.ones(3,4,dtype=torch.bool)
    if kind in ['concat','gated','attention']:
        mask[:,2]=False
        changed=x.detach().clone();changed[:,2]=100000
        assert torch.allclose(net(x,mask),net(changed,mask),atol=1e-6)
    z=net(x,mask);assert z.shape==(3,) and torch.isfinite(z).all()
    z.sum().backward();assert x.grad is not None


def test_all_missing_fusion_rejected():
    with pytest.raises(ValueError):ClinicalFusion('gated')(torch.zeros(1,4,4),torch.zeros(1,4,dtype=torch.bool))


def test_km_and_competing_incidence_analytic():
    t=np.array([1.,2.,3.,4.]);status=np.array([1,0,2,0])
    km=km_curve(t,status>0);assert step_at(km,3.)==.375
    cif=cumulative_incidence(t,status)
    assert np.allclose(cif[['survival','cif_1','cif_2']].sum(1),1)
    assert np.isclose(cif.cif_1.iloc[-1],.25)
    assert np.isclose(cif.cif_2.iloc[-1],.375)


def test_survival_landmark_and_cox_monotonic():
    f=simulate_survival(70);tr=f.query("split == 'train'")
    x=tr[['x0','x1','x2','x3']].to_numpy();t=tr.time.to_numpy();e=tr.event.to_numpy()
    b,bt,bh=cox_breslow(x,t,e)
    s=cox_survival(x,b,bt,bh,HORIZONS)
    assert np.all(np.diff(s,axis=1)<=1e-8)
    lm=landmark(tr,2.);assert (lm.time>0).all() and len(lm)<=len(tr)


def test_discrete_hazard_censoring_analytic():
    logits=torch.zeros(2,2,requires_grad=True)
    loss=hazard_loss(logits,[1.5,1.5],[True,False],[1.,2.])
    assert np.isclose(float(loss.detach()),1.5*np.log(2))
    loss.backward();assert logits.grad[1,1]==0
    # Event exactly at interval edge contributes event, not survival in that bin.
    assert np.isclose(float(hazard_loss(torch.zeros(1,2),[1.],[True],[1.,2.])),np.log(2))


def test_ipcw_reference_and_unknown_censor():
    t=np.array([1.,3.,4.]);e=np.array([True,False,True]);s=np.array([.2,.8,.9])
    # No training censoring before h; all known cases/controls contribute.
    d=horizon_metrics(t,e,s,2.,[1.,3.,4.],[True,True,True])
    assert np.isclose(d['brier_ipcw'],(.2**2+.2**2+.1**2)/3)
    assert d['auc_dynamic']==1 and harrell_c([1,2],[True,True],[.8,.1])==1
    d=horizon_metrics([1,1.5,4],[True,False,True],[.2,.5,.9],2.,[1,3,4],[True,True,True])
    assert d['unknown']==1 and d['controls']==1


def test_transformer_token_time_and_padding():
    f,events=simulate_events(30);arrays,cfg=prepare_tokens(f,events)
    c,v,t,m=arrays
    assert np.all(t[m]<=0) and np.all(c[~m]==0)
    net=ClinicalTransformer(2);net.eval();tensors=[torch.as_tensor(a[:4]) for a in arrays]
    z=net(*tensors);assert z.shape==(4,2)
    changed=tensors[1].clone();changed[~tensors[3]]=1000
    assert torch.allclose(z,net(tensors[0],changed,tensors[2],tensors[3]),atol=1e-6)


def test_masked_loss_and_empty_batch():
    z=torch.zeros(1,2,requires_grad=True);y=torch.tensor([[1.,float('nan')]])
    loss=masked_loss(z,y,~y.isnan(),[1.,2.]);loss.backward()
    assert np.isclose(float(loss.detach()),np.log(2)) and z.grad[0,1]==0
    z=torch.zeros(1,2,requires_grad=True);y=torch.full((1,2),float('nan'))
    loss=masked_loss(z,y,~y.isnan(),[1.,1.]);loss.backward()
    assert loss.item()==0 and torch.all(z.grad==0)


def test_reveal_policy_budget_and_observability():
    f=simulate_acquisition(80);tr=f.query("split == 'train'")
    features=[f'f{i}' for i in range(len(COSTS))]
    model=RevealModel(tr[features].to_numpy(),tr.target.to_numpy())
    state=np.full(len(COSTS),-1)
    assert np.isclose(entropy(.5),1.)
    assert np.isclose(model.posterior(state),model.prior)
    assert all(model.information_gain(state,j)>=-1e-9 for j in range(len(COSTS)))
    for name in ['fixed','random','greedy_information','greedy_utility']:
        result=episode(np.ones(len(COSTS),int),name,3.,model,np.random.default_rng(3))
        rev=[q for q in result if q['action']=='reveal']
        assert len({q['feature'] for q in rev})==len(rev)
        assert sum(q['cost'] for q in rev)<=3.
        assert result[-1]['action'] in ('stop','abstain')
    # The first action cannot depend on values that are still hidden.
    a=episode(np.zeros(len(COSTS),int),'greedy_information',4.,model,np.random.default_rng(4))
    b=episode(np.ones(len(COSTS),int),'greedy_information',4.,model,np.random.default_rng(4))
    assert a[0]['feature']==b[0]['feature']


def test_contextual_reward_small_fixture():
    f=simulate_acquisition(35);tr=f.query("split == 'train'")
    x=tr[[f'f{i}' for i in range(len(COSTS))]].to_numpy();y=tr.target.to_numpy()
    model=RevealModel(x,y);bandit=train_bandit(x,y,model)
    trace=episode(x[0],'contextual_bandit',4.,model,np.random.default_rng(1),bandit)
    assert sum(r['cost'] for r in trace)<=4.


def test_current_file_replacement(tmp_path):
    path=tmp_path/'01_example.csv';save_table(path,pd.DataFrame({'a':[1,2]}))
    save_table(path,pd.DataFrame({'a':[3]}));assert pd.read_csv(path).a.tolist()==[3]
    save_json(tmp_path/'01_config.json',{'a':1});save_json(tmp_path/'01_config.json',{'a':2})
    assert (tmp_path/'01_config.json').read_text().strip().endswith('2\n}')


def test_parquet_roundtrip(tmp_path):
    pytest.importorskip('pyarrow')
    f=simulate_clinical(20);split=group_split(f)
    save_json(tmp_path/'01_clinical_task.json',task_spec())
    save_table(tmp_path/'01_clinical_cohort.parquet',f)
    save_table(tmp_path/'01_clinical_split.parquet',split)
    loaded=load_clinical(tmp_path);assert loaded.record_id.tolist()==f.record_id.tolist()
    assert loaded.split.tolist()==split.split.tolist()


def test_survival_forest_small_fixture():
    pytest.importorskip('sksurv')
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    f=simulate_survival(60);tr=f.query("split == 'train'")
    model=RandomSurvivalForest(n_estimators=2,min_samples_leaf=3,random_state=1)
    x=tr[['x0','x1','x2','x3']];model.fit(x,Surv.from_arrays(tr.event,tr.time))
    functions=model.predict_survival_function(x.iloc[:2])
    assert all(0<=fn(1.)<=1 for fn in functions)
