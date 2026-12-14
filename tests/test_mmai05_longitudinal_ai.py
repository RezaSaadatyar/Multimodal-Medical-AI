# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Focused reference tests. No full notebook, main training or downloads."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.linalg import expm

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'longitudinal_ai_world_models_virtual_patients/code/src'
sys.path.insert(0,str(SRC))
from longitudinal_data import (simulate,split_patients,build_windows,scale_history,
    save_stage,load_stage,stress_histories,inspect_mimic_demo_labs)
from temporal_models import GRUD,TemporalNet,masked_mse,forecast_metrics,change_alert,fit_network
from continuous_dynamics import A,transition,kalman,integrate,NeuralODE,simulate_system
from normative_models import TrajectoryAE,normative_reference
from world_models import WorldModel,diagnostics
from virtual_cohorts import CVAE,ConditionalFlow,MixedDiffusion,copula,cohort,resample,fidelity
from longitudinal_evaluation import (conformal_q,validate_prediction_pair,interval_audit,
    paired_errors,scenarios,simulator,stress_audit)


@pytest.fixture(scope='module')
def windows():
    e,y=simulate(24,seed=12);s=split_patients(y.patient_id,seed=3);m,a=build_windows(e,y,s)
    return e,y,s,m,a


def test_future_records_do_not_affect_context(windows):
    e,y,s,m,a=windows;changed=e.copy();changed.loc[changed.available>12,'value']+=1e4
    _,b=build_windows(changed,y,s)
    for k in ('x','mask','delta'):np.testing.assert_array_equal(a[k],b[k])


def test_delayed_event_crossing_origin():
    e=pd.DataFrame([('p','1',1.,1.,0,4.),('p','2',11.,12.1,0,999.)],columns=['patient_id','event_id','acquired','available','feature','value'])
    y=pd.DataFrame([('p',12.,1.,5.),('p',12.,3.,6.),('p',12.,6.,7.)],columns=['patient_id','origin','horizon','target'])
    m,a=build_windows(e,y,pd.DataFrame({'patient_id':['p'],'split':['train']}))
    assert a['mask'].sum()==1 and a['x'].max()==4
    np.testing.assert_array_equal(a['y'],[[5.,6.,7.]])


def test_roles_and_unknown_targets(windows):
    e,y,s,m,a=windows;assert m.groupby('patient_id').split.nunique().max()==1
    assert set(s.split)=={'train','validation','calibration','test'}
    z=y.copy();z.loc[0,'target']=np.nan;_,b=build_windows(e,z,s)
    assert b['target_mask'].sum()==a['target_mask'].sum()-1
    np.testing.assert_array_equal(a['x'],b['x'])


def test_train_only_scaling(windows):
    _,_,_,m,a=windows;tr=m.split.eq('train').to_numpy();_,mean,sd=scale_history(a,tr)
    b={k:v.copy() for k,v in a.items()};b['x'][~tr]+=1000
    _,mm,ss=scale_history(b,tr);np.testing.assert_allclose(mean,mm);np.testing.assert_allclose(sd,ss)


def test_wrong_timestamp_rejected(windows):
    e,y,s,_,_=windows;b=e.copy();b.loc[0,'available']=b.loc[0,'acquired']-1
    with pytest.raises(ValueError):build_windows(b,y,s)


def test_current_npz_and_parquet_roundtrip(tmp_path,windows):
    pytest.importorskip('pyarrow')
    _,_,s,m,a=windows;save_stage(tmp_path,m,a,s);m2,b=load_stage(tmp_path)
    np.testing.assert_array_equal(a['x'],b['x']);assert m2.equals(m)
    changed={k:v.copy() for k,v in a.items()};changed['x'][0,0,0]=123.;save_stage(tmp_path,m,changed,s)
    _,c=load_stage(tmp_path);assert c['x'][0,0,0]==123.
    corrupted = {key: value.copy() for key, value in a.items()}
    corrupted["delta"][0, 0, 0] = -1.
    save_stage(tmp_path, m, corrupted, s)
    with pytest.raises(ValueError, match="array/manifest"):
        load_stage(tmp_path)
    save_stage(tmp_path, m, a, s)
    m2.loc[0,'patient_id']='wrong';m2.to_parquet(tmp_path/'01_state_manifest.parquet',index=False)
    with pytest.raises(ValueError):load_stage(tmp_path)


def test_npz_without_pickle(tmp_path,windows):
    a=windows[-1];file=tmp_path/'fixture.npz';np.savez_compressed(file,**a)
    with np.load(file,allow_pickle=False) as f:
        for k in a:np.testing.assert_array_equal(f[k],a[k])


def test_stress_removes_information(windows):
    a=windows[-1];m,sm,sa=stress_histories(a);assert not m['mask'][:,:,1].any()
    np.testing.assert_array_equal(m['x'][:,:,1],0);assert set(sm.patient_id).isdisjoint(a['patient_id'])
    np.testing.assert_array_equal(m['y'],a['y'])


@pytest.mark.parametrize('kind',['grud','lstm','transformer'])
def test_temporal_forward_backward_and_mask_invariance(kind):
    torch.manual_seed(4);x=torch.randn(3,6,3);m=torch.rand(3,6,3)>.3;dt=torch.ones_like(x)
    net=GRUD() if kind=='grud' else TemporalNet(kind);net.eval();out=net(x,m,dt)
    torch.testing.assert_close(out,net(torch.where(m,x,x+1000),m,dt));assert out.shape==(3,3)
    out.square().mean().backward();assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_small_validation_selected_fit():
    x=torch.randn(8,4,3);m=torch.ones_like(x,dtype=torch.bool);dt=torch.ones_like(x);y=torch.randn(8,3)
    tr=np.array([True]*5+[False]*3);val=np.array([False]*5+[True]*3)
    p,v=fit_network(GRUD(),(x,m,dt),y,torch.ones_like(y,dtype=torch.bool),tr,val,epochs=1)
    assert p.shape==(8,3) and np.isfinite(v)


def test_masked_loss_and_past_alert():
    p=torch.tensor([[2.,50.]],requires_grad=True);target=torch.tensor([[1.,float('nan')]]);m=torch.tensor([[True,False]])
    loss=masked_mse(p,target,m);assert loss.item()==1.;loss.backward();assert p.grad[0,1]==0
    x=np.arange(10.)/10;y=x.copy();y[8:]+=10;np.testing.assert_array_equal(change_alert(x)[:8],change_alert(y)[:8])


def test_patient_balanced_metric():
    f=pd.DataFrame({'model':['a']*3,'split':['test']*3,'horizon':[1]*3,'patient_id':['p','p','q'],'target':[0.,0.,0.],'prediction':[0.,2.,4.]})
    r=forecast_metrics(f).iloc[0];assert r.mae==2.5 and np.isclose(r.rmse,3.)


def test_kalman_covariance_and_future_invariance():
    t,v,m,_=simulate_system(3,5);z,p,_=kalman(t[0],v[0],m[0]);vv=v[0].copy();vv[5:]+=100
    zz,_,_=kalman(t[0],vv,m[0]);np.testing.assert_allclose(z[:5],zz[:5]);assert np.linalg.eigvalsh(p).min()>=-1e-10
    np.testing.assert_allclose(transition(1)@transition(2),transition(3),atol=1e-12)


def test_rk4_accuracy_and_gradient():
    z=torch.tensor([[1.,-.2]],dtype=torch.float64,requires_grad=True);dt=torch.tensor([2.],dtype=torch.float64);mat=torch.tensor(A,dtype=torch.float64)
    p=integrate(lambda v:v@mat.T,z,dt,steps=16);ref=expm(A*2)@z.detach().numpy()[0]
    np.testing.assert_allclose(p.detach().numpy()[0],ref,atol=2e-6);p.sum().backward();assert torch.isfinite(z.grad).all()


def test_neural_ode_gradient_and_mask():
    t,v,m,_=simulate_system(3,5);tt,vv,mm=map(torch.tensor,(t,v,m));net=NeuralODE()
    p=net(tt[:,:6],vv[:,:6],mm[:,:6],tt[:,6:],steps=2)
    q=net(tt[:,:6],torch.where(mm[:,:6],vv[:,:6],vv[:,:6]+100),mm[:,:6],tt[:,6:],steps=2)
    torch.testing.assert_close(p,q);p.square().mean().backward();assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


@pytest.mark.parametrize('variational',[False,True])
def test_autoencoder_gradients(variational):
    x=torch.randn(6,5);net=TrajectoryAE(variational);rec,z,kl=net(x);assert rec.shape==x.shape and z.shape==(6,2)
    loss=(rec-x).square().mean()+kl*.1;loss.backward();assert torch.isfinite(loss)


def test_reference_eligibility():
    x,s,y,g=normative_reference(30,3);assert (g[:15]==0).all() and x.shape==y.shape==(30,5)


def test_jepa_ema_stopgrad_and_mask_invariance():
    torch.manual_seed(7);net=WorldModel();x=torch.randn(5,4,3);m=torch.rand(5,4,3)>.2;dt=torch.ones_like(x);y=torch.randn(5,3);valid=torch.ones_like(y,dtype=torch.bool)
    p=net(x,m,dt)[1];torch.testing.assert_close(p,net(torch.where(m,x,x+1000),m,dt)[1]);loss=net.objective(x,m,dt,y,valid);loss.backward()
    assert all(t.grad is None and not t.requires_grad for t in net.target.parameters())
    before=[t.clone() for t in net.target.parameters()]
    with torch.no_grad():
        for p in net.online_target.parameters():p.add_(.4)
    expected=[.98*t+.02*o for t,o in zip(before,net.online_target.parameters())];net.update_ema()
    for a,b in zip(net.target.parameters(),expected):torch.testing.assert_close(a,b)
    assert diagnostics(np.ones((5,3)))['effective_rank']==0.


@pytest.mark.parametrize('kind',[CVAE,ConditionalFlow,MixedDiffusion])
def test_generators_loss_sample_and_category(kind):
    torch.manual_seed(4);x,c=cohort(16,1);t=torch.tensor(x);cond=torch.tensor(c[:,None],dtype=torch.float32);net=kind()
    loss=net.loss(t,cond);assert torch.isfinite(loss);loss.backward()
    with torch.no_grad():sample=net.sample(cond)
    assert sample.shape==t.shape and torch.isfinite(sample).all() and torch.isin(sample[:,4],torch.tensor([0.,1.])).all()


def test_flow_inverse_logdet():
    net=ConditionalFlow();x=torch.randn(5,4);c=torch.zeros(5,1);z,d=net.transform(x,c);y,di=net.transform(z,c,True);torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5);torch.testing.assert_close(d+di,torch.zeros_like(d),atol=1e-6,rtol=1e-6)


def test_conditional_resampling_and_copula():
    x,c=cohort(60,3);cond=np.array([0,1]*10);rng=np.random.default_rng(4)
    for f in (resample,copula):
        g=f(x,c,cond,rng);assert g.shape==(20,5) and np.isin(g[:,4],[0,1]).all()
    assert np.isclose(fidelity(x,x)['mmd2'],0.)


def test_conformal_quantile_and_joint_coverage():
    assert conformal_q([1,2,3,4],.4)==3
    assert np.isinf(conformal_q([1,2,3],.1))
    rows=[]
    for role,ids in [('calibration',range(10)),('test',range(10,15))]:
        for i in ids:
            for h in (1.,3.):rows.append((str(i),12.,h,role,'m',1.,0.,-.5,.5,'synthetic_state_forecast'))
    f=pd.DataFrame(rows,columns=['patient_id','origin','horizon','split','model','target','prediction','lower','upper','task'])
    report=interval_audit(f,.2);assert report.coverage.eq(1.).all() and 'joint' in report['mode'].unique()
    test=f[f.split.eq('test')].copy();test['condition']='mask';audit=stress_audit(f,test,.2);assert audit.coverage.eq(1.).all()



def test_joint_intervals_count_only_complete_horizon_support():
    rows = []
    for role, patients in (("calibration", ("a", "b", "c")), ("test", ("d", "e", "f"))):
        for patient in patients:
            for horizon in (1., 3.):
                target = np.nan if patient in ("c", "f") and horizon == 3. else 1.
                rows.append((patient, horizon, role, "model", target, 0.))
    frame = pd.DataFrame(rows, columns=["patient_id", "horizon", "split", "model", "target", "prediction"])
    report = interval_audit(frame, alpha=.4)
    joint = report[report["mode"].eq("joint")].iloc[0]
    assert joint.calibration_patients == joint.patients == 2
    assert joint.coverage == 1.
    first = report[(report["mode"] == "horizon") & (report.horizon == 1.)].iloc[0]
    assert first.calibration_patients == first.patients == 3


def test_matched_keys_and_paired_errors():
    a=pd.DataFrame({'patient_id':['p','q'],'origin':[12.,12.],'horizon':[1.,1.],'split':['test']*2,'task':['t']*2,'model':['a']*2,'target':[1.,2.],'prediction':[1.,1.]})
    b=a.copy();b['model']='b';b['prediction']=[2.,4.];assert paired_errors(a,b).delta.iloc[0]==1.
    with pytest.raises(ValueError):validate_prediction_pair(a,b.iloc[:1])


def test_bounded_registry_and_replay():
    s,t=scenarios(seed=2,n=2,budget=2);assert t.groupby(['scenario','policy']).size().eq(2).all()
    for r in t.itertuples():assert np.isclose(simulator(r.initial,r.rate,r.action),r.reference)
    with pytest.raises(ValueError):simulator(1.,.3,2.)


def test_demo_schema_fixture(tmp_path):
    f=pd.DataFrame({'labevent_id':[1,2],'subject_id':[10,10],'hadm_id':[4,4],'itemid':[42,42],'charttime':['2020-01-01','2020-01-02'],'storetime':['2020-01-02','2020-01-01'],'valuenum':[3.,4.],'valueuom':['u','u']})
    p=tmp_path/'labs.csv';f.to_csv(p,index=False);counts,repeat=inspect_mimic_demo_labs(p,[42],{42:'u'});assert counts.eligible.iloc[0]==1 and repeat.iloc[0]==1
