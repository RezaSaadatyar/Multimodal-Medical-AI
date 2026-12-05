# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Lightweight independent checks; no complete experiment is run."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA, FastICA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       'biomedical_representation_learning/code/src'))
from representation_contracts import split_groups, validate_split, write_features, load_features
from modality_tasks import (physical_area, filter_signal, spectral_features,
                            lead_mask, text_representations, tabular_data,
                            fit_tabular, motion_data, visual_data)
from neural_representations import (VisualCNN, VisualViT, TextEncoder,
                                    TemporalEncoder, MotionSTGCN, TabularMLP,
                                    TabularTransformer)
from self_supervised import info_nce, masked_mse, embedding_diagnostics


def test_group_split():
    groups = np.repeat(np.arange(40), 3)
    split = split_groups(groups)
    validate_split(groups, split)
    invalid = split.copy(); invalid[0] = 'test' if split[0] != 'test' else 'train'
    with pytest.raises(ValueError): validate_split(groups, invalid)


def test_feature_contract(tmp_path):
    groups=np.array([f'g{i}' for i in range(30)])
    split=split_groups(groups)
    x=np.arange(60,dtype=np.float32).reshape(30,2)
    kwargs=dict(source='synthetic.test',release='1.0',task='test',modality='table',encoder='test')
    write_features(tmp_path,'01',x,groups,groups,split,['a','b'],['1','1'],**kwargs)
    z,m=load_features(tmp_path,'01',source='synthetic.test',release='1.0',task='test')
    np.testing.assert_array_equal(z['x'],x)
    assert m['release']=='1.0'
    with pytest.raises(ValueError): load_features(tmp_path,'01',source='wrong',release='1.0',task='test')
    with pytest.raises(ValueError): write_features(tmp_path,'01',x,groups,groups,split,['a','b'],['1'],**kwargs)


def test_pca_reference():
    x=np.array([[-2,-4],[-1,-2],[1,2],[2,4]],dtype=float)
    p=PCA(n_components=1).fit(x)
    np.testing.assert_allclose(p.components_@p.components_.T,[[1.]])
    np.testing.assert_allclose(p.inverse_transform(p.transform([[3.,6.]])),[[3.,6.]],atol=1e-7)


def test_ica_reference():
    rng=np.random.default_rng(42); s=rng.laplace(size=(500,2)); x=s@np.array([[1.,.3],[.2,1.]])
    model=FastICA(n_components=2,random_state=42,whiten='unit-variance',max_iter=1000).fit(x[:400])
    z=model.transform(x[400:]); corr=np.abs(np.corrcoef(z.T,s[400:].T)[:2,2:])
    assert min(corr.max(axis=0))>.9


def test_physical_area():
    assert physical_area(np.ones((2,5),bool),(.5,.8))==4.
    with pytest.raises(ValueError): physical_area(np.ones((2,5),bool),(0,.8))


def test_train_vocabulary_and_padding():
    _,ids,vocab=text_representations(['alpha beta','beta gamma','unseen token'],np.array(['train','train','test']))
    assert 'unseen' not in vocab and ids[2,0]==1 and ids[2,2]==0
    m=TextEncoder(10).eval()
    with torch.no_grad():
        torch.testing.assert_close(m(torch.tensor([[2,3,0,0]])),m(torch.tensor([[2,3]])),atol=1e-6,rtol=1e-5)


def test_frequency_and_causality():
    t=np.arange(128)/128; x=np.sin(2*np.pi*6*t)[None,None,:].astype(np.float32)
    z=spectral_features(x,128)
    assert z[0,3]>z[0,4]*10
    modified=x.copy(); modified[...,64:]+=20
    np.testing.assert_allclose(filter_signal(x,128)[...,:64],filter_signal(modified,128)[...,:64])
    masked=lead_mask(x,np.array([[False]])); assert np.all(masked==0)


def test_train_imputation_unknown_category():
    table,y,groups=tabular_data(50); split=split_groups(groups)
    x,pre=fit_tabular(table,split)
    median=pre.named_transformers_['numeric'].named_steps['simpleimputer'].statistics_[1]
    assert median==pytest.approx(table.loc[split=='train','assay_simulated'].median())
    other=table.iloc[:1].copy(); other['code_example']='unseen'
    assert pre.transform(other).shape[1]==x.shape[1]


@pytest.mark.parametrize('kind',['cnn','tcn','gru','transformer'])
def test_temporal_gradients(kind):
    m=TemporalEncoder(2,kind); x=torch.randn(2,4,24); z=m(x)
    assert z.shape==(2,32); z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize('model,x',[(VisualCNN(),torch.randn(2,1,32,32)),(VisualViT(),torch.randn(2,1,32,32)),(TabularMLP(4),torch.randn(2,4)),(TabularTransformer(4),torch.randn(2,4)),(MotionSTGCN(2,np.eye(4,k=1)+np.eye(4,k=-1)),torch.randn(2,2,8,4))])
def test_other_gradients(model,x):
    z=model(x); assert z.shape==(2,32); z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_self_supervision_losses():
    a=torch.zeros(4,8,requires_grad=True); loss=info_nce(a,a)
    assert loss.item()==pytest.approx(np.log(4)); loss.backward()
    assert torch.isfinite(a.grad).all()
    p=torch.tensor([2.,5.]); t=torch.tensor([1.,3.]); mask=torch.tensor([True,False])
    assert masked_mse(p,t,mask)==1.
    assert embedding_diagnostics(np.ones((5,3)))['effective_rank']==0.


# ======================= Extended independent references ======================
from representation_contracts import classification_scores
from classical_representations import fit_representations
from modality_tasks import (physiological_reference, physiological_descriptors,
                            temporal_mask_input, fit_categorical_tabular,
                            molecular_tokens, text_data, pixel_texture_features,
                            physical_volume, CategoricalVocabulary)
from neural_representations import CategoricalTabularEncoder, MolecularTokenEncoder
from self_supervised import (latent_domains, duplicate_partition_audit, pretrain,
                             label_budget_probes, MaskAwareLatentEncoder)
from source_interfaces import (load_pneumoniamnist, load_ptbxl, check_mip_exchange,
                               cross_partition_duplicates, save_local_representations)


def test_train_only_scaling_and_heldout_projection():
    from representation_contracts import latent_data
    x,_,g,_=latent_data(n_groups=24); split=split_groups(g)
    z,models,scaler=fit_representations(x,split)
    changed=x.copy(); changed[split!='train']+=500
    _,p2,s2=fit_representations(changed,split)
    np.testing.assert_allclose(scaler.named_steps['standardscaler'].mean_,s2.named_steps['standardscaler'].mean_)
    np.testing.assert_allclose(models['pca'].components_,p2['pca'].components_)
    np.testing.assert_allclose(z['pca'],models['pca'].transform(scaler.transform(x)))


def test_group_bootstrap_support():
    y=np.array([0,0,1,1]); g=np.array(['a','a','b','b'])
    result=classification_scores(y,y,g,draws=80)
    assert result['n_groups']==2 and result['n_records']==4
    assert result['macro_f1_ci_low']==pytest.approx(1.)
    assert result['macro_f1_ci_high']==pytest.approx(1.)


def test_feature_expected_identity_units_and_validity(tmp_path):
    import json
    g=np.array([f'g{i}' for i in range(15)]); s=split_groups(g)
    x=np.ones((len(g),2),np.float32); valid=np.ones(x.shape,bool); valid[0,0]=False
    write_features(tmp_path,'02_visual',x,g,g,s,['a','b'],['1','mm'],source='synthetic.image',release='1.0',task='shape',modality='image',encoder='v1',validity=valid)
    kwargs={'source':'synthetic.image','release':'1.0','task':'shape'}
    data,meta=load_features(tmp_path,'02_visual',expected_ids=g,expected_names=['a','b'],expected_units=['1','mm'],expected_encoder='v1',**kwargs)
    np.testing.assert_array_equal(data['valid'],valid)
    with pytest.raises(ValueError): load_features(tmp_path,'02_visual',expected_ids=g[::-1],**kwargs)
    with pytest.raises(ValueError): load_features(tmp_path,'02_visual',expected_units=['1','cm'],**kwargs)
    with pytest.raises(ValueError): load_features(tmp_path,'02_visual',expected_encoder='v2',**kwargs)


def test_pixel_texture_and_volume_reference():
    z=pixel_texture_features(np.ones((1,1,4,4),np.float32))
    np.testing.assert_allclose(z[0,4:],[0,1,1])
    assert physical_volume(np.ones((2,3,4),bool),np.diag([1.,2.,3.,1.]))==pytest.approx(144.)
    with pytest.raises(ValueError): physical_volume(np.ones((2,3,4),bool),np.zeros((4,4)))


def test_medmnist_fixture_official_roles(tmp_path,monkeypatch):
    import hashlib
    import source_interfaces as si
    p=tmp_path/'pneumoniamnist.npz'
    arrays={}
    for i,role in enumerate(['train','val','test']):
        arrays[role+'_images']=np.full((2,28,28),i,dtype=np.uint8)
        arrays[role+'_labels']=np.array([[0],[1]])
    np.savez(p,**arrays)
    monkeypatch.setattr(si,'MEDMNIST_MD5',hashlib.md5(p.read_bytes()).hexdigest())
    x,y,ids,split=load_pneumoniamnist(tmp_path)
    assert x.shape==(6,1,28,28) and list(split)==['train']*2+['validation']*2+['test']*2
    assert len(set(ids))==len(ids) and cross_partition_duplicates(x,split)==0
    assert cross_partition_duplicates(np.zeros_like(x),split)==1
    p.write_bytes(b'invalid')
    with pytest.raises(ValueError): load_pneumoniamnist(tmp_path)


def test_ptbxl_fixture_folds_and_labels(tmp_path,monkeypatch):
    import pandas as pd
    from types import SimpleNamespace
    rows=[]
    for fold in (1,9,10):
        for label in (0,1):
            i=f'{fold:02d}{label}'
            rows.append({'ecg_id':i,'patient_id':f'P{i}','filename_lr':f'records100/{i}',
                         'strat_fold':fold,'scp_codes':str({'NORM' if label==0 else 'MI':100})})
    pd.DataFrame(rows).to_csv(tmp_path/'ptbxl_database.csv',index=False)
    pd.DataFrame({'diagnostic':[1,1],'diagnostic_class':['NORM','MI']},index=['NORM','MI']).to_csv(tmp_path/'scp_statements.csv')
    # A tiny synthetic WFDB reader substitute: tests metadata/label/axis logic,
    # not the original file format decoder or the real PTB-XL dataset.
    channels=['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']
    def rdsamp(path): return np.zeros((1000,12)),{'fs':100,'sig_name':channels,'units':['mV']*12}
    monkeypatch.setitem(sys.modules,'wfdb',SimpleNamespace(rdsamp=rdsamp))
    x,y,ids,groups,split,order=load_ptbxl(tmp_path)
    assert x.shape==(6,12,1000) and tuple(order)==tuple(channels)
    validate_split(groups,split); assert list(y)==[0,1]*3 and ids[0]=='010'
    rows[-1]['patient_id']=rows[0]['patient_id']
    pd.DataFrame(rows).to_csv(tmp_path/'ptbxl_database.csv',index=False)
    with pytest.raises(ValueError,match='crosses'): load_ptbxl(tmp_path)


def test_mip_downstream_contract():
    # Extension test with a minimal supplied base validator; the actual
    # MMAI01 base validator is reused by the notebook in the repository.
    meta={'namespace':'synthetic.image','source':'test','release':'1.0',
          'patient_id':'p01','study_id':'s01','units':'1','feature_names':['a','b'],
          'frame':'test_grid','model_version':'model1','processing_version':'proc1',
          'representation':'pooled','pooling':'mean','split':'train','fit_partition':'train',
          'data_status':'synthetic','value_status':'simulated','acquisition_h':1.,'available_h':2.,'valid':True}
    expected={**meta,'index_h':3.}
    def base(m,z): return np.asarray(z,float)
    np.testing.assert_allclose(check_mip_exchange(meta,[1.,2.],expected,validate_base=base),[1.,2.])
    with pytest.raises(ValueError): check_mip_exchange(meta,[1.,2.],{**expected,'release':'1'},validate_base=base)
    with pytest.raises(ValueError): check_mip_exchange(meta,[1.,2.],{**expected,'patient_id':'p02'},validate_base=base)
    with pytest.raises(ValueError): check_mip_exchange(meta,[1.,2.],{**expected,'index_h':1.5},validate_base=base)


def test_heldout_phrase_families():
    texts,y,groups=text_data(); split=split_groups(groups,44)
    validate_split(groups,split)
    assert len(set(groups))==12
    for role in np.unique(split): assert set(y[split==role])=={0,1}
    _,ids,vocab=text_representations(texts,split)
    assert ids.shape==(len(texts),24)
    assert 'xyzzy' not in vocab


@pytest.mark.parametrize('kind',['ecg','eeg','vep','pupil','imu'])
def test_physiological_reference_contract(kind):
    x,y,g,t,valid,meta=physiological_reference(kind,n_groups=8)
    features,names,units,filled=physiological_descriptors(x,t,valid,meta)
    assert features.shape==(len(y),len(names)) and len(names)==len(units)
    assert np.isfinite(features).all() and np.isfinite(filled).all()
    encoded=temporal_mask_input(x,valid)
    assert encoded.shape[1]==2*x.shape[1]
    np.testing.assert_array_equal(encoded[:,x.shape[1]:],valid)
    if kind=='pupil': assert np.isnan(x[~valid]).all() and (~valid).any()
    with pytest.raises(ValueError): physiological_descriptors(x,t+.01*np.arange(len(t)),valid,meta)


def test_category_and_gene_mapping():
    v=CategoricalVocabulary().fit(['A','B',None]); assert list(v.transform(['B','C',None]))==[3,0,1]
    table,_,g=tabular_data(30); split=split_groups(g)
    x,imp,scaler,v=fit_categorical_tabular(table,split)
    assert x.shape==(len(table),5) and imp.statistics_[1]==pytest.approx(table.loc[split=='train','assay_simulated'].median())
    z,ids,valid=molecular_tokens([[2,3,5],[0,0,0]],['a','b','c'],{'a':1,'b':2})
    np.testing.assert_allclose(np.expm1(z[0]),[200,300,500],rtol=1e-6)
    assert list(ids[0])==[1,2,0] and list(valid)==[True,False]
    with pytest.raises(ValueError): molecular_tokens([[1,2]],['a','a'],{'a':1})


@pytest.mark.parametrize('model,x',[(CategoricalTabularEncoder(5),torch.tensor([[0.,1.,0.,1.,2.],[1.,0.,1.,0.,0.]])),(MolecularTokenEncoder(4,3),torch.tensor([[1.,2.,3.,1.,2.,3.],[2.,1.,1.,0.,2.,3.]]))])
def test_token_encoder_gradients(model,x):
    z=model(x); assert z.shape==(2,32); z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_mask_aware_encoder_and_train_exposure():
    (x,y,g),(tx,ty,tg)=latent_domains(n_source=20,n_target=10)
    split=split_groups(g,49); assert not set(g)&set(tg)
    assert not any(duplicate_partition_audit(x,g,split).values())
    model=MaskAwareLatentEncoder(x.shape[1]); inp=torch.zeros(2,x.shape[1]); observed=torch.ones_like(inp,dtype=bool); observed[:,0]=False
    assert not torch.allclose(model(inp),model(inp,observed))
    # One tiny independent optimiser pass, not a full notebook/experiment.
    z,encoder,history,exposure,info=pretrain(x.astype(np.float32),g,split,'masked','cpu',epochs=1)
    assert z.shape==(len(x),8) and len(history)==1
    assert set(exposure)==set(g[split=='train']) and len(exposure)==len(set(exposure))
    assert info['n_pretrain_groups']==len(exposure)


def test_nested_budget_and_shifted_probe():
    # Label-balanced toy group partitions with two repeated records each.
    g=np.repeat([f'g{i}' for i in range(12)],2); y=np.repeat(np.arange(12)%2,2)
    split=np.repeat(['train']*8+['validation']*2+['test']*2,2)
    z=np.column_stack([y,np.arange(len(y))*.001])
    target=(z[-4:].copy(),y[-4:],np.array(['t0','t0','t1','t1']))
    rows=label_budget_probes(z,y,g,split,budgets=(.5,1.),seeds=(49,),target=target)
    assert len(rows)==4 and [r['n_train_groups'] for r in rows if r['domain']=='source_test']==[4,8]
    assert {r['domain'] for r in rows}=={'source_test','shifted_target'}


def test_optional_cache_boundary(tmp_path):
    ids=np.array([f's{i}' for i in range(15)]); split=split_groups(ids)
    kwargs=dict(source='test',release='1.0',task='test',data_status='synthetic',provenance={})
    with pytest.raises(ValueError): save_local_representations(tmp_path,tmp_path/'output',{'z':np.ones((15,2))},ids,ids,split,**kwargs)
    folder=tmp_path/'data/processed/test/1.0/task'
    meta=save_local_representations(tmp_path,folder,{'z':np.ones((15,2))},ids,ids,split,**kwargs)
    assert meta['release']=='1.0' and (folder/'features.npz').is_file()
