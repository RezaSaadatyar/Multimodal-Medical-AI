"""Focused synthetic unit tests; no notebook runs or medical data access."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cross_modal_learning_alignment_fusion/code/src'))
from paired_data import (synthetic_pairs,validate_pairs,join_features,fit_scalers,
                         different_group_permutation,save_pairs,load_pairs)
from alignment import RegularisedCCA,cosine,pair_masks,contrastive_loss,DualEncoder
from retrieval import rank_pairs
from fusion_models import FusionModel
from graph_kernel_fusion import adjacency,GraphFusion,kernel_blocks,combine_kernels,check_psd,fit_mkl,mkl_logits
from missing_modality import simulate_missingness,modality_dropout,budget_mask
from fusion_evaluation import (fit_suite,predict_suite,prediction_metrics,paired_brier,
                               save_suite,load_suite)

@pytest.fixture
def data(): return synthetic_pairs(48,2,42)


def test_valid_pair_groups(data):
    f,x,y=data
    assert len(validate_pairs(f,x,y))==96
    assert f.groupby('group_id').split.nunique().max()==1

@pytest.mark.parametrize('problem',['duplicate','group_leak','late','bad_mask','shape'])
def test_pair_invalid(data,problem):
    f,x,y=data
    if problem=='duplicate': f.loc[1,'x_id']=f.loc[0,'x_id']
    if problem=='group_leak': f.loc[1,'split']='test' if f.loc[0,'split']!='test' else 'train'
    if problem=='late':
        i=f.index[f.x_present][0]; f.loc[i,'x_available_h']=99
    if problem=='bad_mask': f['x_present']=f.x_present.astype(int)
    if problem=='shape': x=x[:-1]
    with pytest.raises(ValueError): validate_pairs(f,x,y)


def test_key_join_and_duplicate():
    f=pd.DataFrame({'x_id':['a','b'],'y_id':['c','d']})
    x,y=join_features(f,['b','a'],np.array([[2],[1]]),['c','d'],np.array([[3],[4]]))
    assert x.ravel().tolist()==[1,2] and y.ravel().tolist()==[3,4]
    with pytest.raises(ValueError): join_features(f,['a','a'],x,['c','d'],y)


def test_train_only_scaling(data):
    f,x,y=data; a,b=fit_scalers(f,x,y)
    x[f.split!='train']+=1000; y[f.split!='train']-=1000
    c,d=fit_scalers(f,x,y)
    np.testing.assert_array_equal(a.mean_,c.mean_); np.testing.assert_array_equal(b.mean_,d.mean_)


def test_negative_group(data):
    f,x,y=data; groups=f.group_id.to_numpy(); p=different_group_permutation(groups)
    assert (groups!=groups[p]).all()


def test_known_cca_cosine():
    x=np.random.default_rng(4).normal(size=(40,2)); y=x@np.array([[2.,3.],[1.,4.]])
    a,b=RegularisedCCA(2,.0001).fit(x,y).transform(x,y)
    assert all(np.corrcoef(a[:,j],b[:,j])[0,1]>.999 for j in range(2))
    np.testing.assert_allclose(cosine(np.eye(2),np.eye(2)),np.eye(2))


def test_contrastive_known_loss():
    a=torch.eye(2,requires_grad=True); b=torch.eye(2,requires_grad=True)
    p,m=pair_masks(['a','b'],['g1','g2'])
    loss=contrastive_loss(a,b,p,m,temperature=1.)
    assert loss.item()==pytest.approx(np.log1p(np.exp(-1)),rel=1e-6)
    loss.backward(); assert torch.isfinite(a.grad).all()


def test_multi_positive_false_negative_and_hard_mask():
    p,m=pair_masks(['a','a','b','c'],['g1','g1','g1','g2'])
    assert p[0,1] and m[0,1] and not m[0,2]
    a=torch.randn(4,3,requires_grad=True); b=torch.randn(4,3,requires_grad=True)
    loss=contrastive_loss(a,b,p,m,hard_k=1); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all()
    with pytest.raises(ValueError): contrastive_loss(a,b,np.eye(4,dtype=bool),np.eye(4,dtype=bool))


def test_frozen_encoder():
    m=DualEncoder(3,4,frozen=True); a,b=m(torch.ones(2,3),torch.ones(2,4))
    (a.sum()+b.sum()).backward()
    assert m.x_head.weight.grad is not None and m.x_encoder[0].weight.grad is None


def test_retrieval_ties_and_multiple_positive():
    f=pd.DataFrame({'pair_id':['b','a','c'],'group_id':['g1','g1','g2'],'relevance_id':['r','r','s'],'split':'test'})
    x=np.array([[1.,0.],[1.,0.],[0.,1.]])
    ranks,m,errors=rank_pairs(x,x,f)
    assert ranks.query("query_id=='b' and rank==1").candidate_id.iloc[0]=='a'
    assert m['recall@1']==pytest.approx(2/3) and m['hit@1']==1
    assert m['recall@5']==1
    _,m2,_=rank_pairs(x,x,f,method='exact_index')
    assert m2==m


def test_retrieval_errors_without_recall_at_one():
    keys = pd.DataFrame({
        "pair_id": ["a", "b"], "group_id": ["g1", "g2"],
        "relevance_id": ["r1", "r2"], "split": "test",
    })
    queries = np.eye(2)
    _, metrics, errors = rank_pairs(queries, queries[::-1], keys, ks=(5,))
    assert metrics["recall@5"] == 1
    assert "hit@1" not in metrics
    assert set(errors.query_id) == {"a", "b"}


@pytest.mark.parametrize('kind',['x_only','y_only','early','intermediate','bilinear','tensor','gated','attention','adaptive','gcn','gat'])
def test_forward_backward(kind):
    model=GraphFusion(3,4,kind) if kind in ('gcn','gat') else FusionModel(3,4,kind)
    x=torch.randn(4,3); y=torch.randn(4,4); mask=torch.ones(4,2,dtype=torch.bool)
    if kind=='adaptive': mask[0,1]=False; y[0]=float('nan')
    logits=model(x,y,mask)
    assert logits.shape==(4,) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_adaptive_abstention_and_missing_invariance():
    m=FusionModel(2,2,'adaptive'); m.eval()
    x=torch.ones(1,2); y=torch.ones(1,2); mask=torch.tensor([[True,False]])
    torch.testing.assert_close(m(x,y,mask),m(x,y*999,mask))
    with pytest.raises(ValueError): m(x,y,torch.zeros(1,2,dtype=torch.bool))


def test_graph_structure_and_psd():
    a=adjacency(2,3); assert a.shape==(7,7) and np.all(a==a.T)
    assert a[0,1] and not a[2,4]
    x=np.array([[1.,2.],[0.,0.],[-1.,-2.]])
    blocks=kernel_blocks(x,-x,x,-x)
    assert blocks.shape==(4,3,3)
    for k in blocks: check_psd(k)
    check_psd(combine_kernels(blocks,[.25]*4))
    with pytest.raises(ValueError): combine_kernels(blocks,[.5,.5,.5,-.5])


def test_mkl_tiny():
    rng=np.random.default_rng(3); x=rng.normal(size=(12,2)); y=rng.normal(size=(12,3)); t=np.arange(12)%2
    tr=np.arange(12)<8; va=~tr
    state=fit_mkl(x,y,t,tr,va)
    assert np.isfinite(mkl_logits(state,x[va],y[va])).all()
    assert sum(state['weights'])==pytest.approx(1)

@pytest.mark.parametrize('mechanism',['mcar','mar','mnar'])
def test_missingness_never_adds_data(mechanism,data):
    f,x,y=data; m=f[['x_present','y_present']].to_numpy(bool)
    v=simulate_missingness(x,y,m,mechanism)
    assert v.dtype==bool and not (v&~m).any()


def test_dropout_and_budget():
    m=np.array([[True,True],[True,False],[False,True]])
    out=modality_dropout(m,1.,np.random.default_rng(1))
    assert out.sum(1).tolist()==[1,1,1] and not (out&~m).any()
    assert not budget_mask(m,0).any()
    assert (budget_mask(m,1).sum(1)==[1,1,0]).all()


def test_prediction_denominator_and_checkpoint(data,tmp_path):
    f,x,y=data
    # Tiny local component test; not a notebook or scientific benchmark run.
    state,config=fit_suite(f,x,y,['prior','x_only','y_only','early'],epochs=1)
    save_suite(tmp_path,4,state,config)
    restored,config2=load_suite(tmp_path,4,f,x,y)
    i=np.flatnonzero(f.split.eq('validation')); m=f[['x_present','y_present']].to_numpy(bool)[i]
    p=predict_suite(state,config,f.iloc[i],x[i],y[i],m,'baseline')
    q=predict_suite(restored,config2,f.iloc[i],x[i],y[i],m,'baseline')
    np.testing.assert_allclose(p.probability,q.probability,equal_nan=True)
    assert p[p.model=='early'].probability.notna().sum()==m.all(1).sum()
    scores=prediction_metrics(p)
    assert scores.loc[scores.model=='prior','coverage'].iloc[0]==1
    d=paired_brier(p,draws=10)
    assert len(d)>0


def test_parquet_roundtrip_and_replace(data,tmp_path):
    pytest.importorskip('pyarrow')
    f,x,y=data; save_pairs(tmp_path,f,x,y); g,a,b=load_pairs(tmp_path)
    np.testing.assert_array_equal(x,a); assert len(g)==len(f)
    save_pairs(tmp_path,f,x+1,y); _,a,_=load_pairs(tmp_path)
    np.testing.assert_array_equal(a,x+1)
    f.iloc[::-1].to_parquet(tmp_path/'01_pair_manifest.parquet',index=False)
    with pytest.raises(ValueError): load_pairs(tmp_path)


def test_no_positive_retrieval_query():
    q=pd.DataFrame({'pair_id':['a','b'],'group_id':['g1','g2'],'relevance_id':['r','s'],'split':'test'})
    c=q.iloc[:1].copy()
    _,m,e=rank_pairs(np.eye(2),np.eye(2)[:1],q,candidate_keys=c)
    assert m['no_positive_queries']==1 and m['eligible_queries']==1 and m['recall@1']==1
    assert 'b' in set(e.query_id)


def test_mkl_checkpoint_inference(data,tmp_path):
    f,x,y=data
    state,config=fit_suite(f,x,y,['mkl','gcn'],epochs=1)
    save_suite(tmp_path,5,state,config)
    restored,config2=load_suite(tmp_path,5,f,x,y)
    i=np.flatnonzero(f.split.eq('validation')); m=f[['x_present','y_present']].to_numpy(bool)[i]
    p=predict_suite(state,config,f.iloc[i],x[i],y[i],m,'baseline')
    q=predict_suite(restored,config2,f.iloc[i],x[i],y[i],m,'baseline')
    np.testing.assert_allclose(p.probability,q.probability,equal_nan=True)


def test_adaptive_checkpoint_checks_availability_cohort(data, tmp_path):
    from fusion_evaluation import prepare_fusion_fit

    frame, x, y = data
    _, config = prepare_fusion_fit(frame, x, y, adaptive=True)
    state = {"adaptive": FusionModel(x.shape[1], y.shape[1], "adaptive")}
    config["models"]["adaptive"] = {}
    save_suite(tmp_path, 6, state, config)
    restored, _ = load_suite(tmp_path, 6, frame, x, y)
    assert "adaptive" in restored

    changed = frame.copy()
    choice = changed.index[changed.split.eq("validation") & changed.x_present][0]
    changed.loc[choice, ["x_present", "y_present"]] = False
    with pytest.raises(ValueError, match="Model fit cohort differs"):
        load_suite(tmp_path, 6, changed, x, y)
