# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Focused numerical and scientific tests; never download data or run notebooks."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

SRC=Path(__file__).resolve().parents[1]/'spatial_intelligence_multimodal_omics'/'code'/'src'
sys.path.insert(0,str(SRC))
from assay_data import KEY, synthetic_cells, check_keys, check_counts, qc_counts, log_normalise, donor_split, attach_split, save_parquet
from single_cell import fit_hvg, to_anndata, process_cells, pseudobulk
from molecular_encoders import GeneValueEncoder, masked_loss, symmetric_nce, train_encoder, embed
from spatial_alignment import synthetic_spots, apply_affine, fit_affine, validate_pairs, alignment_benchmark, retrieval, IMAGE, GENES
from tissue_graphs import edges, adjacency, graph_records, graph_benchmark, GCN, GAT, tensor_bundle, niche_fraction
from virtual_omics import group_conformal, ConditionalGaussian, gaussian_nll, neighbourhood_image, image_task, independent_pairs, estimate
from omics_evaluation import corr, donor_metrics, aggregate, validate_estimates, export_features, validate_export, query_gene, paired_bootstrap, gene_metrics, spatial_null, enrichment

# Small native Torch graphs have no need for multiple BLAS threads in tests.
torch.set_num_threads(1)


def test_known_counts_and_zero_library():
    x=sparse.csr_matrix([[1,3,0],[0,0,0]])
    assert qc_counts(x).library_size.tolist()==[4,0]
    assert qc_counts(x).detected_features.tolist()==[2,0]
    assert np.allclose(log_normalise(x,4).toarray(),[[np.log(2),np.log(4),0],[0,0,0]])
    with pytest.raises(ValueError):check_counts([[1,-1]])
    with pytest.raises(ValueError):check_counts([[.5,2]])


def test_keys_reject_duplicate_missing():
    _,f,_=synthetic_cells(8,8,16)
    with pytest.raises(ValueError): check_keys(pd.concat([f,f.iloc[:1]]))
    with pytest.raises(ValueError): check_keys(f.drop(columns='donor_id'))


def test_donor_partition_not_row_level():
    _,f,_=synthetic_cells(12,9,16);s=donor_split(f);a=attach_split(f,s)
    assert a.groupby('donor_id').split.nunique().max()==1
    assert len(a)==len(f) and set(a.split)=={'train','validation','calibration','test'}
    assert donor_split(f.sample(frac=1,random_state=9)).equals(s)


def test_split_duplicate_conflict():
    _,f,_=synthetic_cells(8,8,16);s=donor_split(f)
    with pytest.raises(ValueError):attach_split(f,pd.concat([s,s.iloc[:1]]))


def test_hvg_train_only():
    a=np.array([[0,0,0],[2,1,0],[4,2,0],[1,2,999999]],float);train=np.array([1,1,1,0],bool)
    assert np.array_equal(fit_hvg(a,train,n=1),[0]);a[-1]=[1e8,1e8,1e8]
    assert np.array_equal(fit_hvg(a,train,n=1),[0])


def test_sparse_h5ad_roundtrip(tmp_path):
    ad=pytest.importorskip('anndata');x,obs,var=synthetic_cells(8,8,16);a=to_anndata(x,obs,var);a.obsm['X_demo']=np.zeros((len(obs),2));p=tmp_path/'02_expression.h5ad';a.write_h5ad(p);b=ad.read_h5ad(p)
    assert b.obs_names.equals(a.obs_names) and b.var_names.equals(a.var_names)
    assert sparse.issparse(b.layers['counts']) and (b.layers['counts']!=a.layers['counts']).nnz==0
    assert np.array_equal(b.obsm['X_demo'],a.obsm['X_demo'])


def test_scanpy_processing_and_pseudobulk():
    pytest.importorskip('anndata');pytest.importorskip('scanpy');pytest.importorskip('umap');x,obs,var=synthetic_cells(8,12,20)
    a=process_cells(to_anndata(x,obs,var),donor_split(obs),n_hvg=12,umap=True)
    assert a.obsm['X_umap_train'].shape==(len(a),2)
    assert a.obs.groupby('donor_id').split.nunique().max()==1
    assert np.isclose(pseudobulk(a)['count'].sum(),a.layers['counts'].sum())


def test_parquet_roundtrip(tmp_path):
    pytest.importorskip('pyarrow');_,obs,_=synthetic_cells(8,5,16);s=donor_split(obs);p=tmp_path/'02_donor_split.parquet';save_parquet(s,p);assert pd.read_parquet(p).equals(s)


def test_npz_explicit_order(tmp_path):
    p=tmp_path/'03_molecular_embeddings.npz';z=np.arange(6).reshape(3,2);k=np.array(['a','b','c']);np.savez_compressed(p,embedding=z,row_keys=k,gene_ids=np.array(['g1','g2']))
    with np.load(p,allow_pickle=False) as a:assert np.array_equal(a['embedding'],z) and np.array_equal(a['row_keys'],k)


def test_gene_mask_and_padding_gradient():
    m=GeneValueEncoder(4,width=16,heads=4,layers=1).eval();x=torch.tensor([[1.,2.,0.,0.],[2.,3.,0.,0.]]);g=torch.tensor([[1,2,0,0],[1,2,0,0]]);mask=torch.tensor([[False,True,False,False],[False,True,False,False]])
    z,p=m(x,g,mask);x2=x.clone();x2[:,1]+=100;x2[:,2:]=99;z2,p2=m(x2,g,mask)
    assert torch.allclose(z,z2) and torch.allclose(p[:,:2],p2[:,:2]);loss=masked_loss(p,x,mask);loss.backward();assert torch.isfinite(m.tokens.weight.grad).all()


def test_contrastive_mask():
    a=torch.eye(3);mask=torch.eye(3,dtype=torch.bool);assert float(symmetric_nce(a,a,mask))==0
    with pytest.raises(ValueError):symmetric_nce(a,a,~mask)


def test_small_encoder_smoke():
    x,obs,_=synthetic_cells(8,6,16);f=attach_split(obs,donor_split(obs));a=log_normalise(x).toarray();s=f.split.to_numpy();m,h=train_encoder(a,f.donor_id.to_numpy(),s=='train',s=='validation',epochs=1);z=embed(m,a);assert z.shape==(len(f),32) and np.isfinite(z).all() and len(h)==1


def test_known_affine_direction_and_roundtrip():
    xy=np.array([[0.,0.],[2.,0.],[0.,3.],[2.,3.]]);a=np.array([[.5,-.1,4],[.1,.5,7],[0,0,1]]);y=apply_affine(xy,a);fit=fit_affine(xy[:3],y[:3]);assert np.allclose(apply_affine(xy[3:],fit),y[3:]);assert np.allclose(apply_affine(y,np.linalg.inv(a)),xy)


def test_affine_degenerate():
    with pytest.raises(ValueError):fit_affine([[0,0],[1,1],[2,2]],[[1,1],[2,2],[3,3]])


def test_spatial_pairs_and_leakage():
    f,_=synthetic_spots(12,4);validate_pairs(f);f.loc[0,'coordinate_unit']='px'
    with pytest.raises(ValueError):validate_pairs(f)
    f,_=synthetic_spots(12,4);f.loc[0,'split']='test' if f.loc[0,'split']!='test' else 'train'
    with pytest.raises(ValueError):validate_pairs(f)


def test_retrieval_identity_and_chance():
    a=np.eye(4);r=retrieval(a,a,np.array(['a','a','b','b']),k=(1,));v=r[r.metric=='recall@1'];assert (v.value==1).all();assert set(v.chance)=={.25,.5}


def test_alignment_smoke():
    f,_=synthetic_spots(12,4);r=alignment_benchmark(f,epochs=1);assert set(r.model)=={'CCA','ridge_projection','dual_contrastive','wrong_pair'} and r.value.between(0,1).all()


def test_graph_edges_physical_and_permutation():
    xy=np.array([[0,0],[50,0],[110,0]]);e=edges(xy,55);assert set(map(tuple,e.T))=={(0,1),(1,0)}
    x=torch.randn(3,4);a=adjacency(3,e);p=np.array([2,0,1]);m=GCN(4,8).eval();z=m(x,a);z2=m(x[p],a[p][:,p]);assert torch.allclose(z[p],z2,atol=1e-6)
    g=GAT(4,8);o=g(x,a);assert torch.isfinite(o).all();o.sum().backward();assert torch.isfinite(g.linear.weight.grad).all()


def test_graph_separation_and_tensor_roundtrip(tmp_path):
    f,_=synthetic_spots(12,4);r=graph_records(f);assert len(r)==12
    for g in r:assert g['edges'].max()<len(g['spot_ids']) and len(set(g['spot_ids']))==len(g['spot_ids'])
    p=tmp_path/'05_tissue_graph.pt';torch.save(tensor_bundle(r),p);b=torch.load(p,weights_only=True);assert b[0]['spot_ids']==r[0]['spot_ids'];assert np.array_equal(b[0]['edge_index'].numpy(),r[0]['edges'])


def test_graph_smoke():
    f,_=synthetic_spots(20,3);r=graph_benchmark(graph_records(f),epochs=1);assert r.probability.between(0,1).all() and r.groupby('model').donor_id.nunique().nunique()==1


def test_target_boundary_neighbourhood():
    f,_=synthetic_spots(12,3);x=neighbourhood_image(f);g=f.copy();g[GENES]=1e8;assert np.array_equal(neighbourhood_image(g),x)


def test_gaussian_gradient_and_group_quantile():
    m=ConditionalGaussian(3,2);mu,s=m(torch.ones(4,3));loss=gaussian_nll(mu,s,torch.ones(4,2));loss.backward();assert (s>0).all() and torch.isfinite(m.mean.weight.grad).all()
    y=np.arange(1,5,dtype=float)[:,None];assert group_conformal(y,np.zeros_like(y),np.ones_like(y),np.arange(4),alpha=.2)==4
    assert np.isinf(group_conformal(y,np.zeros_like(y),np.ones_like(y),np.zeros(4),alpha=.2))


def test_prediction_schema_reject_target_as_input():
    f,x,y,inp,tgt,u=independent_pairs('blood_to_tissue',12);bad=inp.copy();bad[0]=tgt[0]
    with pytest.raises(ValueError):estimate(f,x,y,bad,tgt,u,'blood_to_tissue',epochs=1)


def test_conditional_smoke_and_reference_not_modified():
    f,_=synthetic_spots(28,3);p=image_task(f,epochs=1);validate_estimates(p);assert set(p.reference_state)=={'simulated'} and set(p.estimate_state)=={'estimated_from_simulated'}
    a=p[p.model=='conditional_gaussian'];keys=KEY+['gene_id'];ref=f.melt(id_vars=KEY,value_vars=GENES,var_name='gene_id',value_name='raw_ref');m=a.merge(ref,on=keys,validate='one_to_one');assert np.allclose(m.reference,m.raw_ref)
    d=donor_metrics(p);assert d.MAE.ge(0).all();assert not aggregate(d).empty;assert not gene_metrics(p).empty;assert not spatial_null(p,draws=3).empty
    out=export_features(p);validate_export(out);row=out.iloc[0];q=query_gene(out,gene_id=row.gene_id,donor_id=row.donor_id,task_id=row.task_id,state=row.state);assert q['status']=='available' and q['evidence_class']=='not_laboratory_evidence'
    out.loc[out.state.str.startswith('estimated'),'evidence_class']='laboratory_evidence'
    with pytest.raises(ValueError):validate_export(out)


def test_independent_modalities():
    a,*_=independent_pairs('blood_to_tissue',8);b,*_=independent_pairs('spectral_to_molecular',8);assert not set(a.source)&set(b.source)


def test_metrics_and_enrichment():
    assert np.isnan(corr([1,1],[2,3]));assert np.isclose(corr([1,2,3],[3,2,1]),-1)
    r=enrichment({'a','b'},{'a','b','c','d'},{'a_set':{'a','b'},'b_set':{'c','d'}});assert np.isclose(r.iloc[0].p,1/6) and np.isclose(r.iloc[0].BH_q,1/3)


def test_paired_donor_errors_reject_different_assay_units():
    data = pd.DataFrame({
        "task_id": ["t"] * 4, "source": ["s"] * 4,
        "split": ["test"] * 4, "donor_id": ["d1", "d2", "d1", "d2"],
        "model": ["conditional_gaussian"] * 2 + ["ridge"] * 2,
        "unit": ["log_RNA"] * 2 + ["relative_intensity"] * 2,
        "MAE": [1., 2., 2., 3.],
    })
    different = paired_bootstrap(data, "t", "conditional_gaussian")
    assert np.isnan(different["difference"])
    matched = paired_bootstrap(data.assign(unit="log_RNA"), "t", "conditional_gaussian")
    assert matched["n"] == 2 and matched["difference"] == -1.


def test_no_enrichment_sets_in_the_eligible_universe():
    output = enrichment({"a"}, {"a", "b"}, {"outside": {"c"}})
    assert output.empty
    assert list(output.columns) == ["set", "overlap", "set_size", "p", "BH_q"]
