"""Targeted synthetic numerical checks; no full notebook or model training."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'medical_vision_language_models_multimodal_generative_ai/code/src'))
from vision_language_tokens import (phantoms,grouped_split,validate_split,patchify,
                                    tokenize,contrastive_loss,rank_gallery,wrong_images)
from vlm_architectures import (TinyVLM,shifted_loss,qa_batch,qa_tensors,predict_qa,
                               BOS,LEFT,RIGHT,YES,EOS)
from spatial_grounding import (world,voxel,volume_ml,physical_error,overlap,Grounder,
                               volumes,coordinate_grid,measurement_exchange)
from multimodal_generation import fidelity,mip07_exchange,parse_report_tokens,parse_report_json,report_reference
from multimodal_instruction import messages,pil_image
from vlm_evaluation import (answer_status,qa_summary,claim_errors,exact_roster,
                            temperature_fit,risk_coverage,paired_bootstrap,selective_test)

torch.set_num_threads(1)


def test_patch_order():
    x=torch.arange(16).reshape(1,1,4,4)
    assert patchify(x,2).tolist()==[[[0,1,4,5],[2,3,6,7],[8,9,12,13],[10,11,14,15]]]
    with pytest.raises(ValueError):patchify(x,3)


def test_tokens_and_budget():
    ids,mask=tokenize(['left absent']);assert ids[0,:4].tolist()==[1,4,7,2]
    assert mask.sum()==4
    with pytest.raises(ValueError):tokenize(['left absent'],limit=3)


def test_group_split_and_wrong_image():
    f,x=phantoms(32);f=grouped_split(f);validate_split(f);idx=wrong_images(f,'left')
    assert (f.left.to_numpy()!=f.left.iloc[idx].to_numpy()).all()
    assert (f.group_id.to_numpy()!=f.group_id.iloc[idx].to_numpy()).all()
    assert (f.split.to_numpy()==f.split.iloc[idx].to_numpy()).all()
    f.loc[0,'split']='test' if f.split.iloc[1]!='test' else 'train'
    with pytest.raises(ValueError):validate_split(f)


def test_multi_positive_loss():
    a=torch.randn(3,4,requires_grad=True);b=torch.randn(3,4,requires_grad=True)
    allpos=torch.ones(3,3,dtype=torch.bool);assert contrastive_loss(a,b,allpos).abs()<1e-6
    loss=contrastive_loss(a,b,torch.eye(3,dtype=torch.bool));loss.backward();assert torch.isfinite(a.grad).all() and a.grad.abs().sum()>0
    with pytest.raises(ValueError):contrastive_loss(a,b,torch.zeros(3,3,dtype=torch.bool))


def test_gallery_tie_and_missing_positive():
    r=rank_gallery([[.5,.5]],['q'],['b','a'],[[True,False]])
    assert r['rank'].iloc[0]==2 and r.top_id.iloc[0]=='a'
    with pytest.raises(ValueError):rank_gallery([[.5,.5]],['q'],['b','a'],[[False,False]])


@pytest.mark.parametrize('mode',['prefix','cross'])
def test_causal_gradient_and_missing_mask(mode):
    torch.manual_seed(42);m=TinyVLM(mode,freeze_visual=True).eval();x=torch.randn(2,1,32,32)
    ids=torch.tensor([[BOS,LEFT,YES,EOS],[BOS,RIGHT,YES,EOS]])
    y=ids.clone();y[:,:2]=-100
    z=m(x,ids);shifted_loss(z,y).backward();assert m.encoder.weight.grad is None
    assert m.connector[0].weight.grad.abs().sum()>0
    changed=ids.clone();changed[:,2]=6
    with torch.no_grad():
        assert torch.allclose(z[:,:2],m(x,changed)[:,:2],atol=1e-5)
        assert not torch.allclose(m(x,ids),m(torch.zeros_like(x),ids))
        assert torch.isfinite(m(x,ids,torch.zeros(2,16,dtype=torch.bool))).all()
        p=predict_qa(m,x,ids[:,1],'missing_image');assert torch.allclose(p.sum(1),torch.ones(2))


def test_shifted_loss_manual():
    z=torch.randn(1,4,12);labels=torch.tensor([[-100,-100,YES,EOS]])
    expected=-torch.log_softmax(z[0,1],0)[YES]/2-torch.log_softmax(z[0,2],0)[EOS]/2
    assert torch.allclose(shifted_loss(z,labels),expected)
    with pytest.raises(ValueError):shifted_loss(z,torch.full_like(labels,-100))


def test_real_image_message_and_shape():
    a=np.zeros((1,32,32),np.float32);assert pil_image(a).mode=='RGB'
    assert messages('Question?')[0]['content'][0]=={'type':'image'}
    assert len(messages('Question?'))==1 and len(messages('Question?','yes'))==2
    with pytest.raises(ValueError):pil_image(a+2)


def test_affine_volume_and_roundtrip():
    a=np.diag([3.,2.,1.,1.]);a[:3,3]=[5,6,7];p=[1,2,3]
    assert np.allclose(world(p,a),[8,10,10]);assert np.allclose(voxel(world(p,a),a),p)
    assert np.isclose(volume_ml(np.ones((2,3,4)),a),.144)
    assert np.isclose(physical_error([1,0,0],[0,0,0],a),3)
    with pytest.raises(ValueError):volume_ml(np.ones((2,2,2)),np.zeros((4,4)))


@pytest.mark.parametrize('mode',['2d','3d','text'])
def test_spatial_shapes_and_gradients(mode):
    _,x,m,a=volumes(2);c=coordinate_grid(x.shape[-3:],a);model=Grounder(mode)
    out=model(torch.tensor(x),torch.tensor([0,1]),torch.tensor(c));assert out.shape==torch.Size(x.shape[:1]+x.shape[-3:]);out.mean().backward();assert torch.isfinite(model.head.weight.grad).all()
    assert overlap(m[0,0],m[0,0])==(1.,1.)


def test_measurement_rejects_units():
    r=pd.DataFrame([dict(volume_id='a',region_id=0,frame='mm',unit='mL',source='s',release='v1',status='synthetic',value=2.)]);assert len(measurement_exchange(r,['a']))==1
    with pytest.raises(ValueError):measurement_exchange(r.assign(unit='mm'),['a'])


def test_image_fidelity_and_exchange():
    a=np.zeros((2,2));b=np.ones((2,2));assert fidelity(a,b)==dict(mae=1.,mse=1.,psnr=0.)
    assert np.isinf(fidelity(a,a)['psnr'])
    m=pd.DataFrame([dict(pair_id='a',source='s',release='v1',split='test',condition_id='q',frame='pixel',status='synthetic',method='control',data_range=1.)]);assert len(mip07_exchange(m,[a],[b],['a'],['a']))==1
    with pytest.raises(ValueError):mip07_exchange(m,[a],[b],['a'],['b'])
    with pytest.raises(ValueError):mip07_exchange(m.assign(status='observed'),[a],[b],['a'],['a'])


def test_claims_units_duplicates_and_omissions():
    r=[dict(region='left',finding='size',status='present',time='current',value=2.,unit='cm'),dict(region='right',finding='bright_region',status='absent',time='current')]
    p=[dict(r[0],value=20.,unit='mm'),dict(r[0]),dict(r[1],region='mid')]
    assert [x['category'] for x in claim_errors(r,p)]==['supported','duplicate','unsupported','omitted']
    assert claim_errors(r,[dict(r[0],status='absent')])[0]['category']=='contradicted'
    assert parse_report_tokens([8,11,2])[0]=='valid';assert parse_report_tokens([8])[0]=='invalid'


def test_invalid_refusal_denominators():
    f=pd.DataFrame([dict(status=s,prediction=p,reference=1) for s,p in [answer_status(x) for x in ['yes','no','unknown','','yes perhaps']]])
    m=qa_summary(f);assert m['overall_accuracy']==.2 and m['accepted_accuracy']==.5 and m['valid_rate']==.4 and m['invalid']==1 and m['refusal']==1


def test_exact_roster_and_bootstrap():
    f=pd.DataFrame(dict(case_id=['a','b','c'],group_id=['x','x','y'],reference=[1,0,1],prediction=[1,0,1]));g=f.assign(prediction=[0,0,0])
    assert paired_bootstrap(f,g,draws=20)['difference']==.75
    with pytest.raises(ValueError):exact_roster(f.iloc[:2],f,['case_id','group_id'])
    with pytest.raises(ValueError):exact_roster(pd.concat([f,f]),f,['case_id','group_id'])


def test_calibration_roles_and_ties():
    f=pd.DataFrame(dict(split=['validation']*4,reference=[1,0,1,0],p_yes=[.8,.2,.7,.4],p_no=[.2,.8,.3,.6]))
    assert temperature_fit(f)>0
    with pytest.raises(ValueError):temperature_fit(f.assign(split='test'))
    c,area=risk_coverage([1,0],[.8,.8]);assert len(c)==1 and area==.5


def test_parquet_roundtrip(tmp_path):
    pytest.importorskip('pyarrow')
    f,_=phantoms(12);p=tmp_path/'pairs.parquet';f.to_parquet(p,index=False);pd.testing.assert_frame_equal(f,pd.read_parquet(p))


def test_pinned_processor_boundary_if_available():
    pytest.importorskip('transformers')
    import os
    cache=os.environ.get('MMAI08_LOCAL_MODEL_CACHE')
    if not cache:pytest.skip('No explicit authorised local checkpoint cache')
    from transformers import AutoProcessor
    from multimodal_instruction import MODEL_ID,REVISION,encode
    proc=AutoProcessor.from_pretrained(MODEL_ID,revision=REVISION,cache_dir=cache,local_files_only=True,trust_remote_code=False)
    batch,n=encode(proc,np.zeros((1,32,32),np.float32),'Is the left region present?','no')
    assert batch['labels'][:,:n].eq(-100).all() and batch['labels'][:,n:].ne(-100).any()



def test_query_control_uses_the_query_and_ignores_image():
    model = Grounder("text").eval()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.weight[:, 0, 0, 0, 0] = 1
        model.query.weight.zero_()
        model.query.weight[1, 0] = 1
        x = torch.zeros((2, 1, 2, 2, 2))
        coords = torch.zeros((2, 3, 2, 2, 2))
        query = torch.tensor([0, 1])
        prediction = model(x, query, coords)
        assert torch.all(prediction[0] == 0) and torch.all(prediction[1] == 1)
        torch.testing.assert_close(prediction, model(x + 2, query, coords))


def test_measurement_requires_all_regions_in_the_same_frame():
    data = pd.DataFrame([dict(volume_id="a", region_id=0, frame="native_mm",
                              unit="mL", source="phantom", release="v1",
                              status="synthetic", value=2.)])
    with pytest.raises(ValueError, match="region roster"):
        measurement_exchange(data, ["a"], regions=(0, 1), frame="native_mm")
    with pytest.raises(ValueError, match="coordinate frame"):
        measurement_exchange(data, ["a"], regions=(0,), frame="other_mm")


def test_generation_rejects_duplicate_json_and_non_object_output():
    assert parse_report_json('{"left":"present","right":"absent"}')[0] == "valid"
    assert parse_report_json('{"left":"present","left":"absent","right":"absent"}')[0] == "invalid"
    assert parse_report_json('["left", "right"]')[0] == "invalid"


def test_tied_binary_score_uses_no_and_selects_on_validation():
    _, area = risk_coverage([0], [.5])
    assert area == 0.
    scores = pd.DataFrame(dict(split=["validation"] * 2, reference=[0, 1],
                               p_yes=[.1, .9], p_no=[.9, .1]))
    test = scores.assign(split="test", p_no=[.05, .51], p_yes=[.95, .49])
    result = selective_test(scores, test, temperature=1.)
    assert result["coverage"] == .5 and result["risk"] == 1.
    with pytest.raises(ValueError, match="Validation"):
        selective_test(test, test, temperature=1.)
