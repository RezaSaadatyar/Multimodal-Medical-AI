# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Focused MMAI07 tests; no full notebook, dataset download or model training."""
import os
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "medical_nlp_large_language_models"
sys.path.insert(0, str(STUDY / "code" / "src"))

from text_processing import (tokens, bpe_demo, synthetic_cases, grouped_cases,
                             validate_cases, fit_baselines)
from transformer import (scaled_attention, attention_mask, EducationalLM,
                         causal_loss, masked_tokens)
from medical_lm import LABELS, messages, response_tokens, parse_answer
from instruction_data import encode_chat, collate, shifted_loss
from adaptation import LoRALinear
from language_evaluation import (matched_predictions, labelled_nll,
                                 probability_metrics, risk_coverage,
                                 fit_temperature, clinical_cases, clinical_rule,
                                 parse_extraction, extraction_errors,
                                 extraction_summary, extractive_qa_scores,
                                 report_cases, report_rule, report_errors, report_summary,
                                 parse_report_claims, report_qa_rule, score_report_qa,
                                 verify_prediction_models, paired_group_bootstrap)


# ============================ 01. Text and Splits ============================
def test_token_boundaries_and_bpe():
    assert tokens("No fever; glucose 5.2 mmol/L.") == [
        "No", "fever", ";", "glucose", "5.2", "mmol", "/", "L", "."]
    assert bpe_demo(["fever","feverish","fever"]) == bpe_demo(
        ["fever","feverish","fever"])


def test_grouped_splits_and_train_only_vocabulary():
    frame = grouped_cases(synthetic_cases())
    pd.testing.assert_frame_equal(frame,grouped_cases(synthetic_cases()))
    assert frame.groupby("group").split.nunique().max() == 1
    frame.loc[frame.split.eq("test"),"context"] += " HeldoutOnlyToken"
    _,_,models=fit_baselines(frame)
    assert "HeldoutOnlyToken" not in models["tfidf"].steps[0][1].vocabulary_
    bad=frame.copy()
    group=bad.group.iloc[0]
    ix=bad.index[bad.group.eq(group)][0]
    bad.loc[ix,"split"]="test" if bad.loc[ix,"split"]!="test" else "train"
    with pytest.raises(ValueError,match="Group overlap"):
        validate_cases(bad)


# ============================ 02. Attention and LM ===========================
def test_attention_matches_pytorch_and_all_masked():
    torch.manual_seed(1)
    q,k,v=(torch.randn(2,2,4,3) for _ in range(3))
    valid=torch.tensor([[1,1,1,0],[1,1,1,1]],dtype=torch.bool)
    mask=attention_mask(valid)
    actual,weights=scaled_attention(q,k,v,mask)
    expected=torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask)
    torch.testing.assert_close(actual,expected)
    assert not weights.triu(1).any()
    result,_=scaled_attention(q,k,v,torch.zeros_like(mask))
    assert torch.isfinite(result).all() and not result.any()


def test_causal_and_padding_invariance():
    torch.manual_seed(2)
    model=EducationalLM(12,width=16,heads=2,layers=1).eval()
    ids=torch.tensor([[1,6,7,2]])
    valid=ids.ne(0)
    with torch.no_grad():
        before,_=model(ids,valid)
        after,_=model(torch.tensor([[1,6,9,2]]),valid)
        padded,_=model(torch.tensor([[1,6,7,2,0,0]]),
                       torch.tensor([[1,1,1,1,0,0]],dtype=torch.bool))
    torch.testing.assert_close(before[:,:2],after[:,:2])
    torch.testing.assert_close(before,padded[:,:4])


def test_causal_shift_and_gradient():
    torch.manual_seed(3)
    logits=torch.randn(1,4,9,requires_grad=True)
    ids=torch.tensor([[1,6,2,0]])
    loss,n=causal_loss(logits,ids,ids.ne(0))
    expected=-(logits[0,0].log_softmax(-1)[6]+
               logits[0,1].log_softmax(-1)[2])/2
    torch.testing.assert_close(loss,expected)
    assert n==2
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert not logits.grad[:,2:].any()


def test_masked_lm_special_positions():
    ids=torch.tensor([[1,5,6,2,0]])
    masked,target=masked_tokens(ids,ids.ne(0),4,
                               torch.Generator().manual_seed(3))
    supervised=target.ne(-100)
    assert supervised.any()
    assert not supervised[0,[0,3,4]].any()
    assert torch.all(masked[supervised]==4)


# ========================== 03. Assistant-token Loss =========================
class CharacterTemplate:
    """A mock template used solely for boundary algorithm tests."""
    pad_token_id=2

    def apply_chat_template(self,messages,tokenize,add_generation_prompt=False):
        value="".join(f"<{m['role']}>{m['content']}</turn>" for m in messages)
        if add_generation_prompt:
            value+="<assistant>"
        return [ord(x)+3 for x in value]


def test_assistant_masks_multiturn_and_padding():
    tok=CharacterTemplate()
    prompt=messages("Does the passage support it?","Fictional evidence.")
    a=prompt+[{"role":"assistant","content":"yes"}]
    b=a+[{"role":"user","content":"Repeat."},
         {"role":"assistant","content":"no"}]
    first=encode_chat(tok,a,1024)
    second=encode_chat(tok,b,1024)
    prefix,full=response_tokens(tok,prompt,"yes")
    assert first["labels"][:len(prefix)]==[-100]*len(prefix)
    assert first["labels"][len(prefix):]==full[len(prefix):]
    assert sum(x!=-100 for x in second["labels"])==len("yes</turn>no</turn>")
    batch=collate([first,second],tok.pad_token_id)
    assert torch.all(batch["labels"][batch["attention_mask"]==0]==-100)
    with pytest.raises(ValueError,match="Overlong"):
        encode_chat(tok,a,3)


def test_response_only_loss_and_prompt_roles():
    torch.manual_seed(4)
    logits=torch.randn(1,5,8,requires_grad=True)
    labels=torch.tensor([[-100,-100,4,6,-100]])
    loss,n=shifted_loss(logits,labels)
    expected=-(logits[0,1].log_softmax(-1)[4]+
               logits[0,2].log_softmax(-1)[6])/2
    torch.testing.assert_close(loss,expected)
    assert n==2
    loss.backward()
    assert not logits.grad[0,[0,3,4]].any()
    assert [x["role"] for x in messages("Question","Passage")]==["system","user"]
    assert parse_answer("Yes.")=="yes"
    assert parse_answer("Yes, because...")=="INVALID"


def test_cached_real_chat_template():
    folder=os.environ.get("MMAI07_QWEN_TOKENIZER_DIR")
    if not folder:
        pytest.skip("Set MMAI07_QWEN_TOKENIZER_DIR to an authorised local tokenizer.")
    transformers=pytest.importorskip("transformers")
    tok=transformers.AutoTokenizer.from_pretrained(folder,local_files_only=True,
                                                   trust_remote_code=False)
    prompt=messages("Fictional question","Fictional context")
    full=prompt+[{"role":"assistant","content":"yes"}]
    encoded=encode_chat(tok,full,1024)
    prefix,expected=response_tokens(tok,prompt,"yes")
    assert encoded["input_ids"]==expected
    assert encoded["labels"][:len(prefix)]==[-100]*len(prefix)
    assert encoded["labels"][len(prefix):]==expected[len(prefix):]


def test_transformers_causal_shift_without_download():
    transformers=pytest.importorskip("transformers")
    config=transformers.GPT2Config(vocab_size=16,n_positions=8,n_embd=16,
                                    n_layer=1,n_head=2)
    model=transformers.GPT2LMHeadModel(config).eval()
    ids=torch.tensor([[1,3,4,2]])
    labels=torch.tensor([[-100,-100,4,2]])
    with torch.no_grad():
        output=model(input_ids=ids,labels=labels)
        loss,_=shifted_loss(output.logits,labels)
    torch.testing.assert_close(loss,output.loss)


# ============================== 04. Adaptation ===============================
def test_lora_initial_equivalence_gradients_and_merge():
    torch.manual_seed(5)
    base=torch.nn.Linear(6,4)
    x=torch.randn(3,6)
    expected=base(x).detach()
    layer=LoRALinear(base,rank=2,alpha=4)
    torch.testing.assert_close(layer(x),expected)
    layer(x).square().sum().backward()
    assert base.weight.grad is None and base.bias.grad is None
    assert layer.B.grad is not None and layer.B.grad.abs().sum()>0
    with torch.no_grad():
        layer.B.add_(.2)
    torch.testing.assert_close(layer(x),
        torch.nn.functional.linear(x,layer.merged_weight(),base.bias))


def test_peft_tiny_adapter_reload(tmp_path):
    transformers=pytest.importorskip("transformers")
    peft=pytest.importorskip("peft")
    torch.manual_seed(6)
    cfg=transformers.Qwen2Config(vocab_size=32,hidden_size=16,
        intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
        num_key_value_heads=1,max_position_embeddings=32)
    base=transformers.Qwen2ForCausalLM(cfg)
    initial={k:v.detach().clone() for k,v in base.state_dict().items()}
    model=peft.get_peft_model(base,peft.LoraConfig(
        r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    ids=torch.tensor([[1,3,5,2]])
    model(input_ids=ids,labels=ids).loss.backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    with torch.no_grad():
        for name,param in model.named_parameters():
            if "lora_B" in name:
                param.add_(.05)
    model.eval()
    expected=model(ids).logits.detach()
    model.save_pretrained(tmp_path,safe_serialization=True)
    original=transformers.Qwen2ForCausalLM(cfg)
    original.load_state_dict(initial)
    reloaded=peft.PeftModel.from_pretrained(original,tmp_path).eval()
    torch.testing.assert_close(reloaded(ids).logits.detach(),expected)


def test_bitsandbytes_actual_nf4_layer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable; no 4-bit runtime claim.")
    if torch.cuda.get_device_capability()[0]<6:
        pytest.skip("GPU capability below NF4 route requirement.")
    bnb=pytest.importorskip("bitsandbytes")
    layer=bnb.nn.Linear4bit(16,16,quant_type="nf4",
                           compress_statistics=True).cuda()
    assert isinstance(layer.weight,bnb.nn.Params4bit)
    assert layer.weight.quant_state is not None
    assert layer.weight.quant_state.quant_type=="nf4"
    assert layer.weight.quant_state.nested and layer.weight.quant_state.state2 is not None
    output=layer(torch.randn(2,16,device="cuda"))
    assert torch.isfinite(output).all()


# ============================ 05. Reliability ================================
def test_probability_label_order_and_tied_coverage():
    p=np.array([[.9,.05,.05],[.05,.9,.05],[.05,.05,.9]])
    y=["no","maybe","yes"]
    assert labelled_nll(y,p)==pytest.approx(-np.log(.9))
    assert probability_metrics(y,p)["multiclass_brier"]==pytest.approx(.015)
    assert fit_temperature(p,y)>0
    curve=risk_coverage(y,p)
    assert len(curve)==1 and curve.coverage.iloc[0]==1 and curve.risk.iloc[0]==0


def test_matched_prediction_identity():
    row=dict(case_id="1",group="g1",split="test",source="synthetic",
             revision="v1",label="no",task="qa_closed_set",model="a",
             prediction="no",p_no=.8,p_maybe=.1,p_yes=.1)
    a=pd.DataFrame([row])
    b=a.assign(model="b")
    assert len(matched_predictions([a,b]))==2
    with pytest.raises(AssertionError):
        matched_predictions([a,b.assign(label="yes")])
    with pytest.raises(ValueError,match="Duplicate"):
        matched_predictions([a,a])


def test_evaluation_rejects_group_leakage_and_unpaired_cases():
    row = dict(case_id="1", group="g1", split="test", source="synthetic",
               revision="v1", label="no", task="qa_closed_set", model="a",
               prediction="no", p_no=.8, p_maybe=.1, p_yes=.1)
    first = pd.DataFrame([row, dict(row, case_id="2"),
                          dict(row, case_id="3", group="g2", label="yes")])
    second = first.assign(model="b", prediction="maybe")
    paired = pd.concat([first, second], ignore_index=True)
    result = paired_group_bootstrap(paired, "a", "b", draws=10)
    assert result["n_groups"] == 2
    assert result["difference"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="same Test cases"):
        paired_group_bootstrap(pd.concat([first, second.iloc[:-1]]), "a", "b")
    crossing = first.assign(split=["validation", "test", "test"])
    with pytest.raises(ValueError, match="crosses evaluation splits"):
        matched_predictions([crossing])


def test_clinical_qualifiers_and_factuality_denominators():
    records=clinical_cases().to_dict("records")
    rule=pd.DataFrame([extraction_errors(r,clinical_rule(r["text"]),"rule")
                       for r in records])
    assert rule.exact_claim.all()
    r=records[1]
    assert r["assertion"]=="absent"
    incorrect=dict(clinical_rule(r["text"]),assertion="present")
    row=extraction_errors(r,incorrect,"bad")
    assert row["contradicted"] and not row["exact_claim"]
    invalid=extraction_errors(r,None,"bad")
    assert invalid["invalid"] and invalid["omitted"]
    assert parse_extraction("{}",r["text"]) is None
    assert parse_extraction("not JSON",r["text"]) is None
    summary=extraction_summary(pd.DataFrame([row,invalid])).iloc[0]
    assert summary.invalid_rate==.5
    assert summary.contradiction_rate_per_case==.5
    assert extractive_qa_scores("5.2 mmol/L","5.2 mmol/L")["exact_match"]==1
    assert extractive_qa_scores("5.2 mmol/L","2 mmol/L")["exact_match"]==0


# ========================== 06. Portable Artefacts ===========================
def test_parquet_and_stage_restore(tmp_path):
    pytest.importorskip("pyarrow")
    from python_modules.core.stage_outputs import ensure_stage_inputs
    frame=grouped_cases(synthetic_cases())[["case_id","group","split","label"]]
    original=tmp_path/"04_instruction_split.parquet"
    frame.to_parquet(original,index=False)
    output=tmp_path/"study"/"output"
    output.mkdir(parents=True)
    archive=tmp_path/"study_Notebook_04_Outputs.zip"
    with ZipFile(archive,"w") as zip_file:
        zip_file.write(original,original.name)
    restored=ensure_stage_inputs(output,4,(original.name,),upload_dir=tmp_path)
    pd.testing.assert_frame_equal(frame,pd.read_parquet(restored[0]))


def test_notebook_syntax_and_figure_links():
    import nbformat
    from IPython.core.inputtransformer2 import TransformerManager
    import xml.etree.ElementTree as ET
    for path in sorted((STUDY/"code"/"notebooks").glob("*.ipynb")):
        nb=nbformat.read(path,as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type=="code":
                compile(TransformerManager().transform_cell(cell.source),
                        str(path),"exec")
        image=STUDY/"images"/f"{path.name[:2]}_workflow.svg"
        assert image.is_file()
        assert ET.parse(image).getroot().get("viewBox")=="0 0 1700 816"



def test_report_claims_and_extractive_qa_denominators():
    import json
    cases=report_cases()
    for case in cases:
        claims=report_rule(case["text"])
        parsed=parse_report_claims(json.dumps(claims))
        row=report_errors(case,parsed,"rule")
        assert row["exact_claims"]==row["n_reference"]==row["n_predicted"]
        assert score_report_qa(case,report_qa_rule(case),"rule")["exact_match"]==1
    case=cases[4]
    claims=report_rule(case["text"])
    dose=next(x for x in claims if x["entity"]=="compound A")
    wrong=dict(dose,value="20",unit="g")
    hallucinated=dict(entity="unmentioned",assertion="present",value=None,unit=None)
    row=report_errors(case,[wrong,hallucinated],"error")
    assert row["contradicted_claims"]==row["wrong_value"]==row["wrong_unit"]==1
    assert row["unsupported_claims"]==row["omitted_claims"]==1
    invalid=report_errors(case,None,"error")
    summary=report_summary(pd.DataFrame([row,invalid])).iloc[0]
    assert summary.invalid_rate==.5
    assert summary.omission_rate_per_reference_claim==.75
    assert summary.unsupported_rate_per_generated_claim==.5
    assert parse_report_claims('[{"entity":"x"}]') is None
    assert parse_report_claims("[]")==[]
    repeated=report_errors(case,[dose,dose],"duplicate")
    assert repeated["duplicate_claims"]==1 and repeated["unsupported_claims"]==0


def test_current_model_set_and_prediction_argmax():
    from medical_lm import generation_status
    assert generation_status("No.")=="valid_label"
    assert generation_status("I cannot answer.")=="explicit_refusal"
    assert generation_status("")=="empty"
    assert generation_status("The answer is yes.")=="invalid_format"
    config=dict(model_id="decoder",model_revision="rev",encoder_id="encoder",
                encoder_revision="enc")
    sft=dict(full_sft_status="completed",full_sft_executed=True)
    adapt=dict(adaptation_status={"lora":"trained_and_reloaded","qlora_nf4":"deferred: no CUDA"})
    names=["matched_prior","matched_tfidf","biomedbert_frozen_probe","prompt_only","full_sft","lora"]
    rows=[]
    for name in names:
        rows.append(dict(model=name,model_id="encoder" if name=="biomedbert_frozen_probe" else "decoder",
                         model_revision="enc" if name=="biomedbert_frozen_probe" else "rev",
                         task="qa_closed_set"))
    table=pd.DataFrame(rows)
    verify_prediction_models(table,config,sft,adapt)
    with pytest.raises(ValueError,match="Missing models"):
        verify_prediction_models(table[table.model!="lora"],config,sft,adapt)
    with pytest.raises(ValueError,match="incomplete"):
        verify_prediction_models(table,dict(config),dict(sft,full_sft_status="running"),adapt)
    row=dict(case_id="1",group="g",split="test",source="synthetic",revision="v1",
             label="no",task="qa_closed_set",model="a",prediction="yes",
             p_no=.8,p_maybe=.1,p_yes=.1)
    with pytest.raises(ValueError,match="argmax"):
        matched_predictions([pd.DataFrame([row])])
