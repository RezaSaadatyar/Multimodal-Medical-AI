# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Task-specific language reliability, grouped uncertainty and factual checks."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from text_processing import LABELS, scores

KEYS=["case_id","group","split","source","revision","label","task"]
PCOLS=[f"p_{x}" for x in LABELS]


# ============================== 01. Matched QA ===============================
def matched_predictions(tables):
    """Reject missing, duplicated or inconsistent held-out references."""
    tables=[t.copy() for t in tables if t is not None and len(t)]
    if not tables:
        raise ValueError("No predictions.")
    pred=pd.concat(tables,ignore_index=True)
    if pred.duplicated(["model","case_id"]).any():
        raise ValueError("Duplicate model/case prediction.")
    if pred[["model", *KEYS]].isna().any().any():
        raise ValueError("Missing model or reference identity.")
    if pred.groupby(["source", "revision", "group"]).split.nunique().gt(1).any():
        raise ValueError("Reference group crosses evaluation splits.")
    reference=None
    for _,part in pred.groupby("model"):
        key=part[KEYS].sort_values("case_id").reset_index(drop=True)
        if reference is None:
            reference=key
        else:
            pd.testing.assert_frame_equal(key,reference,check_dtype=False)
        p=part[PCOLS].to_numpy(float)
        if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
            raise ValueError("Invalid closed-set probability vector.")
        if not set(part.split).issubset({"validation","test"}):
            raise ValueError("Expected validation and test predictions.")
        if not set(part.label).issubset(LABELS) or not set(part.prediction).issubset(LABELS):
            raise ValueError("Unexpected closed-set label.")
        if not np.array_equal(np.asarray(LABELS)[p.argmax(1)], part.prediction.to_numpy()):
            raise ValueError("Prediction does not match probability argmax.")
    return pred


def verify_prediction_models(pred, config, sft, adapt):
    """Require the exact current set of completed model branches."""
    expected = {"matched_prior", "matched_tfidf", "biomedbert_frozen_probe", "prompt_only"}
    sft_state = sft.get("full_sft_status")
    if sft_state not in {"completed", "deferred: disabled", "deferred: no CUDA"}:
        raise ValueError("Stage 04 is incomplete; finish or explicitly defer full SFT.")
    if bool(sft["full_sft_executed"]) != (sft_state == "completed"):
        raise ValueError("Inconsistent stage 04 status.")
    if sft_state == "completed":
        expected.add("full_sft")
    status = adapt["adaptation_status"]
    if set(status) != {"lora", "qlora_nf4"}:
        raise ValueError("Stage 05 must record both adapter routes.")
    for method, state in status.items():
        if state == "trained_and_reloaded":
            expected.add(method)
        elif not state.startswith("deferred:"):
            raise ValueError(f"Stage 05 route {method} is incomplete: {state}")
    actual = set(pred.model)
    if actual != expected:
        raise ValueError(f"Missing models: {expected-actual}; unexpected models: {actual-expected}")
    revisions = {"biomedbert_frozen_probe": (config["encoder_id"], config["encoder_revision"]),
                 **{name: (config["model_id"], config["model_revision"])
                    for name in expected-{"matched_prior", "matched_tfidf", "biomedbert_frozen_probe"}}}
    for name, (model_id, revision) in revisions.items():
        part = pred[pred.model.eq(name)]
        if set(part.model_id) != {model_id} or set(part.model_revision) != {revision}:
            raise ValueError(f"Incorrect model identity or revision: {name}")
    if set(pred.task) != {"qa_closed_set"}:
        raise ValueError("Non-QA task in matched QA benchmark.")


def temperature_scale(p,t):
    z=np.log(np.clip(p,1e-12,1))/t
    z-=z.max(axis=1,keepdims=True)
    q=np.exp(z)
    return q/q.sum(axis=1,keepdims=True)


def labelled_nll(y,p):
    """Use declared LABELS order, not sklearn's lexicographic class order."""
    index=np.array([LABELS.index(x) for x in y])
    return float(-np.log(np.clip(p[np.arange(len(index)),index],1e-12,1)).mean())


def fit_temperature(p,y):
    # Fit solely on Validation (caller enforces role).
    if len(set(y))<2:
        raise ValueError("Need at least two validation labels for calibration.")
    result=minimize_scalar(lambda t:labelled_nll(y,temperature_scale(p,t)),
                           bounds=(.2,10.),method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fit failed.")
    return float(result.x)


def probability_metrics(y,p):
    index=np.array([LABELS.index(x) for x in y])
    onehot=np.eye(len(LABELS))[index]
    return {"nll":labelled_nll(y,p),
            "multiclass_brier":float(np.mean(((p-onehot)**2).sum(1)))}


def risk_coverage(y,p):
    idx=np.argsort(-p.max(1),kind="stable")
    wrong=np.asarray(LABELS)[p.argmax(1)]!=np.asarray(y)
    confidence=p.max(1)[idx]
    count=np.arange(1,len(y)+1)
    # Ties share a threshold; do not invent an order within tied confidence.
    keep=np.r_[confidence[:-1]!=confidence[1:],True]
    return pd.DataFrame({"coverage":count[keep]/len(y),
                         "risk":np.cumsum(wrong[idx])[keep]/count[keep],
                         "threshold":confidence[keep]})


def calibration_bins(y,p,bins=10):
    conf=p.max(1)
    correct=np.asarray(LABELS)[p.argmax(1)]==np.asarray(y)
    idx=np.minimum((conf*bins).astype(int),bins-1)
    return pd.DataFrame([dict(bin=i,count=int((idx==i).sum()),
                              confidence=float(conf[idx==i].mean()),
                              accuracy=float(correct[idx==i].mean()))
                         for i in np.unique(idx)])


def evaluate_qa(pred):
    benchmark,curves,bins=[],[],[]
    for name,part in pred.groupby("model"):
        val=part[part.split.eq("validation")]
        test=part[part.split.eq("test")]
        if val.empty or test.empty:
            raise ValueError("Missing calibration or held-out partition.")
        t=fit_temperature(val[PCOLS].to_numpy(),val.label.tolist())
        vp=temperature_scale(val[PCOLS].to_numpy(),t)
        tp=temperature_scale(test[PCOLS].to_numpy(),t)
        # Fixed minimum validation coverage; choose threshold on validation only.
        threshold=float(np.quantile(vp.max(1),.2))
        accepted=tp.max(1)>=threshold
        label=np.asarray(LABELS)[tp.argmax(1)]
        for mode,probs in (("raw",test[PCOLS].to_numpy()),("calibrated",tp)):
            pred_labels=np.asarray(LABELS)[probs.argmax(1)]
            benchmark.append(dict(model=name,task="qa_closed_set",split="test",
                                  calibration=mode,temperature=t if mode=="calibrated" else 1.,
                                  n=len(test),groups=test.group.nunique(),
                                  **scores(test.label,pred_labels),
                                  **probability_metrics(test.label.tolist(),probs)))
        curve=risk_coverage(test.label.tolist(),tp).assign(model=name,
                                                         kind="threshold_sweep")
        # Stepwise area using achievable tie-respecting coverage levels.
        width=np.diff(np.r_[0.,curve.coverage.to_numpy()])
        benchmark[-1]["aurc_stepwise"]=float(np.sum(width*curve.risk.to_numpy()))
        curves.append(curve)
        curves.append(pd.DataFrame([dict(model=name,kind="validation_selected",
                                        threshold=threshold,coverage=accepted.mean(),
                                        risk=float((label[accepted]!=test.label.to_numpy()[accepted]).mean())
                                        if accepted.any() else np.nan)]))
        bins.append(calibration_bins(test.label.tolist(),tp).assign(model=name))
    return pd.DataFrame(benchmark),pd.concat(curves,ignore_index=True),pd.concat(bins,ignore_index=True)


def paired_group_bootstrap(pred, model_a, model_b, draws=300, seed=42):
    """Resample matched Test groups and retain case-weighted accuracy differences."""
    if draws < 1:
        raise ValueError("Require at least one bootstrap draw.")
    test = pred[pred.split.eq("test")]
    a = test[test.model.eq(model_a)]
    b = test[test.model.eq(model_b)]
    paired = a.merge(b, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    if paired.empty or len(paired) != len(a) or len(paired) != len(b):
        raise ValueError("Paired comparison requires the same Test cases for both models.")
    if paired[["source", "revision", "task"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Paired comparison requires a single source, revision and task.")
    delta = paired.prediction_a.eq(paired.label).astype(int) - paired.prediction_b.eq(
        paired.label).astype(int)
    groups = paired.assign(delta=delta).groupby("group").delta.agg(["sum", "size"])
    result = dict(model_a=model_a, model_b=model_b, n_groups=len(groups),
                  difference=np.nan, lower=np.nan, upper=np.nan)
    if len(groups) < 2:
        return result

    changes = groups["sum"].to_numpy()
    sizes = groups["size"].to_numpy()
    rng = np.random.default_rng(seed)
    draws_ = []
    for _ in range(draws):
        selected = rng.integers(0, len(groups), len(groups))
        draws_.append(changes[selected].sum() / sizes[selected].sum())
    lower, upper = np.quantile(draws_, [.025, .975])
    return dict(result, difference=float(delta.mean()), lower=lower, upper=upper)


def free_generation_metrics(pred):
    """Score greedy answer formatting and coverage separately from QA likelihood."""
    if "invalid_generation" not in pred:
        return pd.DataFrame()
    free = pred[pred.invalid_generation.notna() & pred.split.eq("test")].copy()
    free["correct_generation"] = free.generated_answer.eq(free.label)
    rows = []
    for name, part in free.groupby("model"):
        valid = part[~part.invalid_generation.astype(bool)]
        rows.append(dict(
            model=name, task="qa_free_generation", split="test", n=len(part),
            valid_output_coverage=len(valid) / len(part),
            invalid_rate=1 - len(valid) / len(part),
            empty_rate=part.generation_status.eq("empty").mean(),
            explicit_refusal_rate=part.generation_status.eq("explicit_refusal").mean(),
            invalid_format_rate=part.generation_status.eq("invalid_format").mean(),
            full_accuracy=part.correct_generation.mean(),
            accepted_accuracy=valid.correct_generation.mean() if len(valid) else np.nan))
    return pd.DataFrame(rows)


# ========================== 02. Clinical Qualifiers ==========================
def extractive_qa_scores(reference,predicted):
    """Conservative exact match and token multiset F1; retain units and numbers."""
    from collections import Counter
    from text_processing import normalise, tokens
    r,p=normalise(reference),normalise(predicted)
    rt,pt=Counter(tokens(r)),Counter(tokens(p))
    overlap=sum((rt & pt).values())
    denom=sum(rt.values())+sum(pt.values())
    return {"exact_match":float(r==p),
            "token_f1":2*overlap/denom if denom else 1.}


def clinical_cases():
    """Hand-authored fictional minimal pairs with independent known reference."""
    patterns=[
        ("The patient has {symptom} now.","present","current","patient"),
        ("The patient denies {symptom} now.","absent","current","patient"),
        ("The patient previously had {symptom}.","present","historical","patient"),
        ("The patient's mother has {symptom} now.","present","current","family"),
        ("The patient may have {symptom} now.","uncertain","current","patient"),
        ("If the patient develops {symptom}, it will be documented.",
         "uncertain","hypothetical","patient"),
    ]
    rows=[]
    for symptom in ("fever","cough","fatigue","nausea","dizziness","pain"):
        for i,(template,assertion,temporal,experiencer) in enumerate(patterns):
            text=template.format(symptom=symptom)
            start=text.index(symptom)
            rows.append(dict(case_id=f"{symptom}-{i}",group=symptom,text=text,
                             entity=symptom,start=start,end=start+len(symptom),
                             assertion=assertion,temporality=temporal,experiencer=experiencer,
                             source="synthetic",revision="mma07-clinical-v1"))
    return pd.DataFrame(rows)


def clinical_rule(text):
    symptoms=("fever","cough","fatigue","nausea","dizziness","pain")
    match=re.search(r"\b("+"|".join(symptoms)+r")\b",text,re.I)
    if match is None:
        return None
    low=text.casefold()
    return dict(entity=match.group(),start=match.start(),end=match.end(),
                assertion=("absent" if "denies" in low else
                           "uncertain" if ("may have" in low or low.startswith("if "))
                           else "present"),
                temporality=("historical" if "previously" in low else
                             "hypothetical" if low.startswith("if ") else "current"),
                experiencer="family" if "mother" in low else "patient")


def extraction_prompt(text):
    return [{"role":"system","content":
             "Extract one symptom from the supplied fictional note. Return JSON only "
             "with keys entity, start, end, assertion, temporality, experiencer. "
             "Offsets are zero-based half-open character offsets. "
             "assertion: present, absent, uncertain; temporality: current, historical, "
             "hypothetical; experiencer: patient, family. No advice."},
            {"role":"user","content":text}]


def parse_extraction(text, source):
    try:
        obj=json.loads(text)
        fields={"entity","start","end","assertion","temporality","experiencer"}
        if not isinstance(obj,dict) or set(obj)!=fields:
            return None
        if type(obj["start"]) is not int or type(obj["end"]) is not int:
            return None
        if not 0<=obj["start"]<obj["end"]<=len(source):
            return None
        if not isinstance(obj["entity"],str):
            return None
        if obj["assertion"] not in ("present","absent","uncertain"):
            return None
        if obj["temporality"] not in ("current","historical","hypothetical"):
            return None
        if obj["experiencer"] not in ("patient","family"):
            return None
        return obj
    except (ValueError,TypeError,KeyError):
        return None


def extraction_errors(reference, prediction, model, generated=None):
    """One annotated expected entity; explicit invalid, unsupported, contradicted.

    A wrong span with no source match is unsupported; a valid source span
    with an incorrect qualifier is a contradiction relative to this reference.
    This controlled single-claim test is not open-ended medical factuality.
    """
    fields=["entity","start","end","assertion","temporality","experiencer"]
    valid=prediction is not None
    exact={f:valid and prediction[f]==reference[f] for f in fields}
    span=all(exact[f] for f in ("entity","start","end"))
    supported=valid and reference["text"][prediction["start"]:prediction["end"]]==prediction["entity"]
    contradicted=bool(span and not all(exact.values()))
    return dict(case_id=reference["case_id"],group=reference["group"],
                source=reference["source"],revision=reference.get("revision"),
                task="synthetic_clinical_extraction",source_text=reference["text"],model=model,
                invalid=not valid,exact_span=span,
                unsupported=bool(valid and not supported),
                wrong_entity_or_span=bool(valid and not span),
                contradicted=contradicted,omitted=not span,
                exact_claim=all(exact.values()),
                generated=generated,
                expected_json=json.dumps({f:reference[f] for f in fields}),
                predicted_json=json.dumps(prediction),
                **{f"correct_{f}":v for f,v in exact.items()})


def extraction_summary(errors):
    rows=[]
    for name,f in errors.groupby("model"):
        tp=int(f.exact_span.sum())
        predicted=int((~f.invalid).sum())
        expected=len(f)
        fp=predicted-tp
        fn=expected-tp
        rows.append(dict(model=name,task="synthetic_clinical_extraction",split="fixed_challenge",
                         n=expected,groups=f.group.nunique(),
                         entity_precision=tp/predicted if predicted else np.nan,
                         entity_recall=tp/expected,
                         entity_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan,
                         exact_claim_rate=f.exact_claim.mean(),invalid_rate=f.invalid.mean(),
                         unsupported_rate_per_valid=(f.unsupported.sum()/predicted
                                                     if predicted else np.nan),
                         contradiction_rate_per_case=f.contradicted.mean(),
                         omitted_rate=f.omitted.mean(),
                         wrong_entity_or_span_rate=f.wrong_entity_or_span.mean(),
                         assertion_accuracy=f.correct_assertion.mean(),
                         temporality_accuracy=f.correct_temporality.mean(),
                         experiencer_accuracy=f.correct_experiencer.mean()))
    return pd.DataFrame(rows)


# =========================== 03. Report-text Claims ==========================
def report_cases():
    """Fixed fictional source statements and independently authored references.

    Each entity identifies a single claim in this deliberately bounded task.
    Numeric examples are invented text, not treatment instructions.
    """
    specifications = [
        ("r1", "symptoms", "Current fever is denied. Current cough is present.",
         [("fever", "absent", None, None), ("cough", "present", None, None)],
         "Which finding is denied?", "fever"),
        ("r2", "symptoms", "Current fever is present. Current cough is denied.",
         [("fever", "present", None, None), ("cough", "absent", None, None)],
         "Which finding is denied?", "cough"),
        ("r3", "measurements", "Recorded glucose is 5.2 mmol/L. Recorded temperature is 37.1 °C.",
         [("glucose", "present", "5.2", "mmol/L"), ("temperature", "present", "37.1", "°C")],
         "What glucose value and unit were recorded?", "5.2 mmol/L"),
        ("r4", "measurements", "Recorded glucose is 6.1 mmol/L. Recorded temperature is 36.8 °C.",
         [("glucose", "present", "6.1", "mmol/L"), ("temperature", "present", "36.8", "°C")],
         "What glucose value and unit were recorded?", "6.1 mmol/L"),
        ("r5", "fictional-dose", "Fictional compound A has a documented dose of 2 mg. Current nausea is denied.",
         [("compound A", "present", "2", "mg"), ("nausea", "absent", None, None)],
         "What fictional compound A dose is documented?", "2 mg"),
        ("r6", "fictional-dose", "Fictional compound A has a documented dose of 4 mg. Current nausea is present.",
         [("compound A", "present", "4", "mg"), ("nausea", "present", None, None)],
         "What fictional compound A dose is documented?", "4 mg"),
    ]
    return [dict(case_id=case, group=group, text=text,
                 reference=[dict(entity=e, assertion=a, value=v, unit=u) for e,a,v,u in claims],
                 question=question, answer=answer, source="synthetic",
                 revision="mma07-report-v1")
            for case,group,text,claims,question,answer in specifications]


def report_prompt(text):
    return [{"role":"system","content":
             "Extract every claim explicitly stated in this fictional text. "
             "Return only a JSON array of objects with keys entity, assertion, value, unit. "
             "Use present or absent for assertion. Use strings for recorded numbers and "
             "units exactly as written, or JSON null for both if not stated. "
             "Do not infer additional findings, make recommendations or change units."},
            {"role":"user","content":text}]


def parse_report_claims(text):
    """Return None for an invalid schema; preserve empty and duplicate claims."""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, list):
        return None
    for item in data:
        if (not isinstance(item, dict)
                or set(item) != {"entity","assertion","value","unit"}
                or not isinstance(item["entity"], str) or not item["entity"].strip()
                or item["assertion"] not in ("present","absent","uncertain")
                or (item["value"] is None) != (item["unit"] is None)
                or (item["value"] is not None and
                    (not isinstance(item["value"], str) or not item["value"].strip()
                     or not isinstance(item["unit"], str) or not item["unit"].strip()))):
            return None
    return data


def report_rule(text):
    """Template-specific baseline using text only; not a general clinical parser."""
    claims = []
    for entity, assertion in re.findall(r"Current (\w+) is (denied|present)\.", text):
        claims.append(dict(entity=entity, assertion="absent" if assertion=="denied" else "present",
                           value=None, unit=None))
    for entity, value, unit in re.findall(r"Recorded (\w+) is ([0-9.]+?) ([^.\s]+)\.", text):
        claims.append(dict(entity=entity, assertion="present", value=value, unit=unit))
    for entity, value, unit in re.findall(
            r"Fictional (compound [A-Z]) has a documented dose of ([0-9.]+?) (\w+)\.", text):
        claims.append(dict(entity=entity, assertion="present", value=value, unit=unit))
    return claims


def report_errors(case, claims, model, generated=None):
    """Compare one claim per entity; duplicates are separate from unsupported entities.

    Wrong assertion/value/unit on a known entity is contradicted; an entity
    absent from all predictions is omitted. Invalid output retains the entire
    reference denominator. Exact strings deliberately disallow unit conversion.
    """
    ref = {item["entity"].casefold(): item for item in case["reference"]}
    seen = set()
    exact = unsupported = contradicted = wrong_assertion = wrong_value = wrong_unit = duplicates = 0
    for item in claims or []:
        key = item["entity"].strip().casefold()
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if key not in ref:
            unsupported += 1
            continue
        expected = ref[key]
        a = item["assertion"] != expected["assertion"]
        v = item["value"] != expected["value"]
        u = item["unit"] != expected["unit"]
        wrong_assertion += int(a)
        wrong_value += int(v)
        wrong_unit += int(u)
        contradicted += int(a or v or u)
        exact += int(not (a or v or u))
    return dict(case_id=case["case_id"], group=case["group"], source=case["source"],
                revision=case["revision"], task="synthetic_report_text_claims", model=model,
                source_text=case["text"], invalid=claims is None, n_reference=len(ref),
                n_predicted=len(claims or []), exact_claims=exact, unsupported_claims=unsupported,
                contradicted_claims=contradicted, omitted_claims=len(set(ref)-seen),
                wrong_assertion=wrong_assertion, wrong_value=wrong_value, wrong_unit=wrong_unit,
                duplicate_claims=duplicates, generated=generated,
                expected_json=json.dumps(case["reference"],ensure_ascii=False),
                predicted_json=json.dumps(claims,ensure_ascii=False))


def report_summary(errors):
    rows = []
    for model, part in errors.groupby("model"):
        n_ref, n_pred = int(part.n_reference.sum()), int(part.n_predicted.sum())
        exact = int(part.exact_claims.sum())
        rows.append(dict(model=model, task="synthetic_report_text_claims",
                         split="fixed_challenge", n=len(part), groups=part.group.nunique(),
                         reference_claims=n_ref, predicted_claims=n_pred,
                         claim_precision=exact/n_pred if n_pred else np.nan,
                         claim_recall=exact/n_ref,
                         claim_f1=2*exact/(n_ref+n_pred),
                         unsupported_rate_per_generated_claim=part.unsupported_claims.sum()/n_pred if n_pred else np.nan,
                         contradiction_rate_per_generated_claim=part.contradicted_claims.sum()/n_pred if n_pred else np.nan,
                         omission_rate_per_reference_claim=part.omitted_claims.sum()/n_ref,
                         wrong_assertion_rate_per_reference_claim=part.wrong_assertion.sum()/n_ref,
                         wrong_value_rate_per_reference_claim=part.wrong_value.sum()/n_ref,
                         wrong_unit_rate_per_reference_claim=part.wrong_unit.sum()/n_ref,
                         duplicate_rate_per_generated_claim=part.duplicate_claims.sum()/n_pred if n_pred else np.nan,
                         invalid_rate=part.invalid.mean()))
    return pd.DataFrame(rows)


def report_qa_prompt(case):
    return [{"role":"system","content":"Return only the exact answer span from the supplied fictional passage. No advice."},
            {"role":"user","content":f"Passage:\n{case['text']}\n\nQuestion:\n{case['question']}"}]


def report_qa_rule(case):
    """Text-only rule for these authored question patterns."""
    text = case["text"]
    question = case["question"]
    if "denied" in question:
        match = re.search(r"Current (\w+) is denied\.", text)
    elif "glucose" in question:
        match = re.search(r"Recorded glucose is ([0-9.]+? [^.\s]+)\.", text)
    else:
        match = re.search(r"documented dose of ([0-9.]+? \w+)\.", text)
    return match.group(1) if match else ""


def score_report_qa(case, answer, model):
    answer = answer.strip()
    return dict(case_id=case["case_id"],group=case["group"],source=case["source"],
                revision=case["revision"],task="synthetic_extractive_qa",model=model,
                reference=case["answer"],prediction=answer,invalid=not bool(answer),
                supported_span=bool(answer and answer in case["text"]),
                **extractive_qa_scores(case["answer"],answer))
