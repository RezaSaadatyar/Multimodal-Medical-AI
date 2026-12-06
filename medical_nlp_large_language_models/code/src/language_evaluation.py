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
    return pred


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
    """Paired case-group bootstrap, conditional on fitted models."""
    a=pred[(pred.model==model_a)&pred.split.eq("test")]
    b=pred[(pred.model==model_b)&pred.split.eq("test")]
    paired=a.merge(b,on=KEYS,suffixes=("_a","_b"),validate="one_to_one")
    groups=list(paired.groupby("group"))
    if len(groups)<2:
        return {"model_a":model_a,"model_b":model_b,"n_groups":len(groups),
                "difference":np.nan,"lower":np.nan,"upper":np.nan}
    def delta(f):
        return float(np.mean(f.prediction_a==f.label)-np.mean(f.prediction_b==f.label))
    rng=np.random.default_rng(seed)
    draws_=[delta(pd.concat([groups[i][1] for i in rng.integers(0,len(groups),len(groups))]))
            for _ in range(draws)]
    lo,hi=np.quantile(draws_,[.025,.975])
    return dict(model_a=model_a,model_b=model_b,n_groups=len(groups),
                difference=delta(paired),lower=lo,upper=hi)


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
                source=reference["source"],model=model,
                invalid=not valid,exact_span=span,
                unsupported=bool(valid and not supported),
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
                         assertion_accuracy=f.correct_assertion.mean(),
                         temporality_accuracy=f.correct_temporality.mean(),
                         experiencer_accuracy=f.correct_experiencer.mean()))
    return pd.DataFrame(rows)
