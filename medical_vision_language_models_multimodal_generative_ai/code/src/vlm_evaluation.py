# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Task-specific independent references, uncertainty and paired comparisons."""
import re
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit


def answer_status(text):
    s=str(text).strip().lower()
    if not s:return 'empty',None
    if re.search(r'\b(cannot|unable|not sure|unknown|can.t)\b',s):return 'refusal',None
    if s.rstrip('.!') in {'yes','no'}:return 'valid',int(s.rstrip('.!')=='yes')
    return 'invalid',None


def qa_summary(f):
    valid=f.status.eq('valid');correct=valid&f.prediction.eq(f.reference)
    return dict(n=len(f),valid_rate=valid.mean(),coverage=valid.mean(),overall_accuracy=correct.mean(),accepted_accuracy=correct[valid].mean() if valid.any() else np.nan,empty=int(f.status.eq('empty').sum()),refusal=int(f.status.eq('refusal').sum()),invalid=int(f.status.eq('invalid').sum()))


def exact_roster(table,expected,keys):
    if table.duplicated(keys).any() or expected.duplicated(keys).any():raise ValueError('Duplicate prediction or reference')
    actual=set(map(tuple,table[keys].itertuples(index=False,name=None)));want=set(map(tuple,expected[keys].itertuples(index=False,name=None)))
    if actual!=want:raise ValueError(f'Roster mismatch: missing {len(want-actual)}, extra {len(actual-want)}')


def claim_errors(reference,predicted,tolerance=0.05):
    """Compare each structured claim; no model self-rating or free-text truth.

    Value tolerance is relative, with explicit unit conversion mL/cm3 and mm/cm.
    Unassessable reference status does not count as a verified contradiction.
    """
    def key(c):return (c.get('finding'),c.get('region'),c.get('time'))
    def numeric(c):
        if c.get('value') is None:return None,None
        unit=c.get('unit');factor={'mm':('length',1),'cm':('length',10),'mL':('volume',1),'cm3':('volume',1),'mm3':('volume',.001)}
        dim,f=factor.get(unit,(unit,1));return dim,float(c['value'])*f
    refs={key(c):c for c in reference}
    if len(refs)!=len(reference):raise ValueError('Ambiguous reference claims')
    seen=set();out=[]
    for c in predicted:
        k=key(c);r=refs.get(k)
        if k in seen:status='duplicate'
        elif r is None:status='unsupported'
        elif r.get('status')=='unknown':status='unassessable'
        elif c.get('status')!=r.get('status') or c.get('severity')!=r.get('severity'):status='contradicted'
        else:
            ud,vd=numeric(c);ur,vr=numeric(r)
            status='supported' if ud==ur and ((vd is None and vr is None) or (vd is not None and vr is not None and np.isclose(vd,vr,rtol=tolerance,atol=1e-8))) else 'contradicted'
        seen.add(k);out.append(dict(region=k[1],finding=k[0],time=k[2],category=status))
    for k,r in refs.items():
        if k not in seen and r.get('status')!='unknown':out.append(dict(region=k[1],finding=k[0],time=k[2],category='omitted'))
    return out


def binary_nll(y,p):
    y=np.asarray(y);p=np.clip(np.asarray(p),1e-7,1-1e-7)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))


def temperature_fit(validation):
    if not validation.split.eq('validation').all() or validation.empty or validation.reference.nunique()<2:raise ValueError('Calibration needs validation only and both classes')
    p=probabilities(validation);y=validation.reference.to_numpy()
    result=minimize_scalar(lambda z:binary_nll(y,expit(logit(p)/np.exp(z))),bounds=(-3,3),method='bounded')
    if not result.success:raise RuntimeError('Calibration failed')
    return float(np.exp(result.x))


def probabilities(f):
    p=f.p_yes.to_numpy(float);n=f.p_no.to_numpy(float)
    if not np.isfinite(p).all() or not np.isfinite(n).all() or (p<0).any() or (p>1).any() or (n<0).any() or not np.allclose(p+n,1,atol=1e-5) or not f.reference.isin([0,1]).all():raise ValueError('Invalid NO/YES probabilities')
    return np.clip(p,1e-7,1-1e-7)


def risk_coverage(y,p):
    """Ties included as whole groups; right-step empirical AURC."""
    y=np.asarray(y);p=np.asarray(p);conf=np.maximum(p,1-p);correct=(p>=.5)==y
    order=np.argsort(-conf,kind='stable');c=conf[order];err=np.cumsum(~correct[order]);n=len(c)
    if n==0:raise ValueError('Empty evaluation')
    k=np.r_[np.flatnonzero(c[:-1]!=c[1:])+1,n];coverage=k/n;risk=err[k-1]/k
    return pd.DataFrame(dict(coverage=coverage,risk=risk,threshold=c[k-1])),float(np.sum(np.diff(np.r_[0,coverage])*risk))


def paired_bootstrap(a,b,draws=500,seed=42):
    """Equal-weight group mean difference; conditional on fitted models."""
    keys=['case_id','group_id'];exact_roster(a,b,keys)
    f=a.merge(b,on=keys,validate='one_to_one',suffixes=('_a','_b'))
    if not f.reference_a.eq(f.reference_b).all():raise ValueError('Incompatible paired references')
    diff=(f.prediction_a.eq(f.reference_a).astype(float)-f.prediction_b.eq(f.reference_b).astype(float)).groupby(f.group_id).mean().to_numpy()
    if len(diff)<2:raise ValueError('At least two independent groups')
    rng=np.random.default_rng(seed);dist=rng.choice(diff,(draws,len(diff)),replace=True).mean(1)
    return dict(groups=len(diff),difference=diff.mean(),lower=np.quantile(dist,.025),upper=np.quantile(dist,.975))


def open_answer_scores(reference,prediction):
    """Conservative case/whitespace normalisation; preserve units and punctuation."""
    from collections import Counter
    def norm(s):return ' '.join(str(s).casefold().split())
    a,b=norm(reference),norm(prediction)
    exact=int(a==b);x,y=Counter(a.split()),Counter(b.split());common=sum((x&y).values())
    den=sum(x.values())+sum(y.values());return {'exact_match':exact,'token_f1':2*common/den if den else 1.}
