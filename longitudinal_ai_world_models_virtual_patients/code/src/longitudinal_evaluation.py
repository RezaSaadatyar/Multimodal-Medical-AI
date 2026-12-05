# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Patient-level conformal forecast intervals and bounded simulator comparisons."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from temporal_models import forecast_metrics

KEY=['patient_id','origin','horizon','split','task']


# ============================== 01. Conformal Q ==============================
def conformal_q(scores,alpha=.1):
    scores=np.asarray(scores,float)
    if not 0<alpha<1 or not len(scores) or not np.isfinite(scores).all():raise ValueError('Invalid calibration scores.')
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    return float(np.sort(scores)[k-1]) if k<=len(scores) else float('inf')


# ======================== 02. Validate Prediction Pair =======================
def validate_prediction_pair(a,b):
    for f in (a,b):
        if f.duplicated(KEY).any():raise ValueError('Duplicated comparison keys.')
    z=a.merge(b,on=KEY,how='outer',suffixes=('_a','_b'),indicator=True,validate='one_to_one')
    if not z._merge.eq('both').all() or not np.allclose(z.target_a,z.target_b,equal_nan=True):raise ValueError('Incompatible targets or prediction support.')
    return z


# ============================= 03. Interval Audit ============================
def interval_audit(frame,alpha=.1):
    rows=[]
    for model,g in frame.groupby('model'):
        cal=g[g.split.eq('calibration')].dropna(subset=['target']);test=g[g.split.eq('test')].dropna(subset=['target'])
        if set(cal.patient_id)&set(test.patient_id):raise ValueError('Calibration/test overlap.')
        if cal.empty or test.empty:raise ValueError('Calibration/test support missing.')
        for method in ('absolute','cqr') if 'lower' in g and g.lower.notna().all() else ('absolute',):
            scores=abs(cal.target-cal.prediction) if method=='absolute' else np.maximum(np.maximum(cal.lower-cal.target,cal.target-cal.upper),0)
            cg=cal.assign(score=scores); joint=conformal_q(cg.groupby('patient_id').score.max(),alpha)
            for mode in ('horizon','simultaneous'):
                covered=[]
                for h,t in test.groupby('horizon'):
                    q=conformal_q(cg[cg.horizon.eq(h)].groupby('patient_id').score.max(),alpha) if mode=='horizon' else joint
                    l,u=(t.prediction-q,t.prediction+q) if method=='absolute' else (t.lower-q,t.upper+q)
                    hit=(t.target>=l)&(t.target<=u);patient=pd.DataFrame({'patient_id':t.patient_id,'hit':hit,'width':u-l}).groupby('patient_id').agg({'hit':'all','width':'mean'});covered.append(patient.hit.rename(h))
                    rng=np.random.default_rng(59);v=patient.hit.to_numpy(float);boot=rng.choice(v,(200,len(v)),replace=True).mean(1)
                    rows.append(dict(model=model,method=method,mode=mode,horizon=h,patients=len(patient),q=q,coverage=v.mean(),coverage_low=np.quantile(boot,.025),coverage_high=np.quantile(boot,.975),width=patient.width.mean()))
                if mode=='simultaneous':
                    joint_hit=pd.concat(covered,axis=1).dropna().all(1);rows.append(dict(model=model,method=method,mode='joint',horizon=-1,patients=len(joint_hit),q=joint,coverage=joint_hit.mean(),width=np.nan))
    return pd.DataFrame(rows)


# ============================= 04. Paired Errors =============================
def paired_errors(a,b,seed=59):
    z=validate_prediction_pair(a,b).dropna(subset=['target_a','prediction_a','prediction_b']);z=z[z.split.eq('test')];out=[]
    for h,g in z.groupby('horizon'):
        d=(abs(g.prediction_b-g.target_b)-abs(g.prediction_a-g.target_a));p=d.groupby(g.patient_id).mean().to_numpy();rng=np.random.default_rng(seed);boot=rng.choice(p,(300,len(p)),replace=True).mean(1);out.append(dict(task='paired_absolute_error_delta',model=f'{b.model.iloc[0]} minus {a.model.iloc[0]}',horizon=h,patients=len(p),delta=p.mean(),low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
    return pd.DataFrame(out)


ACTIONS=np.array([0.,.15,.30,.45,.60,.75,.90])


# =============================== 05. Simulator ===============================
def simulator(initial,rate,action,approx=False):
    """Known mathematical system, not a treatment-response model."""
    if not np.any(np.isclose(action,ACTIONS)):raise ValueError('Action outside registry.')
    fun=lambda t,z: -rate*z+action+(0 if approx else .08*np.sin(z))
    return float(solve_ivp(fun,(0,5),[initial],rtol=1e-8,atol=1e-10).y[0,-1])


# =============================== 06. Scenarios ===============================
def scenarios(seed=59,n=40,budget=3):
    if not 1<=budget<=len(ACTIONS):raise ValueError('Invalid budget.')
    rng=np.random.default_rng(seed);rows=[];traces=[]
    for i in range(n):
        initial=rng.uniform(.5,1.5);rate=rng.uniform(.2,.5);estimated=rate+rng.normal(0,.04)
        for policy in ('fixed','deterministic','bounded_planner'):
            if policy=='fixed':order=np.arange(budget)
            elif policy=='deterministic':order=np.linspace(0,len(ACTIONS)-1,budget,dtype=int)
            else:order=np.argsort([abs(simulator(initial,estimated,a,True)-1) for a in ACTIONS])[:budget]
            # Approximate simulator proposes actions; only queried reference values inform selection.
            results=[]
            for step,k in enumerate(order):
                a=ACTIONS[k];true=simulator(initial,rate,a);approx=simulator(initial,estimated,a,True);loss=abs(true-1)+.05*a;results.append((loss,a,true));traces.append(dict(scenario=i,policy=policy,step=step+1,action=a,initial=initial,rate=rate,estimated_rate=estimated,reference=true,approx=approx,discrepancy=true-approx,loss=loss,budget=budget))
            loss,a,out=min(results);rows.append(dict(scenario=i,policy=policy,action=a,reference=out,loss=loss,queries=budget,prior_sensitivity=abs(simulator(initial,estimated+.1,a,True)-simulator(initial,estimated-.1,a,True)),out_of_support=int(not .2<=estimated<=.5)))
    return pd.DataFrame(rows),pd.DataFrame(traces)


# =========================== 06. Stress Calibration ==========================
def stress_audit(base, stress, alpha=.1):
    """Audit intervals under controlled shifts using original calibration only."""
    records=[]
    for (model,condition,h),g in stress.groupby(['model','condition','horizon']):
        c=base[(base.model==model)&(base.split=='calibration')&(base.horizon==h)].dropna(subset=['target','prediction'])
        if c.empty or set(c.patient_id)&set(g.patient_id):raise ValueError('Invalid stress calibration roles.')
        q=conformal_q(abs(c.target-c.prediction).groupby(c.patient_id).max(),alpha)
        g=g.dropna(subset=['target','prediction']);e=abs(g.target-g.prediction)
        records.append(dict(model=model,condition=condition,horizon=h,patients=g.patient_id.nunique(),mae=e.groupby(g.patient_id).mean().mean(),coverage=(e<=q).groupby(g.patient_id).all().mean(),width=2*q,q=q))
    return pd.DataFrame(records)
