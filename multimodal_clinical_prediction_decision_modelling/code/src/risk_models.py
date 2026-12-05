# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Classical risk models fitted on the permitted training partition."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, mean_squared_error
from clinical_tasks import FEATURES, MASKS, simulate_clinical
from clinical_evaluation import fit_calibration, apply_calibration, select_threshold, records


# =============== 01. Candidate Models and Training Resampling ================

def binary_candidates(seed=42):
    from xgboost import XGBClassifier
    return {
        'prior': DummyClassifier(strategy='prior'),
        'logistic': LogisticRegression(max_iter=1000, C=1.),
        'logistic_oversampled': LogisticRegression(max_iter=1000, C=1.),
        'logistic_weighted': LogisticRegression(max_iter=1000, C=1., class_weight='balanced'),
        'random_forest': RandomForestClassifier(n_estimators=80,min_samples_leaf=5,random_state=seed,n_jobs=2),
        'xgboost': XGBClassifier(n_estimators=70,max_depth=3,learning_rate=.08,subsample=.9,
                                 colsample_bytree=.9,random_state=seed,n_jobs=2,eval_metric='logloss')}


def oversample(x,y,seed=42):
    """Optional training-only minority oversampling (never called on holdouts)."""
    y=np.asarray(y);rng=np.random.default_rng(seed)
    counts=np.bincount(y.astype(int),minlength=2)
    if counts.min()==0: raise ValueError('Both training classes required.')
    idx=np.concatenate([rng.choice(np.flatnonzero(y==k),counts.max(),replace=counts[k]<counts.max()) for k in [0,1]])
    rng.shuffle(idx)
    return np.asarray(x)[idx],y[idx]


# =================== 02. Frozen Clinical Risk Experiments ====================

def fit_risk(frame, seed=42):
    """Prespecified candidate comparison; validation reused for calibration.

    All models score identical held-out encounters in each condition. The
    external-like branch is an independent synthetic covariate shift only.
    """
    tables=[];configs={}; fitted={}
    features=FEATURES['tabular']
    external=simulate_clinical(n_groups=140,seed=seed+19,shift=.7,prefix='shift')
    external['split']='test'
    for condition, f in [('available',frame),('complete',frame.loc[frame[MASKS].all(axis=1)])]:
        f=f.dropna(subset=['target']);tr=f[f.split=='train'];va=f[f.split=='validation']
        if min(tr.target.nunique(),va.target.nunique())<2: raise ValueError('Both classes needed in train and validation.')
        candidates=binary_candidates(seed) if condition=='available' else {'logistic':binary_candidates(seed)['logistic']}
        scores={}
        for name, estimator in candidates.items():
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),estimator)
            if name=='logistic_oversampled':
                xx,yy=oversample(tr[features],tr.target,seed)
                model.fit(pd.DataFrame(xx,columns=features),yy.astype(int))
            else:
                model.fit(tr[features],tr.target.astype(int))
            vp=model.predict_proba(va[features])[:,1]
            cal=fit_calibration(va.target,vp); threshold=select_threshold(va.target,apply_calibration(vp,cal))
            scores[name]=float(average_precision_score(va.target,vp))
            configs[f'{condition}/{name}']={'calibration':cal,'threshold':threshold,'validation_ap':scores[name],
                                         'estimator':estimator.__class__.__name__,
                                         'parameters':{k:v for k,v in estimator.get_params().items() if v is None or isinstance(v,(str,int,bool)) or (isinstance(v,float) and np.isfinite(v))}}
            fitted[(condition,name)]=model
            for _,part in f[f.split!='train'].groupby('split'):
                raw=model.predict_proba(part[features])[:,1]
                tables.append(records(part,name,raw,apply_calibration(raw,cal),threshold,condition=condition))
        selected=max(scores,key=scores.get);configs[f'{condition}/selected']=selected
        if condition=='available':
            ext=external.dropna(subset=['target']);model=fitted[(condition,selected)]
            raw=model.predict_proba(ext[features])[:,1];cfg=configs[f'{condition}/{selected}']
            tables.append(records(ext,selected,raw,apply_calibration(raw,cfg['calibration']),cfg['threshold'],condition=condition,cohort='simulated_shift'))
    # A distinct continuous target, not a binary-risk performance metric.
    f=frame.dropna(subset=['continuous']);tr=f[f.split=='train'];va=f[f.split=='validation']
    scores={}
    for name,est in {'mean':DummyRegressor(),'linear':LinearRegression(),'ridge':Ridge(alpha=1.),'rf_regression':RandomForestRegressor(n_estimators=60,min_samples_leaf=5,random_state=seed,n_jobs=2)}.items():
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est).fit(tr[features],tr.continuous)
        scores[name]=float(mean_squared_error(va.continuous,model.predict(va[features])))
        configs[f'regression/{name}']={'estimator':est.__class__.__name__,
            'parameters':{k:v for k,v in est.get_params().items() if v is None or isinstance(v,(str,int,float,bool))}}
        for _,part in f[f.split!='train'].groupby('split'):
            raw=model.predict(part[features]);tables.append(records(part,name,raw,raw,np.nan,target_col='continuous',kind='regression',task='synthetic_continuous_response'))
    configs['regression/selected']=min(scores,key=scores.get);configs['regression/validation_mse']=scores
    configs['seed']=seed;configs['validation_reuse']='Selection, Platt scaling and threshold use the same validation partition; test remains held out.'
    return pd.concat(tables,ignore_index=True),configs
