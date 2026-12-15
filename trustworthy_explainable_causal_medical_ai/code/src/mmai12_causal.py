# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Known-effect structural simulation and cross-fitted causal estimators."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold


# =========================== 01. Structural cohort ===========================
def structural_cohort(n=1600, seed=61, scenario="identified"):
    """Each row is an independent fictional unit; A is a synthetic exposure."""
    if scenario not in {"identified", "hidden", "weak_overlap"}:
        raise ValueError("Unknown simulation scenario")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    u = rng.normal(size=n)
    hidden = float(scenario == "hidden")
    scale = 3.5 if scenario == "weak_overlap" else 1.
    p = expit(scale*(.2 + x[:, 0]-.7*x[:, 1]+hidden*u))
    a = rng.binomial(1, p)
    tau = 1.+.5*x[:, 2]
    y0 = 2*x[:, 0]+x[:, 1]-.4*x[:, 2]+hidden*u+rng.normal(size=n)
    y = y0+a*tau
    return x, a, y, tau, p


# =============================== 02. Crossfit ================================
def crossfit(x, a, y, seed=62, folds=5, clip=.03):
    """Nuisance fits exclude each evaluated row; return per-unit pseudo-outcomes."""
    x = np.asarray(x, dtype=float)
    a = np.asarray(a)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or a.shape != (len(x),) or y.shape != a.shape:
        raise ValueError("Expected aligned covariates, exposure and outcome")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected finite observations and binary exposure")
    if not 0 < clip < .5 or not 2 <= folds <= len(a):
        raise ValueError("Invalid clipping or number of folds")
    raw, m0, m1 = (np.empty(len(a)) for _ in range(3))
    for fit, held in KFold(folds, shuffle=True, random_state=seed).split(x):
        if len(np.unique(a[fit])) != 2:
            raise ValueError("Both exposure arms required")
        raw[held] = LogisticRegression(max_iter=500).fit(
            x[fit], a[fit]).predict_proba(x[held])[:, 1]
        for arm, destination in [(0, m0), (1, m1)]:
            idx = fit[a[fit] == arm]
            destination[held] = LinearRegression().fit(x[idx], y[idx]).predict(x[held])
    e = np.clip(raw, clip, 1-clip)
    ipw = a*y/e-(1-a)*y/(1-e)
    g = m1-m0
    dr = g + a*(y-m1)/e-(1-a)*(y-m0)/(1-e)
    w = a/e+(1-a)/(1-e)
    return pd.DataFrame(dict(propensity=raw, clipped=e, g=g, ipw=ipw, dr=dr, weight=w))


# ================================ 03. Balance ================================
def balance(x, a, weights):
    """Standardised mean differences; denominator uses unweighted pooled SD."""
    a = np.asarray(a)
    if len(np.unique(a)) != 2:
        raise ValueError("Both exposure arms required")
    s = np.sqrt((x[a==1].var(axis=0, ddof=1)+x[a==0].var(axis=0, ddof=1))/2)
    diff = (np.average(x[a==1], weights=weights[a==1], axis=0) -
            np.average(x[a==0], weights=weights[a==0], axis=0))
    return np.divide(diff, s, out=np.full_like(diff, np.nan), where=s > 0)


# ============================== 04. Effective n ==============================
def effective_n(weights):
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not weights.sum():
        raise ValueError("Invalid weights")
    return float(weights.sum()**2/(weights@weights))


# ============================ 05. Effect summary =============================
def effect_summary(a, y, tau, nuisance):
    """Normal intervals for cross-fitted pseudo-outcome averages, exploratory."""
    estimates = {"naive": float(y[a==1].mean()-y[a==0].mean()),
                 "g_computation": nuisance.g.mean(),
                 "ipw": nuisance.ipw.mean(), "aipw": nuisance.dr.mean()}
    rows = []
    for name, effect in estimates.items():
        low = high = np.nan
        if name == "aipw":
            se = nuisance.dr.std(ddof=1)/np.sqrt(len(y))
            low, high = effect-1.96*se, effect+1.96*se
        rows.append(dict(method=name, estimate=effect, truth=float(tau.mean()),
                         error=effect-tau.mean(), low=low, high=high))
    return pd.DataFrame(rows)


# ========================== 06. Cate meta learners ===========================
def cate_meta_learners(x, a, y, x_test, seed=63):
    """T-learner and doubly robust learner; held-out CATE evaluation."""
    t_models = [RandomForestRegressor(n_estimators=60, min_samples_leaf=20,
                                      random_state=seed+arm).fit(x[a==arm], y[a==arm])
                for arm in (0, 1)]
    t = t_models[1].predict(x_test)-t_models[0].predict(x_test)
    pseudo = crossfit(x, a, y, seed=seed).dr
    dr = RandomForestRegressor(n_estimators=60, min_samples_leaf=30,
                               random_state=seed).fit(x, pseudo).predict(x_test)
    return t, dr

