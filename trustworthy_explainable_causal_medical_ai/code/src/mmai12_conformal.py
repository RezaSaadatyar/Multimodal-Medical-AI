# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Finite-sample split conformal sets and intervals for independent units."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


# ========================== 01. Conformal quantile ===========================
def conformal_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Need finite calibration scores")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    k = math.ceil((len(scores)+1)*(1-alpha))
    return float(np.sort(scores)[k-1]) if k <= len(scores) else np.inf


# ============================= 02. Class scores ==============================
def class_scores(p, method="lac", lam=.05, k_reg=1):
    """Deterministic conservative APS/RAPS scores including candidate mass."""
    p = _validate_probabilities(p)
    if method == "lac":
        return 1 - p
    if method not in {"aps", "raps"}:
        raise ValueError("Unsupported score")
    if method == "raps" and (
        not np.isfinite(lam) or lam < 0
        or not isinstance(k_reg, (int, np.integer)) or k_reg < 0
    ):
        raise ValueError("RAPS requires a finite penalty and non-negative integer rank")
    order = np.argsort(-p, axis=1, kind="stable")
    ordered = np.take_along_axis(p, order, axis=1)
    ranked = np.cumsum(ordered, axis=1)
    if method == "raps":
        ranked += lam * np.maximum(0, np.arange(1, p.shape[1] + 1) - k_reg)
    out = np.empty_like(ranked)
    np.put_along_axis(out, order, ranked, axis=1)
    return out


def _validate_probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all() or (
        (p < 0) | (p > 1)).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Invalid probability matrix")
    return p


# ============================== 03. Class sets ===============================
def class_sets(cal_p, cal_y, test_p, alpha=.1, method="lac", lam=.05, k_reg=1):
    score = class_scores(cal_p, method, lam, k_reg)
    y = _validate_class_labels(cal_y, score.shape)
    q = conformal_quantile(score[np.arange(len(y)), y], alpha)
    test = class_scores(test_p, method, lam, k_reg)
    if test.shape[1] != score.shape[1]:
        raise ValueError("Class schema mismatch")
    return test <= q, q


def _validate_class_labels(y, shape):
    y = np.asarray(y)
    if y.shape != (shape[0],) or not len(y) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Expected aligned, non-empty integer class labels")
    if (y < 0).any() or (y >= shape[1]).any():
        raise ValueError("Invalid class index")
    return y


# ============================ 04. Interval scores ============================
def interval_scores(y, lower, upper):
    y, lower, upper = map(lambda x: np.asarray(x, dtype=float), (y, lower, upper))
    if y.shape != lower.shape or y.shape != upper.shape or not (
        np.isfinite(y).all() and np.isfinite(lower).all() and np.isfinite(upper).all()
    ) or (lower > upper).any():
        raise ValueError("Invalid quantile bounds or alignment")
    return np.maximum(lower-y, y-upper)


# ============================= 05. Wilson bounds =============================
def wilson_bounds(covered, confidence=.95):
    """Binomial Wilson interval for independent Bernoulli coverage indicators."""
    a = np.asarray(covered)
    if a.ndim != 1 or not len(a) or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected non-empty binary coverage indicators")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be in (0,1)")
    z = norm.ppf((1+confidence)/2)
    n = len(a)
    p = a.mean()
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0., center-radius), min(1., center+radius)


# ============================== 06. Set metrics ==============================
def set_metrics(y, sets):
    sets = np.asarray(sets)
    if sets.ndim != 2 or sets.shape[1] < 2 or not np.isin(sets, [0, 1]).all():
        raise ValueError("Expected a binary membership matrix")
    y = _validate_class_labels(y, sets.shape)
    sets = sets.astype(bool, copy=False)
    size = sets.sum(axis=1)
    covered = sets[np.arange(len(y)), y]
    lo, hi = wilson_bounds(covered)
    return dict(coverage=float(covered.mean()), coverage_low=float(lo),
                coverage_high=float(hi), mean_size=float(size.mean()),
                empty_rate=float((size == 0).mean()), full_rate=float(
                    (size == sets.shape[1]).mean()))


# ============================= 07. Risk coverage =============================
def risk_coverage(y, p, thresholds):
    """Fixed candidate thresholds; retain NaN when no predictions accepted."""
    p = _validate_probabilities(p)
    y = _validate_class_labels(y, p.shape)
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.ndim != 1 or not np.isfinite(thresholds).all() or (
        (thresholds < 0) | (thresholds > 1)
    ).any():
        raise ValueError("Expected a vector of finite thresholds in [0,1]")
    confidence = p.max(axis=1)
    errors = p.argmax(axis=1) != y
    rows = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        rows.append((threshold, accepted.mean(),
                     errors[accepted].mean() if accepted.any() else np.nan,
                     int(accepted.sum())))
    return pd.DataFrame(rows, columns=["threshold", "coverage", "risk", "accepted"])

