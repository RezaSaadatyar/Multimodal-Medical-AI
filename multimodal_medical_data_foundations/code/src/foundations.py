# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Numerical reference calculations for independent teaching examples."""
from __future__ import annotations

import numpy as np
from scipy import stats


# =========================== 01. Central Gradient ============================
def central_gradient(function, x, step=1e-5):
    """Central differences of a scalar function at a real vector x."""
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Expected a finite vector and positive step.")
    gradient = np.empty_like(x)
    for i in range(len(x)):
        delta = np.zeros_like(x)
        delta[i] = step
        gradient[i] = (function(x + delta) - function(x - delta)) / (2 * step)
    return gradient


# =========================== 02. Bayes Probability ===========================
def bayes_probability(prior, sensitivity, false_positive_rate):
    """P(D|positive) for a hypothetical binary measurement."""
    values = np.array([prior, sensitivity, false_positive_rate], dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1].")
    positive = prior * sensitivity + (1 - prior) * false_positive_rate
    if positive == 0:
        raise ValueError("Conditioning event has zero probability.")
    return prior * sensitivity / positive


# ============================ 03. Mean Inference =============================
def mean_inference(values, *, seed=42, draws=2000):
    """Independent observations only: t interval, bootstrap and one-sample test."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or draws < 100:
        raise ValueError(
            "Need finite independent observations and >=100 draws."
        )
    mean = x.mean()
    sd = x.std(ddof=1)
    half = stats.t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x))
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(draws, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=len(x),
        mean=mean,
        sd=sd,
        t_low=mean - half,
        t_high=mean + half,
        bootstrap_low=lo,
        bootstrap_high=hi,
        p_two_sided=stats.ttest_1samp(x, 0).pvalue if sd else np.nan,
        cohens_d=mean / sd if sd else np.nan,
    )
