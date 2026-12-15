# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic data, independent split, metric and output contracts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, log_loss, roc_auc_score,
                             precision_recall_fscore_support)

SCHEMA_VERSION = "mmai12.synthetic.v1"
ROLES = ("train", "validation", "calibration", "test")


# ========================= 01. Make prediction data ==========================
def make_prediction_data(n=1200, repeats=1, seed=12, shift=False):
    """Fictional groups with repeated rows, two feature blocks and a shortcut.

    X columns: two signal features, two record features, shortcut, noise.
    Shift reverses the shortcut mechanism; the target mechanism stays fixed.
    No physical measurements or patient records are represented.
    """
    if n < 8 or repeats < 1:
        raise ValueError("Need at least eight independent groups")
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 4))
    group = rng.integers(0, 2, n)
    risk = expit(-1.5 + base @ np.array([1.3, -.9, .7, -.5]) + .35 * group)
    target = rng.binomial(1, risk)
    shortcut = (1 - target if shift else target) + rng.normal(0, .6, n)
    x = np.column_stack([base, shortcut, rng.normal(size=n)])
    ids = np.repeat(np.arange(n), repeats)
    observed = np.repeat(x, repeats, axis=0)
    if repeats > 1:
        observed[:, :4] += rng.normal(0, .12, (len(ids), 4))
    return observed.astype(np.float32), np.repeat(target, repeats), ids, np.repeat(group, repeats)


# ============================= 02. Split groups ==============================
def split_groups(groups, seed=17):
    """Return row masks with independent groups in four disjoint roles."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or pd.isna(groups).any():
        raise ValueError("Expected a one-dimensional vector of known group IDs")
    unique = np.unique(groups)
    if len(unique) < 8:
        raise ValueError("Too few independent units")
    rng = np.random.default_rng(seed)
    unique = rng.permutation(unique)
    pieces = np.split(unique, [int(.55*len(unique)), int(.70*len(unique)),
                               int(.85*len(unique))])
    masks = {r: np.isin(groups, p) for r, p in zip(ROLES, pieces)}
    if any(not m.any() for m in masks.values()):
        raise ValueError("Empty split")
    if not np.all(sum(m.astype(int) for m in masks.values()) == 1):
        raise ValueError("Invalid split")
    return masks


# ============================ 03. Validate binary ============================
def validate_binary(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Expected aligned non-empty vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Invalid labels or probabilities")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probability outside [0,1]")
    return y, p


# ============================ 04. Binary metrics =============================
def binary_metrics(y, p, threshold=.5):
    """Explicit class ordering; undefined class-dependent scores remain NaN."""
    y, p = validate_binary(y, p)
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    pred = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0)
    out = {"n": len(y), "positives": int(y.sum()),
           "auroc": roc_auc_score(y, p) if both else np.nan,
           "average_precision": average_precision_score(y, p) if both else np.nan,
           "balanced_accuracy": balanced_accuracy_score(y, pred) if both else np.nan,
           "brier": brier_score_loss(y, p),
           "nll": log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1])}
    for k in (0, 1):
        out[f"precision_{k}"] = precision[k] if (pred == k).any() else np.nan
        out[f"recall_{k}"] = recall[k] if support[k] else np.nan
        out[f"f1_{k}"] = f1[k] if support[k] or (pred == k).any() else np.nan
        out[f"support_{k}"] = int(support[k])
        out[f"predicted_{k}"] = int((pred == k).sum())
    return out


# ====================== 05. Group bootstrap difference =======================
def group_bootstrap_difference(y, p, q, groups, draws=500, seed=5):
    """Paired difference of group-average Brier losses, p minus q."""
    y, p = validate_binary(y, p)
    _, q = validate_binary(y, q)
    if np.shape(groups) != y.shape or pd.isna(groups).any() or draws < 2:
        raise ValueError("Expected aligned, known group IDs and at least two draws")
    errors = pd.DataFrame({"g": groups, "d": (y-p)**2-(y-q)**2})
    d = errors.groupby("g")["d"].mean().to_numpy()
    if len(d) < 2:
        return dict(effect=float(d.mean()), low=np.nan, high=np.nan, groups=len(d))
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (draws, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(effect=float(d.mean()), low=float(lo), high=float(hi), groups=len(d))


# ============================== 06. Save table ===============================
def save_table(table, output_dir, name):
    path = Path(output_dir) / name
    if Path(name).name != name or not name[:2].isdigit():
        raise ValueError("Expected a flat stage-prefixed name")
    tmp = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(table).to_csv(tmp, index=False)
    tmp.replace(path)
    return path


# ============================== 07. Save config ==============================
def save_config(output_dir, stage, family, revision, settings):
    path = Path(output_dir) / f"{stage:02d}_config.json"
    record = dict(schema=SCHEMA_VERSION, stage=stage, family=family,
                  source="procedural synthetic", code_revision=revision,
                  settings=settings)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return path


# ============================= 08. Save metrics ==============================
def save_metrics(rows, output_dir, stage):
    """Long-form metrics; missing values remain missing, never zero-filled."""
    table = pd.DataFrame(rows, columns=["condition", "metric", "value", "n"])
    if (table["n"] < 0).any() or table[["condition", "metric"]].duplicated().any():
        raise ValueError("Invalid metric keys or denominators")
    return save_table(table, output_dir, f"{stage:02d}_metrics.csv")


# ============================== 09. Metric rows ==============================
def metric_rows(condition, values, n):
    """Use class-specific denominators where applicable."""
    rows = []
    for key, value in values.items():
        if key in {"n", "positives"} or key.startswith("predicted_"):
            continue
        denominator = n
        if key.startswith("precision_"):
            denominator = values["predicted_"+key[-1]]
        elif key.startswith("recall_"):
            denominator = values["support_"+key[-1]]
        elif key.startswith("f1_"):
            denominator = values["support_"+key[-1]]+values["predicted_"+key[-1]]
        rows.append((condition, key, value, denominator))
    return rows


# ====================== 10. Bounded group-mean interval ======================
def bounded_group_mean_interval(values, groups, *, confidence=.95):
    """Pointwise Hoeffding interval for independent group means in [0, 1]."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    if values.ndim != 1 or values.shape != groups.shape or pd.isna(groups).any():
        raise ValueError("Expected aligned values and known one-dimensional group IDs")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Expected finite scores in [0, 1]")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be in (0, 1)")
    if not len(values):
        return dict(estimate=np.nan, low=np.nan, high=np.nan, groups=0)

    group_scores = pd.DataFrame({"group": groups, "score": values})
    means = group_scores.groupby("group")["score"].mean()
    n_groups = len(means)
    estimate = float(means.mean())
    half_width = np.sqrt(np.log(2 / (1 - confidence)) / (2 * n_groups))
    return dict(estimate=estimate, low=max(0., estimate - half_width),
                high=min(1., estimate + half_width), groups=n_groups)
