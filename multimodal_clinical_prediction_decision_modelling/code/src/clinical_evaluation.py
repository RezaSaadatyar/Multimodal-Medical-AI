# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Outcome-specific prediction records, calibration and clinical metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    balanced_accuracy_score,
)

EPS = 1e-6
PRED_KEYS = [
    'source',
    'release',
    'task',
    'cohort',
    'condition',
    'model',
    'split',
    'record_id',
]


# ================ 01. Probability and Validation Calibration =================


def probability(p):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilities must be finite in [0,1].')
    return p


def fit_calibration(y, p):
    """Platt scaling of log odds; validation data only by caller contract."""
    p = probability(p)
    y = np.asarray(y)
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) < 2:
        raise ValueError('Calibration needs both observed classes.')
    model = LogisticRegression(C=1.0, max_iter=500).fit(
        logit(np.clip(p, EPS, 1 - EPS))[:, None], y
    )
    return [float(model.intercept_[0]), float(model.coef_[0, 0])]


def apply_calibration(p, config):
    return expit(
        config[0] + config[1] * logit(np.clip(probability(p), EPS, 1 - EPS))
    )


def select_threshold(y, p):
    if len(np.unique(y)) < 2:
        raise ValueError(
            'Threshold selection requires both validation classes.'
        )
    grid = np.linspace(0.05, 0.95, 19)
    scores = [balanced_accuracy_score(y, p >= t) for t in grid]
    return float(grid[np.argmax(scores)])


# ======================= 02. Outcome-specific Metrics ========================


def binary_metrics(y, p, threshold=0.5):
    y = np.asarray(y, dtype=float)
    p = probability(p)
    if len(y) != len(p) or not np.isin(y, [0.0, 1.0]).all():
        raise ValueError('Only aligned observed binary labels are scoreable.')
    if not len(y):
        raise ValueError('No observed labels.')
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else np.nan
    recall, specificity = div(tp, tp + fn), div(tn, tn + fp)
    both = len(np.unique(y)) == 2
    return dict(
        n=len(y),
        positives=int(y.sum()),
        prevalence=float(y.mean()),
        auroc=roc_auc_score(y, p) if both else np.nan,
        average_precision=average_precision_score(y, p) if both else np.nan,
        precision=div(tp, tp + fp),
        recall=recall,
        specificity=specificity,
        f1=div(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=(recall + specificity) / 2,
        brier=brier_score_loss(y, p),
        log_loss=log_loss(y, p, labels=[0, 1]),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        threshold=float(threshold),
    )


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if (
        y.shape != p.shape
        or not np.isfinite(y).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError('Invalid aligned regression values.')
    return dict(
        n=len(y),
        mae=mean_absolute_error(y, p),
        rmse=mean_squared_error(y, p) ** 0.5,
        r2=r2_score(y, p) if len(y) > 1 and np.ptp(y) > 0 else np.nan,
    )


# ======================= 03. Keyed Prediction Contract =======================


def records(
    frame,
    model,
    raw,
    calibrated,
    threshold,
    *,
    condition='available',
    cohort='internal',
    target_col='target',
    kind='binary',
    task=None,
):
    out = frame[
        ['record_id', 'patient_id', 'site', 'source', 'release', 'split']
    ].copy()
    out['task'] = task if task is not None else frame.task.to_numpy()
    out['cohort'], out['condition'], out['model'] = cohort, condition, model
    out['kind'], out['target'] = kind, frame[target_col].to_numpy()
    out['raw'], out['prediction'], out['threshold'] = (
        raw,
        calibrated,
        threshold,
    )
    return out.reset_index(drop=True)


def validate_predictions(table):
    required = set(
        PRED_KEYS
        + [
            'patient_id',
            'site',
            'kind',
            'target',
            'prediction',
            'raw',
            'threshold',
        ]
    )
    identity = PRED_KEYS + ['patient_id', 'site', 'kind']
    if (
        not required.issubset(table.columns)
        or table[identity].isna().any().any()
    ):
        raise ValueError('Missing prediction contract fields.')
    if table.duplicated(PRED_KEYS).any():
        raise ValueError('Duplicate prediction keys.')
    if (
        table.groupby(['source', 'release', 'task', 'cohort', 'patient_id'])
        .split.nunique()
        .max()
        > 1
    ):
        raise ValueError('Patient split mismatch in prediction records.')
    if not table.kind.isin(['binary', 'regression']).all():
        raise ValueError('Unsupported outcome kind.')
    for _, f in table.groupby(
        ['source', 'release', 'task', 'cohort', 'record_id']
    ):
        if any(
            f[c].nunique(dropna=False) > 1
            for c in ['patient_id', 'target', 'kind', 'site', 'split']
        ):
            raise ValueError(
                'Record identity, target or split differs across models.'
            )
    for _, f in table.groupby(
        ['source', 'release', 'task', 'cohort', 'condition', 'model', 'split']
    ):
        if f.kind.iloc[0] == 'binary':
            probability(f.prediction)
            probability(f.raw)
            if (
                not f.target.dropna().isin([0, 1]).all()
                or not f.threshold.between(0, 1).all()
                or f.threshold.nunique() != 1
            ):
                raise ValueError('Invalid target or threshold.')


def summarise(table):
    validate_predictions(table)
    rows = []
    keys = [
        'source',
        'release',
        'task',
        'cohort',
        'condition',
        'model',
        'split',
        'kind',
    ]
    for name, f in table.groupby(keys, sort=True):
        f = f.dropna(subset=['target'])
        if f.empty:
            continue
        d = (
            binary_metrics(f.target, f.prediction, f.threshold.iloc[0])
            if name[-1] == 'binary'
            else regression_metrics(f.target, f.prediction)
        )
        rows.append(
            dict(zip(keys, name)) | d | {'patients': f.patient_id.nunique()}
        )
    return pd.DataFrame(rows)


# ================= 04. Reliability and Clustered Uncertainty =================


def calibration_bins(y, p, bins=10):
    p = probability(p)
    y = np.asarray(y, float)
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        m = bucket == i
        if m.any():
            rows.append(
                {
                    'bin': i,
                    'n': int(m.sum()),
                    'mean_probability': float(p[m].mean()),
                    'event_rate': float(y[m].mean()),
                }
            )
    return pd.DataFrame(rows)


def grouped_bootstrap_brier(frame, draws=250, seed=42):
    """Conditional-on-fitted-model patient cluster bootstrap."""
    f = frame.dropna(subset=['target'])
    rng = np.random.default_rng(seed)
    groups = (
        f.assign(error=(f.prediction - f.target) ** 2)
        .groupby('patient_id')
        .error.agg(['sum', 'count'])
    )
    if len(groups) < 2:
        return (np.nan, np.nan)
    a = groups.to_numpy()
    idx = rng.integers(0, len(a), (draws, len(a)))
    samples = a[idx].sum(axis=1)
    return tuple(np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]))


def paired_brier_difference(a, b, draws=250, seed=42):
    """Require identical records and outcomes before paired uncertainty."""
    if set(a.record_id) != set(b.record_id):
        raise ValueError('Unmatched evaluation records.')
    context = [
        'source',
        'release',
        'task',
        'cohort',
        'condition',
        'split',
        'site',
        'kind',
    ]
    if any((key in a) != (key in b) for key in context):
        raise ValueError('Pairing provenance fields differ between models.')
    keys = [
        'record_id',
        'patient_id',
        'target',
        *[key for key in context if key in a],
    ]
    f = a.merge(b, on=keys, validate='one_to_one', suffixes=('_a', '_b'))
    if len(f) != len(a) or len(f) != len(b):
        raise ValueError('Pairing/target mismatch across evaluation contexts.')
    f = f.dropna(subset=['target'])
    f['difference'] = (f.prediction_a - f.target) ** 2 - (
        f.prediction_b - f.target
    ) ** 2
    g = f.groupby('patient_id').difference.agg(['sum', 'count']).to_numpy()
    if len(g) < 2:
        return float(f.difference.mean()), np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(g), (draws, len(g)))
    s = g[idx].sum(1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
    return float(f.difference.mean()), float(lo), float(hi)


# ================== 05. Research Utility and Selective Risk ==================


def decision_curve(y, p, thresholds=None):
    """Research net benefit; no claim about a clinical treatment policy."""
    y = np.asarray(y)
    p = probability(p)
    thresholds = (
        np.linspace(0.05, 0.8, 16) if thresholds is None else thresholds
    )
    rows = []
    for t in thresholds:
        if not 0 < t < 1:
            raise ValueError('Threshold must be strictly inside (0,1).')
        pred = p >= t
        odds = t / (1 - t)
        rows.append(
            dict(
                threshold=t,
                model=(
                    (pred & (y == 1)).sum() - odds * (pred & (y == 0)).sum()
                )
                / len(y),
                all=y.mean() - (1 - y.mean()) * odds,
                none=0.0,
            )
        )
    return pd.DataFrame(rows)


def risk_coverage(y, p):
    y = np.asarray(y)
    p = probability(p)
    confidence = np.abs(p - 0.5) * 2
    rows = []
    for t in np.linspace(0, 0.9, 10):
        m = confidence >= t
        rows.append(
            dict(
                confidence=t,
                coverage=m.mean(),
                n=int(m.sum()),
                error=np.mean((p[m] >= 0.5) != y[m]) if m.any() else np.nan,
            )
        )
    return pd.DataFrame(rows)
