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
from clinical_evaluation import (
    fit_calibration,
    apply_calibration,
    select_threshold,
    records,
)


# =============== 01. Candidate Models and Training Resampling ================


def binary_candidates(seed=42):
    from xgboost import XGBClassifier

    return {
        'prior': DummyClassifier(strategy='prior'),
        'logistic': LogisticRegression(max_iter=1000, C=1.0),
        'logistic_oversampled': LogisticRegression(max_iter=1000, C=1.0),
        'logistic_weighted': LogisticRegression(
            max_iter=1000, C=1.0, class_weight='balanced'
        ),
        'random_forest': RandomForestClassifier(
            n_estimators=80, min_samples_leaf=5, random_state=seed, n_jobs=2
        ),
        'xgboost': XGBClassifier(
            n_estimators=70,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=2,
            eval_metric='logloss',
        ),
    }


def oversample(x, y, seed=42):
    """Optional training-only minority oversampling (never called on holdouts)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    counts = np.bincount(y.astype(int), minlength=2)
    if counts.min() == 0:
        raise ValueError('Both training classes required.')
    idx = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(y == k),
                counts.max(),
                replace=counts[k] < counts.max(),
            )
            for k in [0, 1]
        ]
    )
    rng.shuffle(idx)
    return np.asarray(x)[idx], y[idx]


# =================== 02. Frozen Clinical Risk Experiments ====================


def risk_cohort(frame, condition):
    """Choose the same labelled cohort for all models in each condition."""
    labelled = frame.dropna(subset=["target"])
    if condition == "available":
        return labelled
    if condition == "complete":
        return labelled.loc[labelled[MASKS].all(axis=1)]
    raise ValueError("Unknown binary risk condition.")


def fit_binary_risk(frame, condition, name, estimator, *, seed=42):
    """Fit one candidate, calibrate on Validation, and score the held-out rows."""
    features = FEATURES["tabular"]
    f = risk_cohort(frame, condition)
    tr, va = (f[f.split.eq(role)] for role in ("train", "validation"))
    if min(tr.target.nunique(), va.target.nunique()) < 2:
        raise ValueError("Both classes needed in Train and Validation.")
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), estimator
    )
    if name == "logistic_oversampled":
        x, y = oversample(tr[features], tr.target, seed)
        model.fit(pd.DataFrame(x, columns=features), y.astype(int))
    else:
        model.fit(tr[features], tr.target.astype(int))
    vp = model.predict_proba(va[features])[:, 1]
    calibration = fit_calibration(va.target, vp)
    threshold = select_threshold(va.target, apply_calibration(vp, calibration))
    details = {
        "calibration": calibration,
        "threshold": threshold,
        "validation_ap": float(average_precision_score(va.target, vp)),
        "estimator": estimator.__class__.__name__,
        "parameters": {
            k: v
            for k, v in estimator.get_params().items()
            if v is None
            or isinstance(v, (str, int, bool))
            or (isinstance(v, float) and np.isfinite(v))
        },
    }
    tables = []
    for _, part in f[~f.split.eq("train")].groupby("split"):
        raw = model.predict_proba(part[features])[:, 1]
        tables.append(
            records(
                part,
                name,
                raw,
                apply_calibration(raw, calibration),
                threshold,
                condition=condition,
            )
        )
    return tables, details, model


def fit_continuous_risk(frame, *, seed=42):
    """Fit the distinct continuous-target baselines with their own endpoint."""
    features = FEATURES["tabular"]
    f = frame.dropna(subset=["continuous"])
    tr, va = (f[f.split.eq(role)] for role in ("train", "validation"))
    candidates = {
        "mean": DummyRegressor(),
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "rf_regression": RandomForestRegressor(
            n_estimators=60,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=2,
        ),
    }
    tables, config, scores = [], {}, {}
    for name, estimator in candidates.items():
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), estimator
        )
        model.fit(tr[features], tr.continuous)
        scores[name] = float(
            mean_squared_error(va.continuous, model.predict(va[features]))
        )
        config[f"regression/{name}"] = {
            "estimator": estimator.__class__.__name__,
            "parameters": {
                k: v
                for k, v in estimator.get_params().items()
                if v is None or isinstance(v, (str, int, float, bool))
            },
        }
        for _, part in f[~f.split.eq("train")].groupby("split"):
            raw = model.predict(part[features])
            tables.append(
                records(
                    part,
                    name,
                    raw,
                    raw,
                    np.nan,
                    target_col="continuous",
                    kind="regression",
                    task="synthetic_continuous_response",
                )
            )
    config["regression/selected"] = min(scores, key=scores.get)
    config["regression/validation_mse"] = scores
    return tables, config


def combine_risk_results(available, complete, continuous, *, seed=42):
    """Select on Validation and score the fixed selected model on simulated shift."""
    tables, config = [], {}
    for condition, runs in (("available", available), ("complete", complete)):
        for name, (predictions, details, _) in runs.items():
            tables.extend(predictions)
            config[f"{condition}/{name}"] = details
        selected = max(runs, key=lambda name: runs[name][1]["validation_ap"])
        config[f"{condition}/selected"] = selected
        if condition == "available":
            shifted = simulate_clinical(
                n_groups=140, seed=seed + 19, shift=0.7, prefix="shift"
            )
            shifted["split"] = "test"
            shifted = shifted.dropna(subset=["target"])
            _, details, model = runs[selected]
            raw = model.predict_proba(shifted[FEATURES["tabular"]])[:, 1]
            tables.append(
                records(
                    shifted,
                    selected,
                    raw,
                    apply_calibration(raw, details["calibration"]),
                    details["threshold"],
                    condition=condition,
                    cohort="simulated_shift",
                )
            )
    continuous_tables, continuous_config = continuous
    tables.extend(continuous_tables)
    config.update(continuous_config)
    config["seed"] = seed
    config["validation_reuse"] = (
        "Selection, Platt scaling and threshold use the same validation partition; "
        "test remains held out."
    )
    return pd.concat(tables, ignore_index=True), config


def fit_risk(frame, seed=42):
    """Fit the prespecified classical benchmark using the stage's default suite."""
    candidates = binary_candidates(seed)
    available = {
        name: fit_binary_risk(frame, "available", name, estimator, seed=seed)
        for name, estimator in candidates.items()
    }
    complete = {
        "logistic": fit_binary_risk(
            frame,
            "complete",
            "logistic",
            LogisticRegression(max_iter=1000, C=1.0),
            seed=seed,
        )
    }
    return combine_risk_results(
        available,
        complete,
        fit_continuous_risk(frame, seed=seed),
        seed=seed,
    )
