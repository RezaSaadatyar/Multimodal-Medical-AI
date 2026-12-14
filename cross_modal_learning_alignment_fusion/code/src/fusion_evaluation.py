# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Training, calibration and paired model comparisons on common sample keys."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

from fusion_models import FusionModel, model_eligible
from graph_kernel_fusion import GraphFusion, fit_mkl, mkl_logits
from missing_modality import modality_dropout
from paired_data import KEY, different_group_permutation, fit_scalers


# =========================== 01. Fit and Calibrate ===========================
def tensors(x, y, mask):
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(mask, dtype=torch.bool),
    )


def make_model(kind, dx, dy):
    return (
        GraphFusion(dx, dy, kind)
        if kind in ('gcn', 'gat')
        else FusionModel(dx, dy, kind)
    )


def fit_model(
    kind, x, y, target, mask, train, val, seed=42, epochs=20, dropout=0.0
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(kind, x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    tr = np.flatnonzero(train & model_eligible(kind, mask))
    va = np.flatnonzero(val & model_eligible(kind, mask))
    if not len(tr) or not len(va):
        raise ValueError('No eligible train/validation inputs.')
    best = None
    history = []
    for epoch in range(epochs):
        model.train()
        for ix in np.array_split(
            rng.permutation(tr), max(1, int(np.ceil(len(tr) / 64)))
        ):
            m = (
                modality_dropout(mask[ix], dropout, rng)
                if kind == 'adaptive'
                else mask[ix]
            )
            a, b, c = tensors(x[ix], y[ix], m)
            logits = model(a, b, c)
            loss = F.binary_cross_entropy_with_logits(
                logits, torch.tensor(target[ix], dtype=torch.float32)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(
                F.binary_cross_entropy_with_logits(
                    model(*tensors(x[va], y[va], mask[va])),
                    torch.tensor(target[va], dtype=torch.float32),
                )
            )
        history.append(loss)
        if best is None or loss < best[0]:
            best = (loss, copy.deepcopy(model.state_dict()), epoch + 1)
    model.load_state_dict(best[1])
    model.eval()
    return model, {'selected_epoch': best[2], 'validation_bce': history}


def infer_logits(model, x, y, mask):
    with torch.no_grad():
        return model(*tensors(x, y, mask)).numpy()


def calibration(scores, target):
    if len(np.unique(target)) < 2:
        raise ValueError(
            'Calibration validation partition requires both classes.'
        )
    estimator = LogisticRegression(C=1.0).fit(
        np.asarray(scores).reshape(-1, 1), target
    )
    return [float(estimator.coef_[0, 0]), float(estimator.intercept_[0])]


def calibrated(scores, params):
    return expit(params[0] * scores + params[1])


def scale_arrays(frame, x, y):
    sx, sy = fit_scalers(frame, x, y)
    return (
        sx.transform(x).astype('float32'),
        sy.transform(y).astype('float32'),
        {
            'x_mean': sx.mean_.tolist(),
            'x_scale': sx.scale_.tolist(),
            'y_mean': sy.mean_.tolist(),
            'y_scale': sy.scale_.tolist(),
        },
    )


def apply_scale(x, y, config):
    return (
        (x - np.array(config['x_mean'])) / np.array(config['x_scale'])
    ).astype('float32'), (
        (y - np.array(config['y_mean'])) / np.array(config['y_scale'])
    ).astype(
        'float32'
    )


def prepare_fusion_fit(frame, x, y, *, seed=42, epochs=20, adaptive=False):
    """Return common Train/Validation arrays and the stage's fitted contract."""
    x, y, scaler = scale_arrays(frame, x, y)
    target = frame.target.to_numpy(int)
    mask = frame[["x_present", "y_present"]].to_numpy(bool)
    eligible = mask.any(1) if adaptive else mask.all(1)
    train = frame.split.eq("train").to_numpy() & eligible
    val = frame.split.eq("validation").to_numpy() & eligible
    config = {
        "scaler": scaler,
        "seed": seed,
        "epochs": epochs,
        "fit_partition": "train",
        "selection_partition": "validation",
        "calibration_partition": "validation",
        "task_id": frame.task_id.iloc[0],
        "source_namespace": frame.source_namespace.iloc[0],
        "release": str(frame.release.iloc[0]),
        "feature_dimensions": [x.shape[1], y.shape[1]],
        "models": {},
        "train_pair_ids": frame.pair_id[train].tolist(),
        "validation_pair_ids": frame.pair_id[val].tolist(),
    }
    return (x, y, target, mask, train, val), config


def fit_fusion_candidate(kind, inputs, *, seed=42, epochs=20, dropout=0.0):
    """Fit one prespecified model, with validation calibration where applicable."""
    x, y, target, mask, train, val = inputs
    if kind == "prior":
        return float(target[train].mean()), {}
    if kind == "mkl":
        fitted = fit_mkl(x, y, target, train, val)
        score = mkl_logits(fitted, x[val], y[val])
        details = {
            "weights": fitted["weights"].tolist(),
            "min_eigenvalues": fitted["min_eigenvalues"],
            "validation_candidates": fitted["validation_candidates"],
        }
    else:
        fitted, details = fit_model(
            kind,
            x,
            y,
            target,
            mask,
            train,
            val,
            seed=seed,
            epochs=epochs,
            dropout=dropout,
        )
        score = infer_logits(fitted, x[val], y[val], mask[val])
    details["calibration"] = calibration(score, target[val])
    return fitted, details


def select_late_weight(inputs, x_model, y_model, x_calibration, y_calibration):
    """Select one fixed probability-mixture weight on Validation."""
    x, y, target, mask, _, val = inputs
    px = calibrated(
        infer_logits(x_model, x[val], y[val], mask[val]), x_calibration
    )
    py = calibrated(
        infer_logits(y_model, x[val], y[val], mask[val]), y_calibration
    )
    weight = min(
        np.linspace(0, 1, 11),
        key=lambda w: log_loss(
            target[val], w * px + (1 - w) * py, labels=[0, 1]
        ),
    )
    return {"x_weight": float(weight)}


def fit_suite(frame, x, y, kinds, seed=42, epochs=20, adaptive=False):
    """Fit a suite on complete cases or the explicit adaptive cohort."""
    inputs, config = prepare_fusion_fit(
        frame,
        x,
        y,
        seed=seed,
        epochs=epochs,
        adaptive=adaptive,
    )
    state = {}
    for kind in kinds:
        state[kind], config["models"][kind] = fit_fusion_candidate(
            kind,
            inputs,
            seed=seed,
            epochs=epochs,
            dropout=0.25 if adaptive else 0.0,
        )
    if "x_only" in state and "y_only" in state:
        models = config["models"]
        models["late"] = select_late_weight(
            inputs,
            state["x_only"],
            state["y_only"],
            models["x_only"]["calibration"],
            models["y_only"]["calibration"],
        )
    return state, config


# ====================== 02. Current Checkpoint Contract ======================
def save_suite(folder, stage, state, config):
    folder = Path(folder)
    prefix = f'{stage:02d}'
    name = {4: 'fusion', 5: 'advanced', 6: 'adaptive'}[stage]
    weights = {}
    for kind, model in state.items():
        if kind == 'prior':
            weights[kind] = model
        elif kind == 'mkl':
            weights[kind] = {
                k: torch.as_tensor(model[k])
                for k in ('x_train', 'y_train', 'weights', 'dual')
            }
        else:
            weights[kind] = model.state_dict()
    torch.save(weights, folder / f'{prefix}_model_state.pt')
    (folder / f'{prefix}_{name}_config.json').write_text(
        json.dumps(config, indent=2, allow_nan=False)
    )


def load_suite(folder, stage, frame, x, y):
    folder = Path(folder)
    name = {4: 'fusion', 5: 'advanced', 6: 'adaptive'}[stage]
    prefix = f'{stage:02d}'
    config = json.loads((folder / f'{prefix}_{name}_config.json').read_text())
    if (
        config['source_namespace'],
        config['release'],
        config['task_id'],
        config['feature_dimensions'],
    ) != (
        frame.source_namespace.iloc[0],
        str(frame.release.iloc[0]),
        frame.task_id.iloc[0],
        [x.shape[1], y.shape[1]],
    ):
        raise ValueError('Incompatible fitted model contract.')
    availability = frame[["x_present", "y_present"]]
    eligible = (
        availability.any(axis=1) if stage == 6 else availability.all(axis=1)
    )
    for partition in ("train", "validation"):
        expected = set(frame.pair_id[frame.split.eq(partition) & eligible])
        if set(config[f"{partition}_pair_ids"]) != expected:
            raise ValueError("Model fit cohort differs from current manifest.")
    weights = torch.load(
        folder / f"{prefix}_model_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    if set(weights) != set(config["models"]) - {"late"}:
        raise ValueError("Checkpoint models differ from fitted configuration.")
    state = {}
    for kind, w in weights.items():
        if kind == 'prior':
            state[kind] = float(w)
        elif kind == 'mkl':
            state[kind] = {k: v.numpy() for k, v in w.items()}
        else:
            model = make_model(kind, x.shape[1], y.shape[1])
            model.load_state_dict(w)
            model.eval()
            state[kind] = model
    return state, config


# ===================== 03. Condition-specific Inference ======================
def predict_suite(state, config, frame, x, y, mask, condition):
    if (
        len(x) != len(frame)
        or len(y) != len(frame)
        or np.shape(mask) != (len(frame), 2)
        or frame.pair_id.duplicated().any()
    ):
        raise ValueError('Prediction arrays and identities disagree.')
    if any(
        frame[k].nunique() != 1 or str(frame[k].iloc[0]) != str(config[k])
        for k in ('source_namespace', 'release', 'task_id')
    ):
        raise ValueError('Prediction provenance differs from fitted model.')
    x, y = apply_scale(x, y, config["scaler"])
    mask = np.asarray(mask, bool)
    predictions = []
    n = len(frame)
    for kind, details in config['models'].items():
        if kind == 'prior':
            eligible = np.ones(n, bool)
        elif kind == 'late':
            eligible = mask.all(1)
        else:
            eligible = model_eligible(kind, mask)
        prob = np.full(n, np.nan)
        if eligible.any():
            ix = np.flatnonzero(eligible)
            if kind == 'prior':
                prob[ix] = state[kind]
            elif kind == 'late':
                w = details['x_weight']
                a = calibrated(
                    infer_logits(state['x_only'], x[ix], y[ix], mask[ix]),
                    config['models']['x_only']['calibration'],
                )
                b = calibrated(
                    infer_logits(state['y_only'], x[ix], y[ix], mask[ix]),
                    config['models']['y_only']['calibration'],
                )
                prob[ix] = w * a + (1 - w) * b
            else:
                scores = (
                    mkl_logits(state[kind], x[ix], y[ix])
                    if kind == 'mkl'
                    else infer_logits(state[kind], x[ix], y[ix], mask[ix])
                )
                prob[ix] = calibrated(scores, details['calibration'])
        result = frame[KEY + ['target']].copy()
        result['model'] = kind
        result['condition'] = condition
        result['probability'] = prob
        result['x_present'], result['y_present'] = mask[:, 0], mask[:, 1]
        predictions.append(result)
    return pd.concat(predictions, ignore_index=True)


def evaluate_complete_cases(state, config, frame, x, y, *, seed=42):
    """Score fixed models on matched, wrong-pair and removal controls."""
    mask = frame[["x_present", "y_present"]].to_numpy(bool)
    predictions = []
    for partition in ("validation", "test"):
        indices = np.flatnonzero(
            frame.split.eq(partition).to_numpy() & mask.all(1)
        )
        keys = frame.iloc[indices].reset_index(drop=True)
        a, b, observed = x[indices], y[indices], mask[indices]
        wrong = different_group_permutation(keys.group_id, seed)
        conditions = [
            ("matched_complete", b, observed),
            ("wrong_pair", b[wrong], observed),
        ]
        for j, label in enumerate(("remove_x", "remove_y")):
            at_evaluation = observed.copy()
            at_evaluation[:, j] = False
            conditions.append((label, b, at_evaluation))
        for label, partner, available in conditions:
            predictions.append(
                predict_suite(
                    state, config, keys, a, partner, available, label
                )
            )
    return pd.concat(predictions, ignore_index=True)


def prediction_metrics(table):
    rows = []
    for (model, condition, split), g in table.groupby(
        ['model', 'condition', 'split']
    ):
        observed = g.probability.notna()
        a = g.loc[observed]
        y = a.target.to_numpy()
        p = a.probability.to_numpy()
        row = {
            'model': model,
            'condition': condition,
            'split': split,
            'n': len(g),
            'scored': len(a),
            'coverage': len(a) / len(g),
            'positives': int(y.sum()),
            'groups': a.group_id.nunique(),
        }
        if len(a):
            d = p >= 0.5
            tn, fp, fn, tp = confusion_matrix(y, d, labels=[0, 1]).ravel()
            row.update(
                brier=brier_score_loss(y, p),
                log_loss=log_loss(y, p, labels=[0, 1]),
                f1=f1_score(y, d, zero_division=0) if tp + fp + fn else np.nan,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                specificity=tn / (tn + fp) if tn + fp else np.nan,
                auroc=(
                    roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
                ),
                average_precision=(
                    average_precision_score(y, p)
                    if len(np.unique(y)) == 2
                    else np.nan
                ),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_brier(table, baseline='x_only', draws=300, seed=42):
    """Pair by full keys and condition, resample independent groups together."""
    rng = np.random.default_rng(seed)
    rows = []
    for (condition, split), g in table.groupby(['condition', 'split']):
        b = g[g.model.eq(baseline)]
        for model, a in g.groupby('model'):
            if model == baseline or b.empty:
                continue
            j = a.merge(
                b[KEY + ['target', 'probability']],
                on=KEY,
                validate='one_to_one',
                suffixes=('_a', '_b'),
            )
            if not j.target_a.eq(j.target_b).all():
                raise ValueError('Targets differ between models.')
            j = j.dropna(subset=['probability_a', 'probability_b']).copy()
            if j.empty:
                continue
            j['delta'] = (j.probability_a - j.target_a) ** 2 - (
                j.probability_b - j.target_b
            ) ** 2
            stats = (
                j.groupby('group_id').delta.agg(['sum', 'count']).to_numpy()
            )
            diff = j.delta.mean()
            lo = hi = np.nan
            if len(stats) >= 5:
                ix = rng.integers(0, len(stats), size=(draws, len(stats)))
                boot = stats[ix].sum(1)
                lo, hi = np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975])
            rows.append(
                dict(
                    model=model,
                    baseline=baseline,
                    condition=condition,
                    split=split,
                    n=len(j),
                    groups=len(stats),
                    delta_brier=diff,
                    lower=lo,
                    upper=hi,
                )
            )
    return pd.DataFrame(rows)
