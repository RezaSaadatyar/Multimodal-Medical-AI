# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Matched temporal baselines and mask-aware PyTorch forecasting."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from longitudinal_data import (
    summaries,
    scale_history,
    HORIZONS,
    stress_histories,
)


# =============================== 01. Masked Mse ==============================
def masked_mse(pred, target, mask):
    if (
        pred.shape != target.shape
        or mask.shape != target.shape
        or not mask.any()
    ):
        raise ValueError('Incompatible or empty target mask.')
    return (pred[mask] - target[mask]).square().mean()


# ================================== 02. Grud =================================
class GRUD(nn.Module):
    """Decay towards training mean (zero after scaling), and decay hidden state."""

    def __init__(self, d=3, width=24):
        super().__init__()
        self.dx = nn.Parameter(torch.zeros(d))
        self.dh = nn.Linear(d, width)
        self.cell = nn.GRUCell(3 * d, width)
        self.head = nn.Linear(width, 3)

    def forward(self, x, m, dt):
        last = torch.zeros_like(x[:, 0])
        h = x.new_zeros((len(x), self.cell.hidden_size))
        for t in range(x.shape[1]):
            decay = torch.exp(
                -torch.relu(dt[:, t] * torch.nn.functional.softplus(self.dx))
            )
            v = torch.where(m[:, t], x[:, t], decay * last)
            h = h * torch.exp(-torch.relu(self.dh(dt[:, t])))
            h = self.cell(torch.cat([v, m[:, t].float(), dt[:, t]], -1), h)
            last = torch.where(m[:, t], x[:, t], last)
        return self.head(h)


# ============================== 03. Temporalnet ==============================
class TemporalNet(nn.Module):
    def __init__(self, kind, d=3, width=24):
        super().__init__()
        self.kind = kind
        self.embed = nn.Linear(d * 3 + 1, width)
        self.seq = (
            nn.LSTM(width, width, batch_first=True)
            if kind == 'lstm'
            else nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    width, 4, 48, batch_first=True, dropout=0.1
                ),
                2,
            )
        )
        self.head = nn.Linear(width, 3)

    def forward(self, x, m, dt):
        time = (
            torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
            .view(1, -1, 1)
            .expand(len(x), -1, -1)
            / x.shape[1]
        )
        z = self.embed(
            torch.cat(
                [torch.where(m, x, torch.zeros_like(x)), m.float(), dt, time],
                -1,
            )
        )
        if self.kind == 'lstm':
            z, _ = self.seq(z)
        else:
            causal = torch.ones(
                z.shape[1], z.shape[1], dtype=torch.bool, device=x.device
            ).triu(1)
            z = self.seq(z, mask=causal)
        return self.head(z[:, -1])


# ============================== 04. Fit Network ==============================
def fit_network(net, inputs, y, mask, train, val, epochs=18, seed=54):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = float('inf')
    state = None
    for _ in range(epochs):
        net.train()
        for idx in np.array_split(
            rng.permutation(np.flatnonzero(train)),
            max(1, int(train.sum()) // 32),
        ):
            if not mask[idx].any():
                continue
            loss = masked_mse(
                net(*(v[idx] for v in inputs)), y[idx], mask[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = float(
                masked_mse(net(*(v[val] for v in inputs)), y[val], mask[val])
            )
        if score < best:
            best = score
            state = copy.deepcopy(net.state_dict())
    if state is None:
        raise RuntimeError('No finite validation fit.')
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return net(*inputs).cpu().numpy(), best


# ========================= 05. Mixed Effect Forecast =========================
def mixed_effect_forecast(x, mask, train, horizons=HORIZONS):
    """Fit population random intercept/slope; update test effects from past only."""
    import statsmodels.api as sm

    # Feature 0 is a noisy measurement of the latent reference.
    i, t = np.where(mask[train, :, 0])
    v = x[train, :, 0][i, t]
    time = t + 1.0 - x.shape[1]
    design = np.column_stack([np.ones(len(t)), time])
    fit = sm.MixedLM(v, design, groups=i, exog_re=design).fit(
        reml=True, method='lbfgs', disp=False
    )
    beta = np.asarray(fit.fe_params)
    cov = np.asarray(fit.cov_re)
    noise = max(float(fit.scale), 1e-8)
    out = []
    for values, m in zip(x[:, :, 0], mask[:, :, 0]):
        t = np.flatnonzero(m) + 1.0 - x.shape[1]
        d = np.column_stack([np.ones(len(t)), t])
        obs = values[m]
        random = (
            cov
            @ d.T
            @ np.linalg.solve(
                d @ cov @ d.T + noise * np.eye(len(t)), obs - d @ beta
            )
            if len(t)
            else np.zeros(2)
        )
        out.append(
            np.column_stack([np.ones(len(horizons)), horizons])
            @ (beta + random)
        )
    return np.array(out), bool(fit.converged)


# ============================== 06. Predictions ==============================
def forecast_population(manifest, a):
    """Prepare Training scaling and shared, fixed held-out stress inputs."""
    train = manifest.split.eq("train").to_numpy()
    xs, mean, sd = scale_history(a, train)
    masked, shifted_manifest, shifted = stress_histories(a)
    test = manifest.split.eq("test").to_numpy()
    masked_test = {
        key: value if key == "horizons" else value[test]
        for key, value in masked.items()
    }
    stress = [
        (
            "missing_modality",
            manifest.loc[test].reset_index(drop=True),
            masked_test,
        ),
        ("parameter_shift", shifted_manifest, shifted),
    ]
    return train, xs, mean, sd, stress


def forecast_rows(manifest, model, target, prediction):
    """Write one keyed prediction row per origin and configured horizon."""
    rows = [
        (
            r.patient_id,
            r.origin,
            h,
            r.split,
            model,
            target[i, j],
            prediction[i, j],
        )
        for i, r in enumerate(manifest.itertuples())
        for j, h in enumerate(HORIZONS)
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "patient_id",
            "origin",
            "horizon",
            "split",
            "model",
            "target",
            "prediction",
        ],
    )
    return frame.assign(
        task="synthetic_state_forecast",
        target_status="simulator_reference",
        time_unit="simulated_month",
    )


def perform_stress(stress, model, mean, sd, predict):
    """Apply a fixed predictor to each controlled stress population."""
    tables = []
    for condition, manifest, arrays in stress:
        mask = arrays["mask"]
        x = np.where(mask, (arrays["x"] - mean) / sd, 0).astype("float32")
        point = predict(x, mask, arrays["delta"])
        tables.append(
            forecast_rows(manifest, model, arrays["y"], point).assign(
                condition=condition
            )
        )
    return pd.concat(tables, ignore_index=True)


def statistical_baselines(a, train):
    """Shared past-only baselines on native observed proxy values."""
    x, mask, y, target_mask = (
        a[key] for key in ("x", "mask", "y", "target_mask")
    )
    raw = summaries(x, mask)
    present = mask[:, :, 0].any(1)
    baseline = np.where(
        present, raw[:, 0], np.mean(y[train & target_mask[:, 0], 0])
    )
    return {
        "persistence": np.repeat(baseline[:, None], len(HORIZONS), 1),
        "historical_mean": np.repeat(
            np.where(present, raw[:, 1], baseline)[:, None], len(HORIZONS), 1
        ),
        "past_trend": baseline[:, None] + raw[:, 3:4] * HORIZONS,
    }


def fit_mixed_baseline(a, train):
    settings = {}
    try:
        prediction, converged = mixed_effect_forecast(a["x"], a["mask"], train)
        settings["mixed_converged"] = converged
        if not converged:
            settings["mixed_warning"] = (
                "Optimiser did not converge; descriptive only."
            )
        return prediction, settings
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        return None, {"mixed_failure": str(exc)}


def fit_ridge_baseline(a, population):
    train, xs, mean, sd, stress = population
    s = summaries(xs, a["mask"])
    y, ym = a["y"], a["target_mask"]
    models = [
        Ridge(alpha=1).fit(s[train & ym[:, j]], y[train & ym[:, j], j])
        for j in range(len(HORIZONS))
    ]

    def predict(x, mask, _):
        z = summaries(x, mask)
        return np.column_stack([model.predict(z) for model in models])

    return predict(xs, a["mask"], None), perform_stress(
        stress, "ridge", mean, sd, predict
    )


def fit_quantile_baseline(a, population, *, seed=54):
    train, xs, _, _, _ = population
    s = summaries(xs, a["mask"])
    y, ym = a["y"], a["target_mask"]
    bounds = []
    for q in (0.1, 0.9):
        bounds.append(
            np.column_stack(
                [
                    GradientBoostingRegressor(
                        loss="quantile",
                        alpha=q,
                        n_estimators=60,
                        random_state=seed,
                    )
                    .fit(s[train & ym[:, j]], y[train & ym[:, j], j])
                    .predict(s)
                    for j in range(len(HORIZONS))
                ]
            )
        )
    return np.minimum(*bounds), np.maximum(*bounds)


def fit_temporal_candidate(
    kind, manifest, a, population, *, epochs=18, seed=54, device="cpu"
):
    """Fit one temporal architecture on common observed targets and score shifts."""
    train, xs, mean, sd, stress = population
    val = manifest.split.eq("validation").to_numpy()

    def tensors(x, mask, delta):
        return tuple(
            torch.as_tensor(v, device=device) for v in (x, mask, delta)
        )

    inputs = tensors(xs, a["mask"], a["delta"])
    y = torch.as_tensor(np.nan_to_num(a["y"]), device=device)
    mask = torch.as_tensor(a["target_mask"], device=device)
    torch.manual_seed(seed)
    net = (GRUD() if kind == "grud" else TemporalNet(kind)).to(device)
    point, score = fit_network(net, inputs, y, mask, train, val, epochs, seed)

    def predict(x, observed, delta):
        with torch.no_grad():
            return net(*tensors(x, observed, delta)).cpu().numpy()

    return point, score, perform_stress(stress, kind, mean, sd, predict)


def collect_forecasts(
    manifest,
    a,
    points,
    bounds,
    population,
    mixed_settings,
    neural_runs,
    ridge_stress,
    *,
    epochs=18,
    seed=54,
):
    _, _, mean, sd, _ = population
    settings = {
        "seed": seed,
        "epochs": epochs,
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        **mixed_settings,
    }
    rows = [
        forecast_rows(manifest, model, a["y"], point).assign(
            lower=np.nan, upper=np.nan
        )
        for model, point in points.items()
        if point is not None
    ]
    stress = [ridge_stress]
    for model, (point, score, stressed) in neural_runs.items():
        settings[f"{model}_val_mse"] = score
        rows.append(
            forecast_rows(manifest, model, a["y"], point).assign(
                lower=np.nan, upper=np.nan
            )
        )
        stress.append(stressed)
    lower, upper = bounds
    rows.append(
        forecast_rows(
            manifest, "quantile_gb", a["y"], (lower + upper) / 2
        ).assign(lower=lower.ravel(), upper=upper.ravel())
    )
    columns = [
        "patient_id",
        "origin",
        "horizon",
        "split",
        "model",
        "target",
        "prediction",
        "lower",
        "upper",
        "task",
        "target_status",
        "time_unit",
    ]
    frame = pd.concat(rows, ignore_index=True)[columns]
    metrics = forecast_metrics(frame)
    eligible = metrics.query("split=='validation' and model!='quantile_gb'")
    if not settings.get("mixed_converged", False):
        eligible = eligible[eligible.model.ne("mixed_effects")]
    settings["selected"] = str(eligible.groupby("model").mae.mean().idxmin())
    stress_columns = [
        "patient_id",
        "origin",
        "horizon",
        "split",
        "model",
        "target",
        "prediction",
        "condition",
        "task",
        "target_status",
        "time_unit",
    ]
    return (
        frame,
        metrics,
        settings,
        pd.concat(stress, ignore_index=True)[stress_columns],
    )


def predictions(manifest, a, epochs=18, seed=54, device="cpu"):
    population = forecast_population(manifest, a)
    train = population[0]
    points = statistical_baselines(a, train)
    points["mixed_effects"], mixed_settings = fit_mixed_baseline(a, train)
    points["ridge"], stress = fit_ridge_baseline(a, population)
    bounds = fit_quantile_baseline(a, population, seed=seed)
    runs = {
        kind: fit_temporal_candidate(
            kind,
            manifest,
            a,
            population,
            epochs=epochs,
            seed=seed,
            device=device,
        )
        for kind in ("grud", "lstm", "transformer")
    }
    return collect_forecasts(
        manifest,
        a,
        points,
        bounds,
        population,
        mixed_settings,
        runs,
        stress,
        epochs=epochs,
        seed=seed,
    )


# ============================ 07. Forecast Metrics ===========================
def forecast_metrics(frame):
    rows = []
    for (model, split, h), g in frame.groupby(['model', 'split', 'horizon']):
        g = g.dropna(subset=['target', 'prediction'])
        err = g.prediction - g.target
        patient = (
            pd.DataFrame(
                {'patient_id': g.patient_id, 'ae': abs(err), 'se': err**2}
            )
            .groupby('patient_id')
            .mean()
        )
        rows.append(
            (
                model,
                split,
                h,
                len(patient),
                len(g),
                patient.ae.mean(),
                np.sqrt(patient.se.mean()),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            'model',
            'split',
            'horizon',
            'patients',
            'rows',
            'mae',
            'rmse',
        ],
    )


# ============================== 08. Change Alert =============================
def change_alert(values, threshold=2.5):
    """Past-only sequential standardised deviation; no clinical diagnosis."""
    v = np.asarray(values, float)
    out = np.zeros(len(v), bool)
    for t in range(4, len(v)):
        out[t] = abs(v[t] - v[:t].mean()) > threshold * max(
            v[:t].std(ddof=1), 0.1
        )
    return out
