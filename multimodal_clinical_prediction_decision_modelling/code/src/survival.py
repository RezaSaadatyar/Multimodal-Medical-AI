# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Survival, competing-event and censor-aware evaluation teaching methods."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
from scipy.integrate import trapezoid
from scipy.special import logsumexp
from scipy.stats import spearmanr
from clinical_tasks import group_split, attach_split

HORIZONS = np.arange(1.0, 7.0)
FEATURES = ['x0', 'x1', 'x2', 'x3']


# ====================== 01. Independent Survival Cohort ======================


def simulate_survival(n=600, seed=57):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    t1 = rng.exponential(1 / (0.13 * np.exp(0.55 * x[:, 0] - 0.3 * x[:, 1])))
    t2 = rng.exponential(1 / (0.08 * np.exp(0.4 * x[:, 2])))
    censor = rng.uniform(1.5, 10.0, n)
    time = np.minimum(np.minimum(t1, t2), censor)
    status = np.where(
        (t1 <= t2) & (t1 <= censor),
        1,
        np.where((t2 < t1) & (t2 <= censor), 2, 0),
    )
    f = pd.DataFrame(x, columns=FEATURES)
    f['record_id'] = [f'surv-r{i:05d}' for i in range(n)]
    f['patient_id'] = [f'surv-p{i:05d}' for i in range(n)]
    f['time'] = time
    f['status'] = status
    f['event'] = status > 0
    f['source'] = 'synthetic.mmai04.survival'
    f['release'] = '1.0'
    f['task'] = 'all_event_survival'
    f['site'] = 'simulated'
    return attach_split(f, group_split(f, seed))


# ================= 02. Product-limit and Competing Incidence =================


def km_curve(time, event):
    """Product-limit estimate, with events before censoring at tied times."""
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    if (
        time.shape != event.shape
        or not np.isfinite(time).all()
        or (time < 0).any()
    ):
        raise ValueError('Invalid survival data.')
    s = 1.0
    rows = [(0.0, 1.0, len(time), 0)]
    for t in np.unique(time[event]):
        risk = (time >= t).sum()
        d = ((time == t) & event).sum()
        s *= 1 - d / risk
        rows.append((float(t), s, int(risk), int(d)))
    return pd.DataFrame(
        rows, columns=['time', 'survival', 'risk_set', 'events']
    )


def step_at(curve, t, left=False):
    idx = (
        np.searchsorted(
            curve.time.to_numpy(), t, side='left' if left else 'right'
        )
        - 1
    )
    return np.where(
        idx < 0, 1.0, curve.survival.to_numpy()[np.maximum(idx, 0)]
    )


def cumulative_incidence(time, status):
    """Aalen–Johansen empirical cumulative incidence for two event causes."""
    time = np.asarray(time)
    status = np.asarray(status)
    if not np.isin(status, [0, 1, 2]).all():
        raise ValueError('Invalid event code.')
    s = 1.0
    f1 = f2 = 0.0
    rows = [(0.0, s, f1, f2)]
    for t in np.unique(time[status > 0]):
        n = (time >= t).sum()
        d1 = ((time == t) & (status == 1)).sum()
        d2 = ((time == t) & (status == 2)).sum()
        f1 += s * d1 / n
        f2 += s * d2 / n
        s *= 1 - (d1 + d2) / n
        rows.append((t, s, f1, f2))
    return pd.DataFrame(rows, columns=['time', 'survival', 'cif_1', 'cif_2'])


# ================== 03. Cox Model and Landmark Diagnostics ===================


def cox_breslow(x, t, e, penalty=0.01):
    """Penalised negative Cox partial log likelihood, Breslow tie handling."""
    x = np.asarray(x, float)
    t = np.asarray(t, float)
    e = np.asarray(e, bool)
    event_times = np.unique(t[e])
    n_events = e.sum()
    if not n_events:
        raise ValueError('Cox fitting needs observed events.')

    def objective(beta):
        eta = x @ beta
        value = 0.0
        grad = np.zeros_like(beta)
        for u in event_times:
            deaths = (t == u) & e
            risk = t >= u
            d = deaths.sum()
            z = logsumexp(eta[risk])
            value += d * z - eta[deaths].sum()
            w = np.exp(eta[risk] - z)
            grad += d * (w @ x[risk]) - x[deaths].sum(0)
        return (
            value / n_events + penalty * (beta @ beta) / 2,
            grad / n_events + penalty * beta,
        )

    opt = minimize(objective, np.zeros(x.shape[1]), jac=True, method='BFGS')
    if not opt.success:
        raise RuntimeError(f'Cox optimisation: {opt.message}')
    eta = x @ opt.x
    increments = [
        ((t == u) & e).sum() * np.exp(-logsumexp(eta[t >= u]))
        for u in event_times
    ]
    return opt.x, event_times, np.cumsum(increments)


def cox_survival(x, beta, times, cumhaz, horizons):
    idx = np.searchsorted(times, horizons, side='right') - 1
    h = np.where(idx < 0, 0.0, cumhaz[np.maximum(idx, 0)])
    return np.exp(-np.exp(x @ beta)[:, None] * h[None, :])


def schoenfeld_diagnostic(x, t, e, beta):
    """Exploratory residual/time association, not a formal scaled PH test."""
    eta = x @ beta
    rows = []
    times = []
    for i in np.flatnonzero(e):
        risk = t >= t[i]
        w = np.exp(eta[risk] - logsumexp(eta[risk]))
        rows.append(x[i] - w @ x[risk])
        times.append(t[i])
    residual = np.asarray(rows)
    return pd.DataFrame(
        {
            'feature': FEATURES,
            'spearman_residual_log_time': [
                spearmanr(residual[:, j], np.log1p(times)).statistic
                for j in range(x.shape[1])
            ],
        }
    )


def landmark(frame, at):
    """Event-free and observable beyond landmark; baseline predictors only."""
    f = frame.loc[frame.time > at].copy()
    f['time'] = f.time - at
    return f


# ====================== 04. Censor-aware Neural Hazard =======================


def hazard_loss(logits, time, event, edges):
    """Discrete hazard likelihood: completed non-event bins and event bin.

    A censor inside a bin does not certify that bin's survival. Events after
    the grid contribute only fully completed survival bins.
    """
    edges = torch.as_tensor(edges, dtype=logits.dtype, device=logits.device)
    time = torch.as_tensor(time, dtype=logits.dtype, device=logits.device)
    event = torch.as_tensor(event, dtype=torch.bool, device=logits.device)
    at_event = (
        event[:, None]
        & (time[:, None] <= edges)
        & (time[:, None] > torch.cat([edges.new_tensor([0.0]), edges[:-1]]))
    )
    survived = (edges[None, :] <= time[:, None]) & ~at_event
    loss = -(
        F.logsigmoid(-logits) * survived + F.logsigmoid(logits) * at_event
    ).sum(1)
    return loss.mean()


class DiscreteHazard(nn.Module):
    def __init__(self, p, bins):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(p, 24), nn.GELU(), nn.Linear(24, bins)
        )

    def forward(self, x):
        return self.net(x)


def neural_survival(x, t, e, tr, va, device='cpu', seed=57, epochs=35):
    torch.manual_seed(seed)
    model = DiscreteHazard(x.shape[1], len(HORIZONS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    tx = torch.tensor(x, dtype=torch.float32, device=device)
    best = float('inf')
    state = None
    history = []
    for ep in range(epochs):
        model.train()
        loss = hazard_loss(model(tx[tr]), t[tr], e[tr], HORIZONS)
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = float(hazard_loss(model(tx[va]), t[va], e[va], HORIZONS))
        history.append(
            {
                'epoch': ep + 1,
                'validation_nll': v,
                'train_nll': float(loss.detach()),
            }
        )
        if v < best:
            best = v
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        s = torch.sigmoid(-model(tx)).cumprod(1).cpu().numpy()
    return (
        s,
        pd.DataFrame(history),
        {k: v.detach().cpu() for k, v in state.items()},
    )


# ================== 05. Concordance and Horizon Evaluation ===================


def harrell_c(t, e, risk):
    """Comparable pairs: observed earlier event; exact risk ties get half."""
    t = np.asarray(t)
    e = np.asarray(e, bool)
    risk = np.asarray(risk)
    pairs = (t[:, None] < t[None, :]) & e[:, None]
    n = pairs.sum()
    if not n:
        return np.nan
    delta = risk[:, None] - risk[None, :]
    return float(
        ((delta > 0) & pairs).sum() / n
        + 0.5 * ((delta == 0) & pairs).sum() / n
    )


def horizon_metrics(t, e, s, h, train_t, train_e):
    """IPCW Brier and cumulative/dynamic AUC using training censoring KM.

    Cases: observed event by h. Controls: observed beyond h. Unknown at h
    are not labelled negative. Unsupported follow-up is reported as NaN.
    """
    t = np.asarray(t, float)
    e = np.asarray(e, bool)
    s = np.asarray(s, float)
    if not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError('Invalid survival probabilities.')
    censor = km_curve(train_t, ~np.asarray(train_e, bool))
    cases = (t <= h) & e
    controls = t > h
    g_case = step_at(censor, t[cases], left=True)
    g_h = float(step_at(censor, h))
    row = {
        'horizon': h,
        'n': len(t),
        'cases': int(cases.sum()),
        'controls': int(controls.sum()),
        'unknown': int((~cases & ~controls).sum()),
        'g_horizon': g_h,
        'brier_ipcw': np.nan,
        'auc_dynamic': np.nan,
        'mean_event_risk': float((1 - s).mean()),
        'km_event_risk': float(1 - step_at(km_curve(t, e), h)),
    }
    if (
        h >= np.max(train_t)
        or g_h <= 1e-6
        or np.any(g_case <= 1e-6)
        or not controls.any()
        or not cases.any()
    ):
        return row
    w1 = 1 / g_case
    w0 = 1 / g_h
    row['brier_ipcw'] = float(
        (np.sum(s[cases] ** 2 * w1) + np.sum((1 - s[controls]) ** 2 * w0))
        / len(t)
    )
    delta = (1 - s[cases, None]) - (1 - s[None, controls])
    wins = (delta > 0) + 0.5 * (delta == 0)
    row['auc_dynamic'] = float(
        np.sum(wins * w1[:, None]) / (w1.sum() * controls.sum())
    )
    return row


# ========================== 06. Survival Benchmark ===========================


def prepare_survival(frame):
    """Share a Training-fitted scaler and the prescribed split for prognosis."""
    x = frame[FEATURES].to_numpy(float)
    t, e = frame.time.to_numpy(), frame.event.to_numpy(bool)
    tr, va = (
        frame.split.eq(role).to_numpy() for role in ("train", "validation")
    )
    mu = x[tr].mean(0)
    sd = np.maximum(x[tr].std(0), 1e-6)
    return ((x - mu) / sd, t, e, tr, va), {
        "mean": mu.tolist(),
        "scale": sd.tolist(),
    }


def fit_kaplan_meier(survival_data):
    _, t, e, tr, _ = survival_data
    km = km_curve(t[tr], e[tr])
    return np.tile(step_at(km, HORIZONS), (len(t), 1))


def fit_cox(survival_data):
    x, t, e, tr, _ = survival_data
    beta, times, hazard = cox_breslow(x[tr], t[tr], e[tr])
    values = cox_survival(x, beta, times, hazard, HORIZONS)
    config = {
        "cox_beta": beta.tolist(),
        "cox_event_times": times.tolist(),
        "cox_baseline_cumhaz": hazard.tolist(),
    }
    return values, config, schoenfeld_diagnostic(x[tr], t[tr], e[tr], beta)


def fit_survival_forest(survival_data, *, seed=57):
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv

    x, t, e, tr, _ = survival_data
    parameters = {
        "n_estimators": 70,
        "min_samples_split": 12,
        "min_samples_leaf": 6,
        "max_features": "sqrt",
    }
    forest = RandomSurvivalForest(**parameters, n_jobs=2, random_state=seed)
    forest.fit(x[tr], Surv.from_arrays(e[tr], t[tr]))
    values = np.asarray(
        [
            [fn(h) for h in HORIZONS]
            for fn in forest.predict_survival_function(x)
        ]
    )
    return values, parameters


def evaluate_survival(frame, survival_data, predictions):
    """Evaluate compatible forecasts at the same horizons and censoring reference."""
    _, t, e, tr, _ = survival_data
    tables = []
    scores = []
    for name, s in predictions.items():
        if np.any(np.diff(s, axis=1) > 1e-6):
            raise ValueError('Survival must be non-increasing.')
        for role in ['validation', 'test']:
            m = frame.split.eq(role).to_numpy()
            c = harrell_c(t[m], e[m], 1 - s[m, -1])
            role_rows = []
            for j, h in enumerate(HORIZONS):
                f = frame.loc[
                    m,
                    [
                        'record_id',
                        'patient_id',
                        'source',
                        'release',
                        'task',
                        'site',
                        'split',
                        'time',
                        'status',
                        'event',
                    ],
                ].copy()
                f['model'] = name
                f['horizon'] = h
                f['survival_probability'] = s[m, j]
                tables.append(f)
                row = horizon_metrics(t[m], e[m], s[m, j], h, t[tr], e[tr])
                role_rows.append(row)
            b = np.array([q['brier_ipcw'] for q in role_rows])
            ibs = (
                float(trapezoid(b, HORIZONS) / (HORIZONS[-1] - HORIZONS[0]))
                if np.isfinite(b).all()
                else np.nan
            )
            scores.extend(
                [
                    {
                        'task': 'all_event_survival',
                        'model': name,
                        'split': role,
                        'c_index_at_last_horizon': c,
                        'integrated_brier_grid': ibs,
                        **q,
                    }
                    for q in role_rows
                ]
            )
    return pd.concat(tables, ignore_index=True), pd.DataFrame(scores)


def survival_config(scaling, cox, forest, history, *, seed=57):
    return {
        "seed": seed,
        "horizons": HORIZONS.tolist(),
        "time_unit": "synthetic time unit",
        **scaling,
        **cox,
        "forest": forest,
        "neural_epochs": 35,
        "neural_selected_epoch": int(history.validation_nll.idxmin() + 1),
        "event": "either of two simulated causes",
        "censor_reference": "training KM",
    }


def fit_survival(frame, device="cpu", seed=57):
    """All-event survival task; competing incidence is a separate description."""
    data, scaling = prepare_survival(frame)
    base = fit_kaplan_meier(data)
    cox, cox_config, ph = fit_cox(data)
    rf, forest_config = fit_survival_forest(data, seed=seed)
    neural, history, state = neural_survival(*data, device=device, seed=seed)
    predictions, metrics = evaluate_survival(
        frame,
        data,
        {
            "kaplan_meier": base,
            "cox_breslow": cox,
            "survival_forest": rf,
            "neural_hazard": neural,
        },
    )
    config = survival_config(
        scaling, cox_config, forest_config, history, seed=seed
    )
    return predictions, metrics, config, history, state, ph
