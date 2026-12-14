# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Time-bounded event tokens, masked outcomes and matched transformer heads."""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F
from clinical_tasks import group_split, attach_split
from clinical_evaluation import (
    records,
    fit_calibration,
    apply_calibration,
    select_threshold,
)

OUTCOMES = ('event_12h', 'event_48h')


# ===================== 01. Event Source and Eligibility ======================


def simulate_events(n_groups=320, repeats=2, seed=71):
    rng = np.random.default_rng(seed)
    n = n_groups * repeats
    z = np.repeat(
        rng.normal(size=(n_groups, 3)), repeats, axis=0
    ) + rng.normal(0, 0.4, (n, 3))
    f = pd.DataFrame(
        {
            'record_id': [f'mt-r{i:06d}' for i in range(n)],
            'patient_id': np.repeat(
                [f'mt-p{i:05d}' for i in range(n_groups)], repeats
            ),
            'source': 'synthetic.mmai04.events',
            'release': '1.0',
            'task': 'multioutcome',
            'site': np.where(z[:, 2] > 0, 'sim_B', 'sim_A'),
        }
    )
    f[OUTCOMES[0]] = rng.binomial(
        1, expit(-1.7 + z[:, 0] + 0.5 * z[:, 1])
    ).astype(float)
    f[OUTCOMES[1]] = rng.binomial(
        1, expit(-1.2 + 0.8 * z[:, 0] - 0.85 * z[:, 1])
    ).astype(float)
    for i, k in enumerate(OUTCOMES):
        f.loc[rng.random(n) < (0.08 + 0.07 * i), k] = np.nan
    rows = []
    for i, r in enumerate(f.record_id):
        # A guaranteed baseline token, then irregular observed and late events.
        rows.append((r, 1, float(z[i, 0] + rng.normal(0, 0.3)), -24.0, -23.0))
        for _ in range(rng.integers(4, 14)):
            code = int(rng.integers(1, 5))
            time = float(rng.uniform(-24, 4))
            release = time + float(rng.uniform(0, 3))
            value = float(z[i, (code - 1) % 3] + rng.normal(0, 0.5))
            rows.append((r, code, value, time, release))
    events = pd.DataFrame(
        rows,
        columns=['record_id', 'code', 'value', 'measured_h', 'released_h'],
    )
    events['unit'] = 'synthetic_standardised_unit'
    return attach_split(f, group_split(f, seed)), events


def prepare_tokens(frame, events, max_tokens=16):
    """Encode valid past events in ascending release order; pad with code 0."""
    if not events.record_id.isin(frame.record_id).all():
        raise ValueError('Unlinked event ID.')
    if (
        not events.code.isin([1, 2, 3, 4]).all()
        or not events.unit.eq('synthetic_standardised_unit').all()
    ):
        raise ValueError('Invalid code/unit.')
    eligible = (
        (events.measured_h >= -24)
        & (events.measured_h <= events.released_h)
        & (events.released_h <= 0)
        & np.isfinite(events.value)
    )
    e = events.loc[eligible].sort_values(
        ['record_id', 'released_h', 'measured_h', 'code'], kind='stable'
    )
    groups = {k: v.tail(max_tokens) for k, v in e.groupby('record_id')}
    c = np.zeros((len(frame), max_tokens), dtype=np.int64)
    v = np.zeros_like(c, dtype=np.float32)
    t = np.zeros_like(v)
    mask = np.zeros_like(c, dtype=bool)
    for i, r in enumerate(frame.record_id):
        if r not in groups:
            raise ValueError(
                'Every simulated encounter needs an eligible token.'
            )
        g = groups[r]
        n = len(g)
        c[i, :n] = g.code
        v[i, :n] = g.value
        t[i, :n] = g.released_h / 24
        mask[i, :n] = True
    tr = frame.split.eq('train').to_numpy()
    mu = float(v[tr][mask[tr]].mean())
    sd = float(max(v[tr][mask[tr]].std(), 1e-6))
    v = np.where(mask, (v - mu) / sd, 0.0).astype(np.float32)
    return (c, v, t, mask), {
        'value_mean': mu,
        'value_scale': sd,
        'max_tokens': max_tokens,
        'excluded_events': int((~eligible).sum()),
    }


# ==================== 02. Sequence Model and Masked Loss =====================


class ClinicalTransformer(nn.Module):
    def __init__(self, outputs=2, width=24):
        super().__init__()
        self.code = nn.Embedding(5, width, padding_idx=0)
        self.numeric = nn.Linear(2, width)
        layer = nn.TransformerEncoderLayer(
            width,
            4,
            dim_feedforward=48,
            dropout=0.1,
            batch_first=True,
            activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(
            layer, 2, enable_nested_tensor=False
        )
        self.heads = nn.ModuleList(
            [nn.Linear(width, 1) for _ in range(outputs)]
        )

    def forward(self, c, v, t, m):
        if not m.any(1).all():
            raise ValueError('Encounter with no observed events.')
        z = self.code(c) + self.numeric(torch.stack([v, t], -1))
        z = self.encoder(z, src_key_padding_mask=~m)
        pool = (z * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)
        return torch.cat([head(pool) for head in self.heads], 1)


def masked_loss(logits, targets, observed, weights):
    """Weighted mean over observed target entries only, including empty batch."""
    if logits.shape != targets.shape or observed.shape != targets.shape:
        raise ValueError('Loss shapes differ.')
    weights = torch.as_tensor(
        weights, dtype=logits.dtype, device=logits.device
    )
    if weights.shape != (logits.shape[1],) or (weights <= 0).any():
        raise ValueError('Positive task weights required.')
    clean = torch.where(observed, targets, 0.0)
    if not ((clean == 0) | (clean == 1)).all():
        raise ValueError('Observed labels must be binary.')
    effective = observed.to(logits.dtype) * weights
    if not observed.any():
        return logits.sum() * 0
    return (
        F.binary_cross_entropy_with_logits(logits, clean, reduction='none')
        * effective
    ).sum() / effective.sum()


# =================== 03. Training and Checkpoint Selection ===================


def fit_transformer(arrays, y, train, val, weights, device, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ClinicalTransformer(y.shape[1]).to(device)
    data = [torch.as_tensor(a, device=device) for a in arrays]
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    mask = ~target.isnan()
    tr = np.flatnonzero(train)
    vi = np.flatnonzero(val)
    best = np.inf
    state = None
    history = []
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in np.array_split(
            rng.permutation(tr), max(1, int(np.ceil(len(tr) / 64)))
        ):
            if not mask[idx].any():
                continue
            loss = masked_loss(
                model(*[a[idx] for a in data]), target[idx], mask[idx], weights
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vl = float(
                masked_loss(
                    model(*[a[vi] for a in data]),
                    target[vi],
                    mask[vi],
                    weights,
                )
            )
        history.append(
            {
                'epoch': epoch + 1,
                'train_loss': float(np.mean(losses)),
                'validation_loss': vl,
            }
        )
        if vl < best:
            best = vl
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        p = expit(model(*data).cpu().numpy())
    return p, history, {k: v.detach().cpu() for k, v in state.items()}


# ====================== 04. Matched Outcome Experiments ======================


def fit_event_candidate(
    frame, arrays, name, indices, weights, *, device="cpu", seed=71, epochs=18
):
    """Train one outcome configuration and fit each head's calibration on Validation."""
    values = frame[list(OUTCOMES)].to_numpy()
    tr, va = (
        frame.split.eq(role).to_numpy() for role in ("train", "validation")
    )
    for j in indices:
        observed = np.isfinite(values[:, j])
        if (
            min(
                len(np.unique(values[tr & observed, j])),
                len(np.unique(values[va & observed, j])),
            )
            < 2
        ):
            raise ValueError("Outcome lacks both classes.")
    p, history, state = fit_transformer(
        arrays,
        values[:, indices],
        tr,
        va,
        weights,
        device,
        seed,
        epochs,
    )
    config = {
        "weights": list(weights),
        "outcomes": [OUTCOMES[j] for j in indices],
        "selected_epoch": int(
            np.argmin([r["validation_loss"] for r in history]) + 1
        ),
        "calibration": {},
    }
    tables = []
    for i, j in enumerate(indices):
        task = OUTCOMES[j]
        idx = va & np.isfinite(values[:, j])
        calibration = fit_calibration(values[idx, j], p[idx, i])
        threshold = select_threshold(
            values[idx, j], apply_calibration(p[idx, i], calibration)
        )
        config["calibration"][task] = {
            "parameters": calibration,
            "threshold": threshold,
        }
        for role in ("validation", "test"):
            m = frame.split.eq(role).to_numpy()
            raw = p[m, i]
            tables.append(
                records(
                    frame.loc[m],
                    name,
                    raw,
                    apply_calibration(raw, calibration),
                    threshold,
                    condition="same_event_tokens",
                    target_col=task,
                    task=task,
                )
            )
    return tables, [{"model": name, **r} for r in history], config, state


def combine_event_runs(runs, token_config, *, seed=71, epochs=18):
    tables, histories, configs, states = [], [], {}, {}
    for name, (predictions, history, config, state) in runs.items():
        tables.extend(predictions)
        histories.extend(history)
        configs[name], states[name] = config, state
    cfg = {
        **token_config,
        "seed": seed,
        "epochs": epochs,
        "width": 24,
        "heads": 4,
        "layers": 2,
        "models": configs,
        "selection": "Minimum validation masked loss; validation also calibrates each head.",
    }
    return (
        pd.concat(tables, ignore_index=True),
        pd.DataFrame(histories),
        cfg,
        states,
    )


def fit_multitask(frame, events, device="cpu", seed=71, epochs=18):
    arrays, token_config = prepare_tokens(frame, events)
    methods = (
        ("single_12h", [0], [1.0]),
        ("single_48h", [1], [1.0]),
        ("joint_equal", [0, 1], [1.0, 1.0]),
        ("joint_weighted", [0, 1], [2.0, 1.0]),
    )
    runs = {
        name: fit_event_candidate(
            frame,
            arrays,
            name,
            indices,
            weights,
            device=device,
            seed=seed,
            epochs=epochs,
        )
        for name, indices, weights in methods
    }
    return combine_event_runs(runs, token_config, seed=seed, epochs=epochs)
