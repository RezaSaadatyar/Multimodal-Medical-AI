# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Conditional estimation with explicit predictor/target separation and uncertainty."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from assay_data import SOURCE, KEY, donor_split, attach_split
from spatial_alignment import IMAGE, GENES, GROUP
from tissue_graphs import edges


# ================== 02. Conditional Decoder and Likelihood ===================

class ConditionalGaussian(nn.Module):

    def __init__(self, dim, targets, probabilistic=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        self.mean = nn.Linear(48, targets)
        self.scale = nn.Linear(48, targets)
        self.probabilistic = probabilistic

    def forward(self, x):
        z = self.net(x)
        return (self.mean(z), torch.nn.functional.softplus(self.scale(z)) + 0.05)

def gaussian_nll(mu, sigma, y):
    return (0.5 * ((y - mu) / sigma).square() + sigma.log()).mean()


# ======================== 03. Donor-level Calibration ========================

def group_conformal(y, mu, sigma, groups, alpha=0.2):
    """One maximum standardised residual per calibration donor (joint coverage)."""
    if not 0 < alpha < 1 or np.any(sigma <= 0) or (not np.isfinite(sigma).all()):
        raise ValueError('Invalid coverage or scale')
    g = np.asarray(groups)
    score = np.abs(y - mu) / sigma
    scores = np.sort([np.max(score[g == v]) for v in np.unique(g)])
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(scores[k - 1]) if k <= len(scores) else float('inf')


# ====================== 04. Target-free Spatial Inputs =======================

def neighbourhood_image(frame):
    """Spatial predictor uses ONLY image descriptors and coordinates."""
    x = frame[IMAGE].to_numpy()
    out = np.zeros_like(x)
    for _, ix in frame.groupby(GROUP, sort=False).indices.items():
        e = edges(frame.iloc[ix][['x_um', 'y_um']].to_numpy(), 76.0)
        a = np.eye(len(ix))
        a[e[0], e[1]] = 1
        out[ix] = a / a.sum(1, keepdims=True) @ x[ix]
    return np.c_[x, out]


# ===================== 05. Independent Paired Simulators =====================

def independent_pairs(task, donors=40, seed=45):
    # Distinct simulated IR and MSI channels, registered by construction.
    """Separate paired synthetic blood/tissue or spectral/RNA references."""
    rng = np.random.default_rng(seed)
    n = donors * 8
    group = np.repeat(np.arange(donors), 8)
    context = np.tile(np.arange(8) % 2, donors)
    latent = rng.normal(size=(donors, 4))[group] + rng.normal(0, 0.5, (n, 4))
    x = latent @ rng.normal(size=(4, 10)) + rng.normal(0, 0.3, (n, 10))
    y = latent @ rng.normal(size=(4, 6)) + context[:, None] * rng.normal(size=(1, 6)) + rng.normal(0, 0.5, (n, 6))
    if task == 'spectral_to_molecular':
        axis = np.linspace(1000, 1800, 10)
        x = np.abs(x) + 0.0004 * (axis - 1000)[None, :] * rng.normal(size=(n, 1))
        y = np.abs(y)
        input_names = [f'IR_{int(a)}_cm-1' for a in axis]
        target_names = [f'SIM_MSI_{100 + 10 * j}_mz' for j in range(6)]
        unit = 'simulated relative MSI intensity'
    elif task == 'blood_to_tissue':
        input_names = [f'blood_{j}' for j in range(10)] + ['tissue_context']
        x = np.c_[x, context]
        target_names = [f'SIM_TISSUE_G{j}' for j in range(6)]
        unit = 'simulated transformed expression'
    else:
        raise ValueError('Unknown separate task')
    rows = []
    for i, d in enumerate(group):
        rows.append(dict(zip(KEY, [SOURCE + ':' + task, f'd{d:03}', f'specimen_{d:03}', 'region_0', f'obs_{i % 8:02}'])))
    frame = pd.DataFrame(rows)
    frame['batch'] = np.array(['batch_' + str(d % 3) for d in group])
    frame['x_um'] = np.nan
    frame['y_um'] = np.nan
    frame['frame'] = 'unavailable'
    frame['coordinate_unit'] = 'unavailable'
    frame['provenance'] = 'simulated'
    split = donor_split(frame, seed)
    frame = attach_split(frame, split)
    return (frame, x, y, input_names, target_names, unit)


# ==================== 06. Train-fitted Conditional Models ====================

def _fit_net(x, y, s, probabilistic, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    model = ConditionalGaussian(x.shape[1], y.shape[1], probabilistic)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float('inf')
    state = None
    tr = np.flatnonzero(s == 'train')
    va = np.flatnonzero(s == 'validation')
    for _ in range(epochs):
        model.train()
        for ix in np.array_split(rng.permutation(tr), max(1, int(np.ceil(len(tr) / 96)))):
            mu, sd = model(xt[ix])
            loss = gaussian_nll(mu, sd, yt[ix]) if probabilistic else nn.functional.mse_loss(mu, yt[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            mu, sd = model(xt[va])
            score = float(gaussian_nll(mu, sd, yt[va]) if probabilistic else nn.functional.mse_loss(mu, yt[va]))
        if score < best:
            best = score
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        mu, sd = model(xt)
        return (mu.numpy(), sd.numpy() if probabilistic else None)


# ================= 07. Conditional Estimation and Provenance =================

def estimate(frame, x, y, input_names, target_names, unit, task, *, spatial=None, composition=False, epochs=20, seed=45):
    # Distances to image-only Train centroids; not measured cell fractions.
    # Threshold fixed using validation predictive scale, without Test labels.
    """No target column is accepted as input; fit only Train, select on Validation.

    The caller constructs predictor matrices before passing independent target
    arrays. The held-out targets enter scoring, never the inference call.
    """
    if set(input_names) & set(target_names) or len(input_names) != x.shape[1] or len(target_names) != y.shape[1] or (len(frame) != len(x)) or (len(x) != len(y)):
        raise ValueError('Predictor/target schema mismatch')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite eligible inputs and references required')
    if frame.groupby(['source', 'donor_id']).split.nunique().max() != 1:
        raise ValueError('Donor leakage')
    s = frame.split.to_numpy(str)
    tr = s == 'train'
    va = s == 'validation'
    cal = s == 'calibration'
    te = s == 'test'
    g = frame.donor_id.to_numpy(str)
    if not all((m.any() for m in [tr, va, cal, te])):
        raise ValueError('Four separate partition roles required')
    x = StandardScaler().fit(x[tr]).transform(x)
    sc = StandardScaler().fit(y[tr])
    ys = sc.transform(y)
    mean = np.repeat(ys[tr].mean(0, keepdims=True), len(x), axis=0)
    ridge = Ridge(alpha=10).fit(x[tr], ys[tr]).predict(x)
    mlp, _ = _fit_net(x, ys, s, False, epochs, seed)
    prob, sd = _fit_net(x, ys, s, True, epochs, seed + 1)
    models = {'training_mean': (mean, None), 'ridge': (ridge, None), 'MLP': (mlp, None), 'conditional_gaussian': (prob, sd)}
    if composition:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=3, n_init=10, random_state=seed).fit(x[tr])
        proxy = km.transform(x)
        proxy = StandardScaler().fit(proxy[tr]).transform(proxy)
        models['image_composition_proxy'] = (Ridge(alpha=10).fit(proxy[tr], ys[tr]).predict(proxy), None)
    if spatial is not None:
        sx = StandardScaler().fit(spatial[tr]).transform(spatial)
        p, ss = _fit_net(sx, ys, s, True, epochs, seed + 2)
        models['spatial_conditional'] = (p, ss)
    records = []
    for name, (p, scale) in models.items():
        if scale is None:
            scale = np.repeat(np.maximum(np.sqrt(np.mean((p[tr] - ys[tr]) ** 2, axis=0)), 0.05)[None, :], len(p), axis=0)
        q = group_conformal(ys[cal], p[cal], scale[cal], g[cal])
        mu = sc.inverse_transform(p)
        sd = scale * sc.scale_
        width = q * sd
        threshold = np.quantile(sd[va].mean(1), 0.9)
        abstain = sd.mean(1) > threshold
        for i in np.flatnonzero(va | te):
            for j, gene in enumerate(target_names):
                row = {k: frame.iloc[i][k] for k in KEY}
                row.update(task_id=task, split=s[i], batch=frame.iloc[i]['batch'], x_um=frame.iloc[i]['x_um'], y_um=frame.iloc[i]['y_um'], frame=frame.iloc[i]['frame'], coordinate_unit=frame.iloc[i]['coordinate_unit'], gene_id=gene, unit=unit, model=name, reference=float(y[i, j]), estimate=float(mu[i, j]), lower=float(mu[i, j] - width[i, j]) if np.isfinite(width[i, j]) else np.nan, upper=float(mu[i, j] + width[i, j]) if np.isfinite(width[i, j]) else np.nan, scale=float(sd[i, j]), abstain=bool(abstain[i]), reference_state='simulated', estimate_state='estimated_from_simulated', nominal_coverage=0.8, calibration_donors=int(len(np.unique(g[cal]))), model_version='1.0', source_release='1.0')
                records.append(row)
    return pd.DataFrame(records)

def image_task(frame, epochs=20):
    return estimate(frame, frame[IMAGE].to_numpy(), frame[GENES].to_numpy(), IMAGE, GENES, 'log1p library-normalised simulated RNA', 'image_to_expression', spatial=neighbourhood_image(frame), composition=True, epochs=epochs)
