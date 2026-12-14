# ==================== Presented by: Reza Saadatyar (2026) ====================
"""JEPA-inspired latent forecasting, with training-only target encoder."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from longitudinal_data import HORIZONS
from temporal_models import forecast_population, forecast_rows, perform_stress


# =============================== 01. Worldmodel ==============================
class WorldModel(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.context = nn.GRU(9, width, batch_first=True)
        self.online_target = nn.Sequential(
            nn.Linear(1, width), nn.Tanh(), nn.Linear(width, width)
        )
        self.target = copy.deepcopy(self.online_target).requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(width + 1, width), nn.GELU(), nn.Linear(width, width)
        )
        self.readout = nn.Linear(width, 1)
        self.target_readout = nn.Linear(width, 1)

    def forward(self, x, m, dt):
        _, h = self.context(
            torch.cat(
                [torch.where(m, x, torch.zeros_like(x)), m.float(), dt], -1
            )
        )
        h = h[-1]
        horizon = torch.tensor(HORIZONS, device=x.device, dtype=x.dtype) / 6
        z = self.predictor(
            torch.cat(
                [
                    h[:, None].expand(-1, 3, -1),
                    horizon[None, :, None].expand(len(x), -1, -1),
                ],
                -1,
            )
        )
        return z, self.readout(z).squeeze(-1)

    @torch.no_grad()
    def update_ema(self, rate=0.98):
        for t, o in zip(
            self.target.parameters(), self.online_target.parameters()
        ):
            t.mul_(rate).add_(o, alpha=1 - rate)

    def objective(self, x, m, dt, y, valid, anti=0.2):
        z, p = self(x, m, dt)
        if not valid.any():
            raise ValueError('No eligible target tokens.')
        with torch.no_grad():
            target = self.target(y[valid].unsqueeze(-1))
        online = self.online_target(y[valid].unsqueeze(-1))
        decoded = self.target_readout(online).squeeze(-1)
        zz = z[valid]
        centered = zz - zz.mean(0)
        var = (centered.square().mean(0) + 1e-4).sqrt()
        cov = centered.T @ centered / max(len(zz) - 1, 1)
        off = cov - torch.diag(torch.diagonal(cov))
        reg = torch.relu(0.5 - var).mean() + 0.05 * off.square().mean()
        return (
            (zz - target).square().mean()
            + (p[valid] - y[valid]).square().mean()
            + 0.5 * (decoded - y[valid]).square().mean()
            + anti * reg
        )


# ============================== 02. Diagnostics ==============================
def diagnostics(z):
    z = np.asarray(z)
    c = z - z.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    p = s * s
    p = p / p.sum() if p.sum() > 1e-12 else np.zeros_like(p)
    return dict(
        mean_std=float(z.std(0).mean()),
        effective_rank=(
            float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
            if p.any()
            else 0.0
        ),
    )


# ============================ 03. World Experiment ===========================
def fit_world_candidate(
    manifest, a, population, name, regularisation, *, epochs=30, seed=57
):
    """Fit one latent model, then use only context and horizon during inference."""
    tr, x, mean, sd, stress_sets = population
    va = manifest.split.eq("validation").to_numpy()
    inputs = tuple(torch.as_tensor(v) for v in (x, a["mask"], a["delta"]))
    y, valid = a["y"], a["target_mask"]
    ty, tm = torch.as_tensor(np.nan_to_num(y)), torch.as_tensor(valid)
    torch.manual_seed(seed)
    model = WorldModel()
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.004
    )
    best, state = float("inf"), None
    for _ in range(epochs):
        model.train()
        loss = model.objective(
            *(v[tr] for v in inputs), ty[tr], tm[tr], regularisation
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.update_ema()
        model.eval()
        with torch.no_grad():
            _, prediction = model(*(v[va] for v in inputs))
            score = float(
                (prediction[tm[va]] - ty[va][tm[va]]).square().mean()
            )
        if score < best:
            best, state = score, copy.deepcopy(model.state_dict())
    if state is None:
        raise RuntimeError("No finite validation model.")
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        latent, point = (v.numpy() for v in model(*inputs))
    summary = []
    for split in manifest.split.unique():
        idx = manifest.split.eq(split).to_numpy()
        summary.append(
            dict(
                model=name,
                split=split,
                **diagnostics(latent[idx].reshape(-1, latent.shape[-1])),
            )
        )

    def predict(x, mask, elapsed):
        with torch.no_grad():
            _, values = model(
                *(torch.as_tensor(v) for v in (x, mask, elapsed))
            )
        return values.numpy()

    stress = perform_stress(stress_sets, name, mean, sd, predict)
    return forecast_rows(manifest, name, y, point), summary, best, stress


def collect_world_runs(runs, *, epochs=30, seed=57):
    frames, summary, scores, stress_frames = [], [], {}, []
    for name, (forecast, diagnostics_rows, score, stress) in runs.items():
        frames.append(forecast)
        summary.extend(diagnostics_rows)
        scores[f"{name}_validation_mse"] = score
        stress_frames.append(stress)
    config = dict(seed=seed, epochs=epochs, ema=0.98, **scores)
    columns = [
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
        pd.concat(frames, ignore_index=True),
        pd.DataFrame(summary),
        config,
        pd.concat(stress_frames, ignore_index=True)[columns],
    )


def world_experiment(manifest, a, epochs=30, seed=57):
    population = forecast_population(manifest, a)
    runs = {
        name: fit_world_candidate(
            manifest,
            a,
            population,
            name,
            anti,
            epochs=epochs,
            seed=seed,
        )
        for name, anti in (
            ("jepa_inspired", 0.2),
            ("without_latent_regulariser", 0.0),
        )
    }
    return collect_world_runs(runs, epochs=epochs, seed=seed)
