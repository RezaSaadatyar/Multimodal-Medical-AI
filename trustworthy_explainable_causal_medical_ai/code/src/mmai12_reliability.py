# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Calibration, small probabilistic neural models and uncertainty measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from torch import nn

from mmai12_common import validate_binary


# ============================== 01. Reliability ==============================
def reliability(y, p, bins=10):
    """Fixed equal-width bins, including p=1 in the final bin."""
    y, p = validate_binary(y, p)
    if bins < 2:
        raise ValueError("At least two bins")
    idx = np.minimum((p*bins).astype(int), bins-1)
    rows = []
    for k in range(bins):
        m = idx == k
        rows.append((k, int(m.sum()), p[m].mean() if m.any() else np.nan,
                     y[m].mean() if m.any() else np.nan))
    table = pd.DataFrame(rows, columns=["bin", "n", "mean_p", "frequency"])
    ece = (table.n * (table.mean_p-table.frequency).abs()).sum()/len(y)
    return table, float(ece)


# ============================ 02. Temperature fit ============================
def temperature_fit(y, p):
    """Fit scalar positive temperature on a dedicated development partition."""
    y, p = validate_binary(y, p)
    z = logit(np.clip(p, 1e-6, 1-1e-6))
    if len(np.unique(y)) != 2:
        raise ValueError("Calibration requires both classes")
    result = minimize_scalar(
        lambda log_t: log_loss(y, expit(z/np.exp(log_t)), labels=[0, 1]),
        bounds=(-3., 3.), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimisation failed")
    return float(np.exp(result.x))


# =========================== 03. Apply temperature ===========================
def apply_temperature(p, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return expit(logit(np.clip(p, 1e-6, 1-1e-6))/temperature)


# =============================== 04. SmallNet ================================
class SmallNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(d, 24), nn.ReLU(),
                                    nn.Dropout(.2), nn.Linear(24, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


# ============================== 05. Fit member ===============================
def fit_member(x, y, seed, epochs=45):
    """CPU teaching member; fixed epoch budget, no Test selection."""
    torch.manual_seed(seed)
    model = SmallNet(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
    return model.eval()


# ============================ 06. Predict member =============================
def predict_member(model, x, stochastic=False):
    """Only dropout layers are enabled for stochastic inference."""
    modes = [(layer, layer.training) for layer in model.modules()]
    try:
        model.eval()
        if stochastic:
            for layer, _ in modes:
                if isinstance(layer, nn.Dropout):
                    layer.train()
        with torch.no_grad():
            return torch.sigmoid(model(torch.as_tensor(x, dtype=torch.float32))).numpy()
    finally:
        for layer, training in modes:
            layer.training = training


# ============================== 07. Uncertainty ==============================
def uncertainty(samples):
    """Bernoulli predictive entropy and mutual-information proxy, in nats."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or not samples.size or not np.isfinite(samples).all() or (
        (samples < 0) | (samples > 1)).any():
        raise ValueError("Expected member-by-record probabilities")
    def entropy(p):
        p = np.clip(p, 1e-9, 1-1e-9)
        return -p*np.log(p)-(1-p)*np.log1p(-p)
    mean = samples.mean(axis=0)
    expected = entropy(samples).mean(axis=0)
    return mean, entropy(mean), expected, np.maximum(0, entropy(mean)-expected)

