# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Known-function attribution, intervention controls and constrained recourse."""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import torch


# ============================== 01. Known logit ==============================
def known_logit(x):
    """Six feature columns; x4 is a shortcut, x5 is an irrelevant feature."""
    return 1.2*x[..., 0] - .8*x[..., 1] + .7*x[..., 2]*x[..., 3] + 1.4*x[..., 4]


# ========================= 02. Integrated gradients ==========================
def integrated_gradients(model, x, baseline, steps=64):
    """Trapezoidal path integration for scalar logits; shape [N,D]."""
    x = torch.as_tensor(x, dtype=torch.float32)
    b = torch.as_tensor(baseline, dtype=torch.float32).expand_as(x)
    if x.ndim != 2 or steps < 2:
        raise ValueError("Expected a feature matrix and at least two steps")
    total = torch.zeros_like(x)
    for i, a in enumerate(torch.linspace(0, 1, steps+1)):
        z = (b+a*(x-b)).detach().requires_grad_(True)
        grad, = torch.autograd.grad(model(z).sum(), z)
        total += grad * (.5 if i in (0, steps) else 1.)
    return ((x-b)*total/steps).detach().numpy()


# ========================== 03. Exact baseline shap ==========================
def exact_baseline_shap(model, x, baseline):
    """Exact Shapley values for the fixed-baseline game, not conditional SHAP."""
    x = np.asarray(x, dtype=np.float32)
    b = np.broadcast_to(baseline, x.shape).astype(np.float32)
    if x.ndim != 2 or x.shape[1] > 10:
        raise ValueError("Exact enumeration restricted to small feature spaces")
    d = x.shape[1]
    result = np.zeros_like(x)
    for j in range(d):
        other = [i for i in range(d) if i != j]
        for k in range(d):
            weight = factorial(k)*factorial(d-k-1)/factorial(d)
            for indices in combinations(other, k):
                z = b.copy()
                z[:, indices] = x[:, indices]
                z1 = z.copy()
                z1[:, j] = x[:, j]
                with torch.no_grad():
                    difference = model(torch.from_numpy(z1))-model(torch.from_numpy(z))
                result[:, j] += weight*difference.numpy()
    return result


# ======================= 04. Deletion and sufficiency ========================
def deletion_and_sufficiency(model, x, attr, baseline, k=2):
    """Absolute-logit changes for top-|attribution| deletion and retention."""
    x = np.asarray(x, dtype=np.float32)
    b = np.broadcast_to(baseline, x.shape).astype(np.float32)
    if attr.shape != x.shape or not 1 <= k <= x.shape[1]:
        raise ValueError("Invalid attribution shape or top-k")
    top = np.argsort(-np.abs(attr), axis=1)[:, :k]
    delete, retain = x.copy(), b.copy()
    np.put_along_axis(delete, top, np.take_along_axis(b, top, axis=1), axis=1)
    np.put_along_axis(retain, top, np.take_along_axis(x, top, axis=1), axis=1)
    with torch.no_grad():
        original = model(torch.from_numpy(x)).numpy()
        d = model(torch.from_numpy(delete)).numpy()
        r = model(torch.from_numpy(retain)).numpy()
    return np.abs(original-d), np.abs(original-r)


# ====================== 05. Constrained counterfactual =======================
def constrained_counterfactual(model, x, mutable=(0, 1), radius=2., grid=21):
    """Find nearest valid candidate in a finite two-feature grid.

    Other features are unchanged. This is model recourse, not causal action.
    Failed cases remain in the denominator.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected one finite feature vector")
    if len(mutable) != 2 or len(set(mutable)) != 2 or any(
        not isinstance(index, (int, np.integer)) or not 0 <= index < len(x)
        for index in mutable
    ):
        raise ValueError("Expected two distinct feature indices")
    if not np.isfinite(radius) or radius <= 0 or grid < 2:
        raise ValueError("Expected a positive radius and at least two grid points")
    delta = np.linspace(-radius, radius, grid)
    mesh = np.array(np.meshgrid(delta, delta)).reshape(2, -1).T
    candidates = np.tile(x, (len(mesh), 1))
    candidates[:, list(mutable)] += mesh
    eligible = (np.abs(candidates[:, list(mutable)]) <= 3).all(axis=1)
    with torch.no_grad():
        old = float(model(torch.from_numpy(x[None]))[0])
        new = model(torch.from_numpy(candidates)).numpy()
    valid = eligible & ((new >= 0) != (old >= 0))
    if not valid.any():
        return None, np.nan
    distance = np.linalg.norm(candidates-x, axis=1)
    idx = np.argmin(np.where(valid, distance, np.inf))
    return candidates[idx], float(distance[idx])

