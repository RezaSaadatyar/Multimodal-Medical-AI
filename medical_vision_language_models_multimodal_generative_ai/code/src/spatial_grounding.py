# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Native-space synthetic volumetric grounding and measurement contracts."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def check_affine(a):
    a = np.asarray(a, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
        or abs(np.linalg.det(a[:3, :3])) < 1e-10
    ):
        raise ValueError("Invalid index-to-world affine")
    return a


def world(index, a):
    """Index convention (d,h,w); affine columns map those axes to world mm."""
    a = check_affine(a)
    p = np.asarray(index, dtype=float)
    if p.shape[-1] != 3 or not np.isfinite(p).all():
        raise ValueError("Invalid point")
    return p @ a[:3, :3].T + a[:3, 3]


def voxel(point, a):
    return world(point, np.linalg.inv(check_affine(a)))


def volume_ml(mask, a):
    m = np.asarray(mask)
    if m.ndim != 3 or not np.isin(m, [0, 1]).all():
        raise ValueError("Expected 3D binary mask")
    return float(m.sum() * abs(np.linalg.det(check_affine(a)[:3, :3])) / 1000)


def physical_error(p, q, a):
    return np.linalg.norm(world(p, a) - world(q, a), axis=-1)


def overlap(p, q):
    p = np.asarray(p, bool)
    q = np.asarray(q, bool)
    if p.shape != q.shape:
        raise ValueError("Mask grid mismatch")
    i = (p & q).sum()
    u = (p | q).sum()
    s = p.sum() + q.sum()
    return (float(2 * i / s) if s else np.nan, float(i / u) if u else np.nan)


def volumes(n=120, seed=43, shape=(12, 20, 20)):
    """Two different intensity-coded regions, random locations, independent masks."""
    rng = np.random.default_rng(seed)
    g = np.indices(shape)
    rows = []
    xs = []
    masks = []
    affines = []
    for i in range(n):
        centres = [
            np.array([rng.integers(3, 9), rng.integers(5, 15), rng.integers(4, 8)]),
            np.array([rng.integers(3, 9), rng.integers(5, 15), rng.integers(12, 16)]),
        ]
        if i % 2:
            centres = centres[::-1]
        radius = rng.uniform(2, 3, size=2)
        m = np.stack(
            [
                ((g - c[:, None, None, None]) ** 2).sum(0) <= r * r
                for c, r in zip(centres, radius)
            ]
        )
        x = np.clip(rng.normal(0.03, 0.015, shape) + 0.4 * m[0] + 0.8 * m[1], 0, 1)
        a = np.diag([rng.uniform(2, 3), 1.0, 1.0, 1.0])
        a[:3, 3] = [10, -20, 5]
        xs.append(x[None])
        masks.append(m)
        affines.append(a)
        rows.append(
            dict(
                volume_id=f"phantom-{i}",
                group_id=f"phantom-{i}",
                source="synthetic",
                release="volume-v1",
                frame="synthetic_mm",
                body_size=float(rng.uniform(1, 2)),
            )
        )
    return (
        pd.DataFrame(rows),
        np.asarray(xs, np.float32),
        np.asarray(masks),
        np.asarray(affines),
    )


class Grounder(nn.Module):
    """Question-conditioned mask score; slice pooling loses depth detail."""

    def __init__(self, mode="3d"):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1), nn.GELU(), nn.Conv3d(8, 8, 3, padding=1)
        )
        self.slice_encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 8, 3, padding=1)
        )
        self.query = nn.Embedding(2, 8)
        self.head = nn.Conv3d(11, 1, 1)

    def forward(self, x, q, coords):
        if coords.shape != (len(x), 3, *x.shape[-3:]):
            raise ValueError("Physical coordinate shape mismatch")
        query = self.query(q)[:, :, None, None, None]
        if self.mode == "text":
            f = query.expand(-1, -1, *x.shape[-3:])
            return self.head(torch.cat([f, coords], 1))[:, 0]
        if self.mode == "3d":
            f = self.encoder(x)
        elif self.mode == "2d":
            b, c, d, h, w = x.shape
            f = (
                self.slice_encoder(x.transpose(1, 2).reshape(b * d, c, h, w))
                .reshape(b, d, 8, h, w)
                .mean(1)[:, :, None]
                .expand(-1, -1, d, -1, -1)
            )
        else:
            raise ValueError("Unknown mode")
        f = f * query
        return self.head(torch.cat([f, coords], 1))[:, 0]


def coordinate_grid(shape, affines):
    p = np.moveaxis(np.indices(shape), 0, -1)
    return np.stack([np.moveaxis(world(p, a), -1, 0) / 100 for a in affines]).astype(
        np.float32
    )


def measurement_exchange(table, expected, *, regions=None, frame=None):
    """Consume explicitly identified specialist measurements, not inferred truth."""
    expected_ids = set(expected)
    keys = ["volume_id", "region_id", "frame", "unit", "source", "release", "status"]
    if not set(keys + ["value"]).issubset(table):
        raise ValueError("Missing measurement fields")
    if (
        table.duplicated(["volume_id", "region_id"]).any()
        or set(table.volume_id) != expected_ids
    ):
        raise ValueError("Volume identity mismatch")
    if (
        not table.unit.eq("mL").all()
        or not table.status.isin(["observed", "estimated", "synthetic"]).all()
        or not np.isfinite(table.value).all()
        or (table.value < 0).any()
    ):
        raise ValueError("Invalid measurement")
    if regions is not None:
        region_ids = set(regions)
        expected_pairs = {
            (volume, region) for volume in expected_ids for region in region_ids
        }
        if (
            set(table[["volume_id", "region_id"]].itertuples(index=False, name=None))
            != expected_pairs
        ):
            raise ValueError("Measurement region roster differs from the reference.")
    if frame is not None and not table.frame.eq(frame).all():
        raise ValueError("Measurement coordinate frame differs from the reference.")
    return table.copy()


def allometry_demo(seed=42, n=120):
    """Independent controlled scaling relation; no human biological inference."""
    rng = np.random.default_rng(seed)
    size = rng.uniform(1, 4, n)
    vol = 2 * size**0.8 * np.exp(rng.normal(0, 0.08, n))
    idx = rng.permutation(n)
    tr, te = idx[: int(0.7 * n)], idx[int(0.7 * n) :]
    coef = np.polyfit(np.log(size[tr]), np.log(vol[tr]), 1)
    predicted = np.exp(coef[1] + coef[0] * np.log(size[te]))
    ratio = np.mean(vol[tr] / size[tr]) * size[te]
    return pd.DataFrame(
        {
            "body_size": size[te],
            "reference_ml": vol[te],
            "power_model_ml": predicted,
            "ratio_baseline_ml": ratio,
        }
    ), coef


# ====================== 02. Fit and Evaluate One Grounding Model =====================
def grounding_tensors(images, coords, masks, indices, queries, device):
    """Use the same native-grid row and query for image, reference and coordinates."""
    x = torch.as_tensor(images[indices], device=device)
    q = torch.as_tensor(queries, device=device)
    c = torch.as_tensor(coords[indices], device=device)
    m = torch.as_tensor(masks[indices, queries], dtype=torch.float32, device=device)
    return x, q, c, m


def grounding_loss(logits, mask):
    p, r = logits.sigmoid().flatten(1), mask.flatten(1)
    soft_dice = (2 * (p * r).sum(1) + 1) / (p.sum(1) + r.sum(1) + 1)
    return F.binary_cross_entropy_with_logits(logits, mask) + 1 - soft_dice.mean()


def fit_grounder(
    model, images, coords, masks, train, validation, device, *, epochs, learning_rate, seed
):
    """Fit one spatial branch and reload its best Validation loss weights."""
    if (
        epochs < 1
        or not len(train)
        or not len(validation)
        or np.intersect1d(train, validation).size
    ):
        raise ValueError(
            "Require nonempty disjoint Train/Validation volumes and a fit schedule."
        )
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    indices, queries = np.repeat(train, 2), np.tile([0, 1], len(train))
    history, best_loss, state = [], float("inf"), None

    def batch_loss(rows, query_ids):
        x, q, c, m = grounding_tensors(images, coords, masks, rows, query_ids, device)
        return grounding_loss(model(x, q, c), m)

    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in np.array_split(rng.permutation(len(indices)), max(1, len(indices) // 8)):
            optimiser.zero_grad()
            loss = batch_loss(indices[batch], queries[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite grounding training loss.")
            loss.backward()
            optimiser.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            validation_losses = [
                batch_loss(batch, np.full(len(batch), region)).item()
                for region in (0, 1)
                for batch in np.array_split(validation, min(4, len(validation)))
            ]
        value = float(np.mean(validation_losses))
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite grounding Validation loss.")
        history.append(
            dict(
                model=model.mode,
                epoch=epoch + 1,
                train_loss=np.mean(losses),
                validation_loss=value,
            )
        )
        if value < best_loss:
            best_loss = value
            state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    model.load_state_dict(state)
    return model.eval(), pd.DataFrame(history)
