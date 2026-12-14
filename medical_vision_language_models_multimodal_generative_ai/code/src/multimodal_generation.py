# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Structured report conditioning and qualified image fidelity exchange."""

import json

import numpy as np
import torch
from vlm_architectures import BOS, EOS, REPORT, LP, LA, RP, RA


def report_tensors(rows, images, device):
    x = torch.tensor(images[rows.index.to_numpy()], device=device)
    l = torch.tensor(rows.left.to_numpy(), device=device)
    r = torch.tensor(rows.right.to_numpy(), device=device)
    ids = torch.stack(
        [
            torch.full_like(l, BOS),
            torch.full_like(l, REPORT),
            torch.where(l.bool(), LP, LA),
            torch.where(r.bool(), RP, RA),
            torch.full_like(l, EOS),
        ],
        1,
    )
    labels = ids.clone()
    labels[:, :2] = -100
    return x, ids, labels


def report_reference(row):
    return [
        {
            "region": side,
            "finding": "bright_region",
            "status": "present" if int(row[side]) else "absent",
            "time": "current",
            "value": None,
            "unit": None,
        }
        for side in ("left", "right")
    ]


def parse_report_tokens(ids):
    values = {
        LP: ("left", "present"),
        LA: ("left", "absent"),
        RP: ("right", "present"),
        RA: ("right", "absent"),
    }
    claims = []
    ended = False
    for token in map(int, ids):
        if token == EOS:
            ended = True
            break
        if token not in values:
            return "invalid", claims
        region, status = values[token]
        claims.append(
            dict(
                region=region,
                finding="bright_region",
                status=status,
                time="current",
                value=None,
                unit=None,
            )
        )
    if not claims:
        return "empty", []
    return ("valid" if ended else "invalid"), claims


def parse_report_json(raw):
    """Validate both required regions without silently discarding duplicate keys."""
    if not raw.strip():
        return "empty", []

    def fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON field.")
        return result

    try:
        values = json.loads(raw, object_pairs_hook=fields)
    except ValueError:
        return "invalid", []
    if (
        not isinstance(values, dict)
        or set(values) != {"left", "right"}
        or not all(value in ("present", "absent") for value in values.values())
    ):
        return "invalid", []
    claims = [
        dict(
            region=region,
            finding="bright_region",
            status=value,
            time="current",
            value=None,
            unit=None,
        )
        for region, value in values.items()
    ]
    return "valid", claims


def fidelity(generated, reference, data_range=1.0):
    """Paired reference MAE/MSE/PSNR; exact matches have infinite PSNR."""
    p = np.asarray(generated, float)
    r = np.asarray(reference, float)
    if (
        p.shape != r.shape
        or p.size == 0
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or data_range <= 0
        or min(p.min(), r.min()) < 0
        or max(p.max(), r.max()) > data_range
    ):
        raise ValueError("Incompatible image pair or range")
    mse = float(np.mean((p - r) ** 2))
    mae = float(np.mean(abs(p - r)))
    return dict(
        mae=mae, mse=mse, psnr=float(10 * np.log10(data_range**2 / mse)) if mse else np.inf
    )


def mip07_exchange(manifest, generated, reference, generated_ids, reference_ids):
    """Versioned consumer; requires genuine paired targets for clinical claims."""
    required = {
        "pair_id",
        "source",
        "release",
        "split",
        "condition_id",
        "frame",
        "status",
        "method",
        "data_range",
    }
    if not required.issubset(manifest) or manifest.pair_id.duplicated().any():
        raise ValueError("Invalid exchange manifest")
    if list(manifest.pair_id) != list(generated_ids) or list(generated_ids) != list(
        reference_ids
    ):
        raise ValueError("Paired IDs or order differ")
    if (
        len(generated) != len(manifest)
        or len(reference) != len(manifest)
        or not manifest.status.isin(["synthetic", "estimated"]).all()
    ):
        raise ValueError("Generated data cannot be observed")
    return [
        dict(
            pair_id=r.pair_id,
            method=r.method,
            status=r.status,
            **fidelity(p, q, r.data_range),
        )
        for r, p, q in zip(manifest.itertuples(), generated, reference)
    ]
