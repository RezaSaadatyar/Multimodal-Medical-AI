# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared synthetic-study data contracts and current-output utilities."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


# ===================== 01. Reproducible Task Partitions ======================
SCHEMA_VERSION = "mmai11-synthetic-v1"
PARTITIONS = ("train", "validation", "test")


def rng_for(seed, partition, stream=0):
    """Separate generators; the test stream is never used in development."""
    if partition not in PARTITIONS:
        raise ValueError("Unknown partition")
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), PARTITIONS.index(partition), stream])
    )


def group_id(partition, i):
    if partition not in PARTITIONS or i < 0:
        raise ValueError("Invalid group")
    return f"{partition}-group-{i:04d}"


def require_partition(frame, partition):
    if partition not in PARTITIONS or frame.empty:
        raise ValueError("Empty or unknown partition")
    if not frame["split"].eq(partition).all():
        raise ValueError("Mixed or incorrect partition")
    if not frame["group_id"].str.startswith(partition + "-").all():
        raise ValueError("Incompatible group identity")


# ======================== 02. Current Output Storage =========================
def _replace(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=path.suffix, delete=False
    ) as temp:
        name = Path(temp.name)
    try:
        write(name)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def save_table(path, frame):
    _replace(path, lambda p: frame.to_csv(p, index=False))


def save_json(path, data):
    _replace(path, lambda p: p.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def save_jsonl(path, records):
    _replace(path, lambda p: p.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records),
        encoding="utf-8"
    ))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_arrays(path, arrays):
    _replace(path, lambda p: np.savez_compressed(p, **arrays))


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


# ========================= 03. Evaluation Utilities ==========================
def assert_matched(frame, methods, key="task_id"):
    """Every named method must have exactly one row per task."""
    if frame.empty or frame.duplicated([key, "method"]).any():
        raise ValueError("Missing or duplicate task-method rows")
    expected = set(methods)
    if set(frame.method) != expected:
        raise ValueError("Unexpected method")
    for _, group in frame.groupby(key):
        if set(group.method) != expected:
            raise ValueError("Unmatched policy comparison")


def summarise(frame, metrics, by=("method",)):
    return frame.groupby(list(by), dropna=False).agg(
        tasks=("task_id", "size"),
        groups=("group_id", "nunique"),
        **{metric: (metric, "mean") for metric in metrics}
    ).reset_index()


def paired_group_ci(frame, metric, baseline, draws=500, seed=71):
    """Paired group bootstrap of mean group differences; no row pseudo-replication."""
    if draws < 1:
        raise ValueError("Positive draw count required")
    wide = frame.pivot(index=["group_id", "task_id"], columns="method", values=metric)
    if baseline not in wide or wide.isna().any().any():
        raise ValueError("Incomplete or undefined paired outcome")
    random = np.random.default_rng(seed)
    rows = []
    for method in wide:
        differences = (wide[method] - wide[baseline]).groupby(level=0).mean().to_numpy()
        n = len(differences)
        sample = differences[random.integers(0, n, size=(draws, n))].mean(axis=1)
        rows.append(dict(method=method, baseline=baseline, metric=metric, groups=n,
                         difference=float(differences.mean()),
                         lower=float(np.quantile(sample, .025)),
                         upper=float(np.quantile(sample, .975))))
    return pd.DataFrame(rows)
