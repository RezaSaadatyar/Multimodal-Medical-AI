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
    if not frame["group_id"].str.startswith(partition + "-", na=False).all():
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
    _replace(
        path,
        lambda p: p.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        ),
    )


def save_jsonl(path, records):
    _replace(
        path,
        lambda p: p.write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in records), encoding="utf-8"
        ),
    )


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
def assert_matched(frame, methods, key="task_id", *, tasks=None):
    """Check method coverage and shared identities against the task manifest."""
    if frame.empty or frame[[key, "method", "group_id", "split"]].isna().any().any():
        raise ValueError("Missing task, group, split or method identity")
    if frame.duplicated([key, "method"]).any():
        raise ValueError("Duplicate task-method rows")
    expected = set(methods)
    if set(frame.method) != expected:
        raise ValueError("Unexpected method")
    if not frame.groupby(key).size().eq(len(expected)).all():
        raise ValueError("Unmatched policy comparison")
    fields = ["group_id", "split", "fault", "reference", "horizon", "budget"]
    shared = [field for field in fields if field in frame]
    if frame.groupby(key)[shared].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Task identity or reference differs across policies")
    if tasks is not None:
        columns = [key, "group_id", "split"]
        want = {tuple(task[column] for column in columns) for task in tasks}
        actual = set(frame[columns].itertuples(index=False, name=None))
        if actual != want:
            raise ValueError("Evaluation differs from the declared task manifest")


def summarise(frame, metrics, by=("method",)):
    return (
        frame.groupby(list(by), dropna=False)
        .agg(
            tasks=("task_id", "size"),
            groups=("group_id", "nunique"),
            **{metric: (metric, "mean") for metric in metrics},
        )
        .reset_index()
    )


def paired_group_ci(frame, metric, baseline, draws=500, seed=71):
    """Paired group bootstrap of mean group differences; no row pseudo-replication."""
    if draws < 1:
        raise ValueError("Positive draw count required")
    assert_matched(frame, frame.method.unique())
    wide = frame.pivot(index=["group_id", "task_id"], columns="method", values=metric)
    if baseline not in wide or wide.isna().any().any():
        raise ValueError("Incomplete or undefined paired outcome")
    random = np.random.default_rng(seed)
    rows = []
    for method in wide:
        differences = (wide[method] - wide[baseline]).groupby(level=0).mean().to_numpy()
        n = len(differences)
        if n < 2:
            raise ValueError("At least two independent groups are required")
        sample = differences[random.integers(0, n, size=(draws, n))].mean(axis=1)
        rows.append(
            dict(
                method=method,
                baseline=baseline,
                metric=metric,
                groups=n,
                difference=float(differences.mean()),
                lower=float(np.quantile(sample, 0.025)),
                upper=float(np.quantile(sample, 0.975)),
            )
        )
    return pd.DataFrame(rows)
