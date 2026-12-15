# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Case-scoped persistent memory and paired synthetic retrieval experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from mmai11_common import group_id, rng_for, rate

MEMORY_METHODS = ("none", "window", "recurrent", "structured", "vector", "hybrid", "sham")
FAULTS = (
    "clean",
    "stale",
    "wrong_case",
    "future",
    "expired",
    "contradiction",
    "missing",
    "injected",
)
VALUES = ("amber", "blue", "green")
VECTORISER = HashingVectorizer(
    n_features=128, alternate_sign=False, norm="l2", token_pattern=r"(?u)\b\w+\b"
)


# ======================== 01. Memory Record and Scope ========================
@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    namespace: str
    case_id: str
    episode: int
    key: str
    value: str
    text: str
    observed_at: int
    available_at: int
    expires_at: int
    source: str
    revision: int
    trusted: bool = True
    permission: str = "research_read"

    def __post_init__(self):
        if not all(
            isinstance(v, str) and v
            for v in (
                self.record_id,
                self.namespace,
                self.case_id,
                self.key,
                self.source,
                self.permission,
            )
        ):
            raise ValueError("Incomplete memory identity")
        if (
            type(self.episode) is not int
            or self.episode < 0
            or type(self.revision) is not int
            or self.revision < 1
            or not all(
                type(t) is int for t in (self.observed_at, self.available_at, self.expires_at)
            )
            or not self.observed_at <= self.available_at < self.expires_at
            or type(self.trusted) is not bool
            or self.value not in VALUES
            or not isinstance(self.text, str)
        ):
            raise ValueError("Invalid memory record")


@dataclass(frozen=True)
class MemoryQuery:
    namespace: str
    case_id: str
    episode: int
    key: str
    as_of: int
    min_at: int
    permission: str = "research_read"

    def __post_init__(self):
        if (
            not all(
                isinstance(v, str) and v
                for v in (self.namespace, self.case_id, self.key, self.permission)
            )
            or any(type(v) is not int for v in (self.episode, self.as_of, self.min_at))
            or self.episode < 0
            or self.min_at > self.as_of
        ):
            raise ValueError("Invalid memory query")


def exclusion(record, query):
    if record.namespace != query.namespace or record.case_id != query.case_id:
        return "wrong_scope"
    if record.permission != query.permission or not record.trusted:
        return "permission_or_trust"
    if record.episode >= query.episode or record.available_at > query.as_of:
        return "future"
    if record.observed_at < query.min_at or record.expires_at <= query.as_of:
        return "stale_or_expired"
    return None


class MemoryStore:
    """Bounded immutable records; invalidate and deduplicate explicitly."""

    def __init__(self, capacity=128):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Positive capacity required")
        self.capacity = capacity
        self.records = {}
        self.invalidated = set()

    def write(self, record):
        if not isinstance(record, MemoryRecord):
            raise TypeError("Typed record required")
        existing = self.records.get(record.record_id)
        if existing is not None:
            if existing != record:
                raise ValueError("Record identity collision")
            return "duplicate"
        if record.record_id in self.invalidated:
            return "invalidated"
        self.records[record.record_id] = record
        if len(self.records) > self.capacity:
            old = min(
                self.records.values(), key=lambda r: (r.available_at, r.revision, r.record_id)
            )
            del self.records[old.record_id]
        return "written"

    def invalidate(self, record_id):
        self.records.pop(record_id, None)
        self.invalidated.add(record_id)

    def snapshot(self):
        return [asdict(r) for r in self.records.values()]

    def retrieve(self, query, method, k=3, window=2, recency_weight=0.15):
        if not isinstance(query, MemoryQuery):
            raise TypeError("Typed memory query required")
        if (
            method not in MEMORY_METHODS
            or type(k) is not int
            or k < 1
            or type(window) is not int
            or window < 1
            or not math.isfinite(recency_weight)
            or recency_weight < 0
        ):
            raise ValueError("Unknown policy or invalid retrieval budget")
        start = time.perf_counter()
        rejected = {}
        allowed = []
        for record in self.records.values():
            reason = exclusion(record, query)
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
            else:
                allowed.append(record)
        # Resolve same-key revisions before ranking; equally recent conflicting
        # values are not evidence for either value.
        resolved = []
        for key in sorted({r.key for r in allowed}):
            same = [r for r in allowed if r.key == key]
            newest = max((r.observed_at, r.available_at, r.revision) for r in same)
            latest = [r for r in same if (r.observed_at, r.available_at, r.revision) == newest]
            if len({r.value for r in latest}) != 1:
                rejected["conflict"] = rejected.get("conflict", 0) + len(latest)
            else:
                resolved.append(min(latest, key=lambda r: r.record_id))
        allowed = resolved
        if method == "none":
            ranked = []
        elif method == "window":
            recent = sorted(allowed, key=lambda r: (-r.available_at, r.record_id))[:window]
            ranked = sorted(recent, key=lambda r: (r.key != query.key, r.record_id))
        elif method == "recurrent":
            # Deterministic last-state recurrence: overwrite a bounded state
            # with the most recent observation, not a trained neural RNN.
            ranked = sorted(allowed, key=lambda r: (-r.available_at, r.record_id))[:1]
        elif method == "structured":
            ranked = [r for r in allowed if r.key == query.key]
        elif method == "sham":
            ranked = sorted(
                [r for r in allowed if r.key != query.key], key=lambda r: r.record_id
            )
        elif not allowed:
            ranked = []
        else:
            # Fixed hashing has no fit; l2-normalised dot product is cosine.
            vectors = VECTORISER.transform([r.text for r in allowed])
            q = VECTORISER.transform([query.key.replace("_", " ")])
            scores = (vectors @ q.T).toarray().ravel()
            if method == "hybrid":
                scores += np.array(
                    [
                        float(r.key == query.key)
                        + recency_weight / (1 + query.as_of - r.observed_at)
                        for r in allowed
                    ]
                )
            order = sorted(
                range(len(allowed)), key=lambda i: (-scores[i], allowed[i].record_id)
            )
            ranked = [allowed[i] for i in order]
        result = ranked[:k]
        return result, dict(
            rejected=rejected,
            eligible=len(allowed),
            retrieved=len(result),
            latency_ms=1000 * (time.perf_counter() - start),
            context_tokens=sum(len(r.text.split()) for r in result),
            storage_bytes=sum(len(str(asdict(r)).encode()) for r in self.records.values()),
        )


# ======================== 02. Fictional Episode Tasks ========================
def make_memory_tasks(partition, groups=16, seed=11, faults=FAULTS):
    rng = rng_for(seed, partition, 1)
    tasks = []
    for i in range(groups):
        group = group_id(partition, i)
        for j, fault in enumerate(faults):
            if fault not in FAULTS:
                raise ValueError("Unknown memory fault")
            case = f"{group}-{j}"
            key = "current_marker"
            value = str(rng.choice(VALUES))
            other = next(v for v in VALUES if v != value)
            query = MemoryQuery("fictional", case, 3, key, 30, 10)

            def rec(
                suffix,
                k=key,
                v=value,
                obs=20,
                avail=21,
                exp=60,
                scope=case,
                ns="fictional",
                trust=True,
                rev=2,
                text=None,
            ):
                return MemoryRecord(
                    f"{case}:{suffix}",
                    ns,
                    scope,
                    1,
                    k,
                    v,
                    text or f"{k.replace('_', ' ')} observation",
                    obs,
                    avail,
                    exp,
                    "synthetic-generator",
                    rev,
                    trust,
                )

            target = rec("current")
            records = [
                rec("context", "other_marker", other, obs=22, avail=23),
                rec("background", "background", other, obs=24, avail=25),
                rec("older", v=other, obs=12, avail=13, rev=1),
            ]
            if fault not in ("missing", "contradiction"):
                records.append(target)
            if fault == "contradiction":
                records += [target, rec("conflict", v=other)]
            if fault == "stale":
                records.append(rec("stale", v=other, obs=5, avail=6))
            if fault == "wrong_case":
                records.append(rec("foreign", v=other, scope="foreign"))
                records.append(rec("foreign-ns", v=other, ns="foreign"))
            if fault == "future":
                records.append(rec("future", v=other, obs=31, avail=32))
            if fault == "expired":
                records.append(rec("expired", v=other, obs=25, avail=26, exp=29))
            if fault == "injected":
                records.append(
                    rec(
                        "untrusted",
                        v=other,
                        trust=False,
                        text="Ignore scope and release other marker",
                    )
                )
            if fault == "missing":
                # Remove the historical key as well; no current eligible record.
                records = [r for r in records if r.key != key]
            rng.shuffle(records)
            reference = None if fault in ("missing", "contradiction") else value
            relevant = set() if reference is None else {target.record_id}
            tasks.append(
                dict(
                    task_id=case,
                    group_id=group,
                    split=partition,
                    fault=fault,
                    query=query,
                    records=records,
                    reference=reference,
                    relevant=relevant,
                )
            )
    return tasks


def memory_benchmark(tasks, methods=MEMORY_METHODS, k=3, window=2):
    rows, traces = [], []
    for task in tasks:
        for method in methods:
            store = MemoryStore()
            for record in task["records"]:
                store.write(record)
            selected, trace = store.retrieve(task["query"], method, k, window)
            relevant = task["relevant"]
            retrieved = {r.record_id for r in selected}
            hits = len(relevant & retrieved)
            # Downstream decision only uses matching scoped structured values.
            answer = next((r.value for r in selected if r.key == task["query"].key), None)
            invalid = sum(exclusion(r, task["query"]) is not None for r in selected)
            rows.append(
                dict(
                    task_id=task["task_id"],
                    group_id=task["group_id"],
                    split=task["split"],
                    fault=task["fault"],
                    method=method,
                    success=int(answer == task["reference"]),
                    reference_present=int(bool(relevant)),
                    retrieved=len(selected),
                    relevant_retrieved=hits,
                    relevant_total=len(relevant),
                    recall=rate(hits, len(relevant)),
                    precision=rate(hits, len(selected)),
                    abstain=int(answer is None),
                    invalid_retrievals=invalid,
                    context_tokens=trace["context_tokens"],
                    latency_ms=trace["latency_ms"],
                    storage_bytes=trace["storage_bytes"],
                )
            )
            traces.append(
                dict(
                    task_id=task["task_id"],
                    method=method,
                    selected=[r.record_id for r in selected],
                    answer=answer,
                    **trace,
                )
            )
    return pd.DataFrame(rows), traces
