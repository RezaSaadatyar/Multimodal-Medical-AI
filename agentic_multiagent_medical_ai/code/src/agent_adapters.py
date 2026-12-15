# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Offline optional interfaces; real evidence never becomes synthetic markers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import pandas as pd


# ================= 01. Versioned Research Artefact Interface =================
@dataclass(frozen=True)
class ResearchContext:
    """Numeric relative time in one explicit clock; no fabricated identity link."""

    case_id: str
    study_id: str
    revision: str
    as_of: float
    time_unit: str
    modality: str
    unit: str
    frame: str
    source_kind: str

    def __post_init__(self):
        if (
            not all(
                isinstance(x, str) and x
                for x in (
                    self.case_id,
                    self.study_id,
                    self.revision,
                    self.time_unit,
                    self.modality,
                    self.unit,
                    self.frame,
                )
            )
            or not math.isfinite(self.as_of)
            or self.source_kind
            not in {
                "authorised_observation",
                "authorised_prediction",
                "synthetic",
                "public_non_patient",
            }
        ):
            raise ValueError("Incomplete research context")


def read_authorised_feature(path, context, *, column_map, permitted=False):
    """Read a permitted local CSV/Parquet through an explicit column mapping.

    No model execution, credentials, network access or cross-dataset join.
    A mapping is required because existing study outputs do not share patient
    or timestamp semantics. Callers must establish licence, access, exact case
    and clock correspondence before enabling this adapter.
    """
    if not permitted:
        raise PermissionError("Confirm authorised local processing first")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Provide the authorised producer artefact: {path}")
    if path.suffix == ".csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        raise ValueError("Expected a current CSV or Parquet")
    keys = {
        "case_id",
        "study_id",
        "revision",
        "observed_at",
        "available_at",
        "time_unit",
        "modality",
        "unit",
        "frame",
        "source_kind",
        "source_id",
        "value",
        "uncertainty",
    }
    if set(column_map) != keys or len(set(column_map.values())) != len(keys):
        raise ValueError("Map each required field to one explicit source column")
    if not set(column_map.values()) <= set(frame.columns):
        raise ValueError("Required producer fields are absent; do not invent them")
    table = frame[list(column_map.values())].rename(
        columns={v: k for k, v in column_map.items()}
    )
    selected = table[table.case_id.eq(context.case_id) & table.study_id.eq(context.study_id)]
    if selected.empty:
        raise ValueError("No matching authorised case/study")
    for field in ("revision", "time_unit", "modality", "unit", "frame", "source_kind"):
        if not selected[field].eq(getattr(context, field)).fillna(False).all():
            raise ValueError(f"Incompatible {field}")
    observed = pd.to_numeric(selected.observed_at, errors="raise")
    available = pd.to_numeric(selected.available_at, errors="raise")
    uncertainty = pd.to_numeric(selected.uncertainty, errors="raise")
    if not (
        observed.map(math.isfinite)
        & available.map(math.isfinite)
        & observed.le(available)
        & available.le(context.as_of)
        & uncertainty.between(0, 1)
    ).all():
        raise ValueError("Invalid timing or uncertainty")
    if (
        selected.source_id.isna().any()
        or selected.source_id.astype(str).str.strip().eq("").any()
        or selected.source_id.duplicated().any()
        or selected.value.isna().any()
        or selected.value.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Missing or ambiguous evidence")
    return selected.copy()


# =================== 02. MMAI09 Verified Context Interface ===================
def verified_rag_context(chunks, queries, contexts, verifier, *, permitted=False):
    """Use inspected MMAI09 verify_context(chunks, queries, contexts).

    The supplied function is imported by the caller from the existing MMAI09
    source; no duplicate retrieval pipeline or implicit sys.path mutation.
    The result only certifies exact source/time/identity checks of those
    records according to the existing verifier, not clinical entailment.
    """
    if not permitted:
        raise PermissionError("Authorised local corpus and query access required")
    checked = verifier(chunks, queries, contexts)
    required = {"query_id", "variant", "chunk_id", "exact_source", "eligible", "valid"}
    if not isinstance(checked, pd.DataFrame) or not required <= set(checked):
        raise ValueError("Incompatible MMAI09 verifier output")
    keys = ["query_id", "variant", "chunk_id"]
    actual, expected = checked[keys], contexts[keys]
    if (
        actual.isna().any().any()
        or expected.isna().any().any()
        or actual.duplicated().any()
        or expected.duplicated().any()
        or set(actual.itertuples(index=False, name=None))
        != set(expected.itertuples(index=False, name=None))
    ):
        raise ValueError("Verifier evidence roster is missing, duplicated or incompatible")
    flags = ["exact_source", "eligible", "valid"]
    if checked[flags].isna().any().any() or (
        not checked.empty and not all(pd.api.types.is_bool_dtype(checked[c]) for c in flags)
    ):
        raise ValueError("Verifier flags must be boolean")
    if not checked.valid.eq(checked.exact_source & checked.eligible).all():
        raise ValueError("Inconsistent verifier flags")
    return checked.copy()


# =============== 03. Scoped Patient Graph and Surgical Context ===============
def scoped_patient_graph(
    graph, patient_id, encounter_id, index_time, query, *, permitted=False
):
    """Wrap the existing MMAI09 patient_query without rebuilding its graph."""
    if not permitted:
        raise PermissionError("Authorised case and graph access required")
    cutoff = pd.to_datetime(index_time, utc=True)
    if pd.isna(cutoff):
        raise ValueError("Invalid index time")
    records = list(query(graph, patient_id, encounter_id, index_time))
    required = {
        "patient_id",
        "encounter_id",
        "available_at",
        "event_id",
        "concept_id",
        "assertion",
        "source_url",
        "revision",
        "source_kind",
    }
    seen = set()
    for row in records:
        if not isinstance(row, dict) or not required <= set(row):
            raise ValueError("Incomplete patient graph event")
        when = pd.to_datetime(row["available_at"], utc=True)
        if (
            row["patient_id"] != patient_id
            or row["encounter_id"] != encounter_id
            or pd.isna(when)
            or when > cutoff
            or not row["event_id"]
            or row["event_id"] in seen
            or not row["revision"]
            or not row["source_url"]
        ):
            raise ValueError("Wrong-scope or ambiguous graph event")
        seen.add(row["event_id"])
    return [dict(row) for row in records]


def scoped_surgical_context(table, case_id, phase, index_time, lookup, *, permitted=False):
    """Wrap the existing MMAI09 surgical_lookup on its own case/clock."""
    if not permitted:
        raise PermissionError("Authorised local surgical-context access required")
    cutoff = pd.to_datetime(index_time, utc=True)
    if pd.isna(cutoff):
        raise ValueError("Invalid index time")
    result = lookup(table, case_id, phase, index_time)
    required = {"case_id", "phase", "available_at", "evidence_id", "text"}
    if not isinstance(result, pd.DataFrame) or not required <= set(result):
        raise ValueError("Incompatible surgical lookup output")
    when = pd.to_datetime(result.available_at, utc=True, errors="raise")
    if (
        pd.isna(cutoff)
        or not result.case_id.eq(case_id).all()
        or not result.phase.eq(phase).all()
        or when.isna().any()
        or not when.le(cutoff).all()
        or result.evidence_id.isna().any()
        or result.evidence_id.eq("").any()
        or result.evidence_id.duplicated().any()
    ):
        raise ValueError("Wrong-case, future or ambiguous context")
    return result.copy()
