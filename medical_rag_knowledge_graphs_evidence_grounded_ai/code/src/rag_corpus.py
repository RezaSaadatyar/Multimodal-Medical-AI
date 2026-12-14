# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Versioned evidence units and independent query judgements for MMAI09.

The default corpus is fictional, not a medical knowledge base. A real corpus
requires permitted documents and independently prepared passage judgements.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

TOPICS = (
    "asthma",
    "migraine",
    "anaemia",
    "eczema",
    "arthritis",
    "epilepsy",
    "diabetes",
    "fibrosis",
    "pneumonia",
    "hepatitis",
    "rhinitis",
    "neuritis",
    "osteoporosis",
    "myositis",
    "glaucoma",
    "colitis",
    "psoriasis",
    "thyroiditis",
)
CORPUS_COLUMNS = (
    "chunk_id",
    "doc_id",
    "text",
    "start",
    "end",
    "source_url",
    "revision",
    "licence",
    "source_kind",
    "available_at",
    "patient_id",
    "encounter_id",
)
QUERY_COLUMNS = (
    "query_id",
    "group_id",
    "split",
    "question",
    "query_type",
    "index_time",
    "patient_id",
    "encounter_id",
    "answerable",
)


# =========================== 01. synthetic corpus ============================
def synthetic_corpus():
    """Controlled fictional records and fixed, topic-disjoint query families."""
    docs, queries, judgements = [], [], []
    for i, topic in enumerate(TOPICS, 1):
        code = f"{i:02d}"
        marker, assay = f"BX{code}", f"AX{code}"
        s1 = f"In fictional study S{code}, {topic} was associated with marker {marker}."
        s2 = f"Marker {marker} was measured with assay {assay}."
        s3 = f"The simulated {topic} study did not assess treatment response."
        entries = [
            (f"D{code}A", s1, "2025-01-01"),
            (f"D{code}B", s2, "2025-01-02"),
            (f"D{code}C", s3, "2025-01-03"),
            (
                f"D{code}F",
                f"In fictional study S{code}, {topic} was associated with marker DX{code}.",
                "2027-01-01",
            ),
        ]
        for doc_id, content, when in entries:
            docs.append(
                dict(
                    doc_id=doc_id,
                    text=content,
                    source_url=f"synthetic:mmai09:{doc_id}",
                    revision="fictional-v1",
                    licence="project-generated",
                    source_kind="synthetic",
                    available_at=when,
                    patient_id="",
                    encounter_id="",
                )
            )
        split = "train" if i <= 10 else "validation" if i <= 14 else "test"
        specs = [
            ("direct", f"Which marker was associated with {topic}?", [(f"D{code}A", s1)]),
            (
                "multi_hop",
                f"Which assay measured the marker associated with {topic}?",
                [(f"D{code}A", s1), (f"D{code}B", s2)],
            ),
            ("unanswerable", f"What treatment dose was effective for {topic}?", []),
        ]
        for j, (kind, question, refs) in enumerate(specs, 1):
            qid = f"Q{code}_{j}"
            queries.append(
                dict(
                    query_id=qid,
                    group_id=topic,
                    split=split,
                    question=question,
                    query_type=kind,
                    index_time="2026-01-01",
                    patient_id="",
                    encounter_id="",
                    answerable=bool(refs),
                )
            )
            for doc_id, claim in refs:
                judgements.append(
                    dict(
                        query_id=qid,
                        chunk_id=doc_id + ":000",
                        relevance=1,
                        reference_claim=claim,
                    )
                )
    return pd.DataFrame(docs), pd.DataFrame(queries), pd.DataFrame(judgements)


# ============================ 02. chunk documents ============================
def chunk_documents(documents, max_words=100):
    """Lossless character offsets; split on whitespace with no overlap.

    A fixed passage schema is used for all retrieval methods. Real reference
    judgements must refer to these exact chunk IDs and text revision.
    """
    if max_words < 1:
        raise ValueError("max_words must be positive")
    required = set(CORPUS_COLUMNS) - {"chunk_id", "start", "end"}
    if not required.issubset(documents) or documents.doc_id.duplicated().any():
        raise ValueError("Document schema or unique document IDs are invalid")
    rows = []
    for row in documents.to_dict("records"):
        content = row["text"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty evidence document")
        matches = list(re.finditer(r"\S+", content))
        for idx, first in enumerate(range(0, len(matches), max_words)):
            start = matches[first].start()
            end = matches[min(first + max_words, len(matches)) - 1].end()
            rows.append(
                {
                    **row,
                    "chunk_id": f"{row['doc_id']}:{idx:03d}",
                    "text": content[start:end],
                    "start": start,
                    "end": end,
                }
            )
    return pd.DataFrame(rows)[list(CORPUS_COLUMNS)]


# ========================= 03. load permitted corpus =========================
def load_permitted_corpus(directory):
    """Read an explicitly acquired corpus, not scrape or transfer documents.

    Documents and queries are JSONL; qrels.csv contains positive judgements
    and independently authored reference claims. Review permissions before
    supplying files. The local cache must not be committed or zipped publicly.
    """
    root = Path(directory)
    docs = pd.read_json(root / "documents.jsonl", lines=True, dtype=False)
    queries = pd.read_json(root / "queries.jsonl", lines=True, dtype=False)
    qrels = pd.read_csv(
        root / "qrels.csv", keep_default_na=False, dtype={"query_id": str, "chunk_id": str}
    )
    if set(docs.source_kind) != {"permitted_biomedical"}:
        raise ValueError("Use a separate permitted_biomedical corpus")
    return docs, queries, qrels


# =============================== 04. eligible ================================
def eligible(chunks, query):
    """Apply patient/encounter and available-at restrictions before scoring."""
    times = pd.to_datetime(chunks.available_at, utc=True, errors="raise")
    cutoff = pd.to_datetime(query["index_time"], utc=True, errors="raise")
    patient = str(query["patient_id"])
    encounter = str(query["encounter_id"])
    public = chunks.patient_id.eq("") & chunks.encounter_id.eq("")
    scoped = chunks.patient_id.eq(patient) & chunks.encounter_id.eq(encounter)
    return (times <= cutoff) & (public | (scoped & bool(patient) & bool(encounter)))


# =========================== 05. validate contract ===========================
def public_index_mask(chunks, queries):
    """Fit corpus statistics on the earliest query-time public snapshot."""
    if chunks.patient_id.ne("").any() or chunks.encounter_id.ne("").any():
        raise ValueError("Public index cannot contain scoped patient evidence")
    cutoff = pd.to_datetime(queries.index_time, utc=True, errors="raise").min()
    mask = pd.to_datetime(chunks.available_at, utc=True, errors="raise") <= cutoff
    if not mask.any():
        raise ValueError("No evidence in the initial index snapshot")
    return mask.to_numpy()


# =========================== 05. validate contract ===========================
def validate_contract(chunks, queries, qrels):
    """Check actual identifiers, temporal eligibility and group isolation."""
    if not set(CORPUS_COLUMNS).issubset(chunks):
        raise ValueError("Missing corpus columns")
    if not set(QUERY_COLUMNS).issubset(queries):
        raise ValueError("Missing query columns")
    if not {"query_id", "chunk_id", "relevance", "reference_claim"}.issubset(qrels):
        raise ValueError("Missing judgement columns")
    if chunks.chunk_id.duplicated().any() or queries.query_id.duplicated().any():
        raise ValueError("Duplicate evidence or query IDs")
    if qrels.duplicated(["query_id", "chunk_id"]).any():
        raise ValueError("Duplicate relevance judgements")
    if (
        chunks[list(CORPUS_COLUMNS)].isna().any().any()
        or queries[list(QUERY_COLUMNS)].isna().any().any()
    ):
        raise ValueError("Missing required values; use empty string for public scope")
    for col in (
        "chunk_id",
        "doc_id",
        "text",
        "source_url",
        "revision",
        "licence",
        "source_kind",
    ):
        if chunks[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty evidence field: {col}")
    if (
        not set(chunks.source_kind).issubset({"synthetic", "permitted_biomedical"})
        or chunks.source_kind.nunique() != 1
    ):
        raise ValueError("Do not mix synthetic and real evidence in one benchmark")
    if (chunks.end - chunks.start != chunks.text.str.len()).any() or (chunks.start < 0).any():
        raise ValueError("Invalid character offsets")
    if (
        set(queries.split) != {"train", "validation", "test"}
        or queries.groupby("group_id").split.nunique().max() != 1
    ):
        raise ValueError("Expected disjoint query groups in three partitions")
    scoped = queries.loc[queries.patient_id.ne("")]
    if not scoped.empty and scoped.groupby("patient_id").split.nunique().max() != 1:
        raise ValueError("Patient appears in multiple query partitions")
    if not set(qrels.query_id) <= set(queries.query_id) or not set(qrels.chunk_id) <= set(
        chunks.chunk_id
    ):
        raise ValueError("Unresolved judgement identifier")
    if not set(qrels.relevance).issubset({1, 2, 3}):
        raise ValueError("Use positive ordinal relevance grades 1–3")
    if (
        qrels.reference_claim.isna().any()
        or qrels.reference_claim.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Each positive judgement requires its independent reference claim.")
    for q in queries.to_dict("records"):
        refs = qrels[qrels.query_id == q["query_id"]]
        valid = set(chunks.loc[eligible(chunks, q), "chunk_id"])
        if not set(refs.chunk_id) <= valid:
            raise ValueError("Gold passage violates time or patient boundary")
        if str(q["answerable"]).lower() not in {"true", "false"}:
            raise ValueError("answerable must be boolean")
        if (str(q["answerable"]).lower() == "true") != bool(len(refs)):
            raise ValueError("Answerability disagrees with positive judgements")
    return True


# ============================== 06. save table ===============================
def save_table(table, folder, name):
    """Replace a single owned table atomically; no append-on-rerun."""
    target = Path(folder) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    table.to_csv(temp, index=False)
    temp.replace(target)


# =============================== 07. save json ===============================
def save_json(value, folder, name):
    target = Path(folder) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(target)


# ============================== 08. read table ===============================
def read_table(folder, name):
    return pd.read_csv(
        Path(folder) / name,
        keep_default_na=False,
        dtype={
            key: str
            for key in (
                "query_id",
                "chunk_id",
                "doc_id",
                "group_id",
                "patient_id",
                "encounter_id",
                "revision",
                "source_url",
            )
        },
    )


# ============================= 09. read contract =============================
def read_contract(folder):
    chunks = read_table(folder, "01_chunks.csv")
    queries = read_table(folder, "01_queries.csv")
    qrels = read_table(folder, "01_qrels.csv")
    validate_contract(chunks, queries, qrels)
    return chunks, queries, qrels


# ============================= 10. Stage Storage =============================
def study_locations(root, study):
    """Resolve the existing fictional and permitted stage directories."""
    source = os.environ.get("MMAI09_SOURCE", "synthetic")
    release = os.environ.get("MMAI09_RELEASE", "fictional-v1")
    if (
        source not in {"synthetic", "permitted"}
        or Path(release).name != release
        or release in {"", ".", ".."}
    ):
        raise ValueError("Choose synthetic or permitted and a simple release name.")
    processed = root / "data" / "processed" / "mmai09"
    output = (
        root / study / "output" if source == "synthetic" else processed / release / "output"
    )
    output.mkdir(parents=True, exist_ok=True)
    return source, release, output, processed / "models"


def restore_inputs(output, source, stage, names):
    """Restore the exact producer set in the appropriate storage route."""
    if source == "synthetic":
        from core.stage_outputs import ensure_stage_inputs

        return ensure_stage_inputs(output, stage, tuple(names))
    paths = [output / name for name in names]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Restore authorised Notebook {stage:02d} outputs: {missing}")
    return paths
