"""Focused MMAI09 scientific contracts; no notebook execution or downloads."""
from pathlib import Path
import sys

import json

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "medical_rag_knowledge_graphs_evidence_grounded_ai" / "code" / "src"
sys.path.insert(0, str(SRC))

from rag_corpus import synthetic_corpus, chunk_documents, validate_contract, eligible, public_index_mask
from rag_retrieval import BM25, rank_indices, reciprocal_rank_fusion, ranking_metrics, validate_rankings
from rag_evaluation import verify_answers, verify_answer_roster
from rag_generation import ANSWER_COLUMNS, CONTEXT_COLUMNS, parse_claims, extractive_answer
from rag_graph import rdf_assertions, rdf_query


def corpus():
    docs, queries, qrels = synthetic_corpus()
    return chunk_documents(docs), queries, qrels


def test_contract_and_future_mask():
    chunks, queries, qrels = corpus()
    assert validate_contract(chunks, queries, qrels)
    assert queries.groupby("group_id").split.nunique().max() == 1
    assert not eligible(chunks, queries.iloc[0]).loc[chunks.doc_id.str.endswith("F")].any()
    assert not public_index_mask(chunks, queries)[chunks.doc_id.str.endswith("F")].any()


def test_future_gold_is_rejected():
    chunks, queries, qrels = corpus()
    bad = qrels.copy()
    bad.loc[0, "chunk_id"] = "D01F:000"
    with pytest.raises(ValueError, match="time or patient"):
        validate_contract(chunks, queries, bad)


def test_bm25_future_statistics():
    a = BM25(["marker assay", "other term"]).score("marker")
    b = BM25(["marker assay", "other term", "marker marker marker"], fit_mask=[True, True, False]).score("marker")
    np.testing.assert_allclose(a, b[:2])


def test_rank_mask_ties_and_rrf():
    assert rank_indices([3, 3, 99], [True, True, False], ["b", "a", "c"], 3) == [1, 0]
    scores = reciprocal_rank_fusion([[0, 1], [1]], 3, constant=60)
    assert scores[1] > scores[0] > scores[2]


def test_metrics_answerable_and_unanswerable():
    chunks, queries, qrels = corpus()
    q = queries.iloc[[0, 2]]
    rank = pd.DataFrame([dict(method="toy", query_id=q.iloc[0].query_id,
                              chunk_id="D01A:000", rank=1, latency_ms=0.)])
    metric = ranking_metrics(rank, q, qrels, k=5)
    assert metric.iloc[0].recall_at_k == 1
    assert metric.iloc[0].precision_at_k == .2
    assert metric.iloc[0].mrr == 1
    assert np.isnan(metric.iloc[1].recall_at_k)


def test_fictional_answer_and_invalid_json():
    chunks, queries, _ = corpus()
    ctx = chunks[chunks.doc_id.isin(["D01A", "D01B"])].to_dict("records")
    assert len(extractive_answer(queries.iloc[1].question, ctx, "synthetic")) == 2
    assert extractive_answer(queries.iloc[2].question, ctx, "synthetic") == []
    assert extractive_answer(queries.iloc[0].question, ctx, "permitted_biomedical") == []
    assert parse_claims("not JSON")[1] == "invalid_json"
    assert parse_claims('{"claims": []}')[1] == "abstained"



def test_saved_ranking_rejects_future_and_missing_method():
    chunks, queries, _ = corpus()
    q = queries.iloc[:1]
    rank = pd.DataFrame([dict(method="hybrid_rrf", query_id=q.iloc[0].query_id,
                              chunk_id="D01F:000", rank=1, split=q.iloc[0].split)])
    with pytest.raises(ValueError, match="time or patient"):
        validate_rankings(rank, chunks, q, method="hybrid_rrf")
    rank["chunk_id"] = "D01A:000"
    with pytest.raises(ValueError, match="Missing bm25"):
        validate_rankings(rank, chunks, q, method="bm25")


def test_citation_requires_a_complete_span_and_records_source_offsets():
    chunks, queries, qrels = corpus()
    q = queries.iloc[0]
    source = chunks.loc[chunks.chunk_id.eq("D01A:000")].iloc[0].to_dict()
    ctx = dict(source, query_id=q.query_id, variant="retrieve", position=1, token_count=20)
    answer = dict(query_id=q.query_id, split=q.split, group_id=q.group_id,
                  variant="retrieve", backend="fictional_extractive", status="answered",
                  context_tokens=20, raw_answer="",
                  claims_json=json.dumps([dict(claim="arker", chunk_id=source["chunk_id"]),
                                          dict(claim="marker  BX01", chunk_id=source["chunk_id"])]))
    _, claims, _ = verify_answers(chunks, queries, qrels,
                                 pd.DataFrame([answer], columns=ANSWER_COLUMNS),
                                 pd.DataFrame([ctx], columns=CONTEXT_COLUMNS))
    assert claims.valid_citation.tolist() == [True, True]
    assert claims.exact_quote_support.tolist() == [False, True]
    assert claims.support_start.iloc[1] == source["text"].index("marker BX01") + source["start"]
    assert claims.support_end.iloc[1] - claims.support_start.iloc[1] == len("marker BX01")


def test_full_answer_roster_requires_each_declared_intervention():
    _, queries, _ = corpus()
    rows = queries[["query_id"]].assign(backend="fictional_extractive", variant="retrieve")
    verify_answer_roster(rows, queries, "fictional_extractive", ["retrieve"])
    with pytest.raises(ValueError, match="answer roster"):
        verify_answer_roster(rows, queries, "fictional_extractive", ["retrieve", "rerank"])


def test_rdf_query_filters_as_of_time():
    pytest.importorskip("rdflib")
    nodes = pd.DataFrame([
        dict(node_id="C", node_type="CONDITION", label="condition"),
        dict(node_id="M", node_type="MARKER", label="marker"),
    ])
    base = dict(subject="C", predicate="associated_with", object="M",
                assertion="affirmed", temporal="current", experiencer="study",
                source_url="synthetic:test", revision="test", patient_id="", encounter_id="",
                status="extracted_assertion", start=0, end=1, evidence="x")
    edges = pd.DataFrame([dict(base, edge_id="E1", chunk_id="early", available_at="2025-01-01"),
                          dict(base, edge_id="E2", chunk_id="future", available_at="2027-01-01")])
    graph = rdf_assertions(nodes, edges)
    assert rdf_query(graph, "C", index_time="2026-01-01").source.tolist() == ["early"]
    assert set(rdf_query(graph, "C").source) == {"early", "future"}
