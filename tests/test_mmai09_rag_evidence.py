"""Focused MMAI09 scientific contracts; no notebook execution or downloads."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "medical_rag_knowledge_graphs_evidence_grounded_ai" / "code" / "src"
sys.path.insert(0, str(SRC))

from rag_corpus import synthetic_corpus, chunk_documents, validate_contract, eligible, public_index_mask
from rag_retrieval import BM25, rank_indices, reciprocal_rank_fusion, ranking_metrics
from rag_generation import parse_claims, extractive_answer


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
