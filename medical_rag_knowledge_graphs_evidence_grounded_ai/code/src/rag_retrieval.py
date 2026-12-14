# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Lexical, dense, approximate and hybrid ranking on eligible evidence."""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_corpus import eligible, public_index_mask

RANK_COLUMNS = ("query_id", "chunk_id", "rank", "score", "method", "split", "latency_ms")


# ================================ 01. tokens =================================
def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ============================ 02. inverted index =============================
def inverted_index(texts):
    postings = defaultdict(list)
    for i, text in enumerate(texts):
        for term, count in Counter(tokens(text)).items():
            postings[term].append((i, count))
    return dict(postings)


# ================================= 03. BM25 ==================================
class BM25:
    """Robertson-style positive IDF and length-normalised term frequency."""

    def __init__(self, texts, k1=1.2, b=0.75, fit_mask=None):
        self.postings = inverted_index(texts)
        self.lengths = np.array([len(tokens(t)) for t in texts], dtype=float)
        self.n = len(texts)
        self.fit_mask = (
            np.ones(self.n, dtype=bool)
            if fit_mask is None
            else np.asarray(fit_mask, dtype=bool)
        )
        if (
            len(self.fit_mask) != self.n
            or not self.fit_mask.any()
            or not self.lengths[self.fit_mask].mean()
        ):
            raise ValueError("Nonempty token index snapshot required")
        self.fit_n = int(self.fit_mask.sum())
        self.avg = self.lengths[self.fit_mask].mean()
        self.k1, self.b = k1, b

    def score(self, query):
        scores = np.zeros(self.n)
        for term in set(tokens(query)):
            posting = self.postings.get(term, [])
            df = sum(bool(self.fit_mask[i]) for i, _ in posting)
            idf = math.log1p((self.fit_n - df + 0.5) / (df + 0.5))
            for i, f in posting:
                denominator = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * f * (self.k1 + 1) / denominator
        return scores


# ============================= 04. rank indices ==============================
def rank_indices(scores, mask, ids, k):
    """Deterministic tie breaking and no ineligible candidates."""
    scores = np.asarray(scores)
    mask = np.asarray(mask, dtype=bool)
    if scores.ndim != 1 or len(scores) != len(mask) or len(ids) != len(mask):
        raise ValueError("Ranking alignment mismatch")
    if not np.isfinite(scores[mask]).all() or k < 1:
        raise ValueError("Invalid eligible scores or k")
    ids = list(ids)
    return sorted(np.flatnonzero(mask), key=lambda i: (-scores[i], str(ids[i])))[:k]


# ======================== 05. reciprocal rank fusion =========================
def reciprocal_rank_fusion(rankings, size, constant=60):
    scores = np.zeros(size, dtype=float)
    if constant <= 0:
        raise ValueError("Positive RRF constant required")
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("Duplicate item in ranking")
        for pos, idx in enumerate(ranking, 1):
            scores[idx] += 1.0 / (constant + pos)
    return scores


# ============================= 06. HyperplaneANN =============================
class HyperplaneANN:
    """Random-hyperplane LSH, Hamming-neighbour bucket search and exact rerank.

    Approximate candidate generation is evaluated against exact dense search;
    it is not a claim of production-scale vector database performance.
    """

    def __init__(self, vectors, bits=12, seed=42):
        self.vectors = np.asarray(vectors)
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((vectors.shape[1], bits))
        self.codes = self.vectors @ self.planes >= 0

    def candidates(self, query, eligible_mask, budget):
        code = np.asarray(query) @ self.planes >= 0
        hamming = np.count_nonzero(self.codes != code, axis=1)
        valid = np.flatnonzero(eligible_mask)
        return valid[np.argsort(hamming[valid], kind="stable")[:budget]]


# ============================ 07. medcpt vectors =============================
def medcpt_vectors(chunks, queries, cache_dir, device, revisions=None, batch_size=16):
    """Official asymmetric MedCPT query/article encoders; raw dot product."""
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer

    revisions = revisions or {}
    config = {}

    def encode(model_id, items, max_length, paired):
        rev = revisions.get(model_id) or HfApi().model_info(model_id).sha
        tok = AutoTokenizer.from_pretrained(model_id, revision=rev, cache_dir=cache_dir)
        model = (
            AutoModel.from_pretrained(
                model_id, revision=rev, cache_dir=cache_dir, trust_remote_code=False
            )
            .to(device)
            .eval()
        )
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(items), batch_size):
                batch = items[i : i + batch_size]
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                vectors.append(model(**enc).last_hidden_state[:, 0].cpu().numpy())
        config[model_id] = {
            "revision": rev,
            "max_length": max_length,
            "pooling": "CLS",
            "article_pairs": paired,
        }
        return np.concatenate(vectors)

    articles = [[str(d), str(t)] for d, t in zip(chunks.doc_id, chunks.text)]
    # Document IDs are not actual titles; pass an empty title for passage data.
    articles = [["", x[1]] for x in articles]
    doc = encode("ncbi/MedCPT-Article-Encoder", articles, 512, True)
    query = encode("ncbi/MedCPT-Query-Encoder", queries.question.tolist(), 64, False)
    return doc, query, config


# ============================== 08. rank corpus ==============================
def rank_corpus(chunks, queries, *, top_k=5, rrf_constant=60, medcpt=None):
    """Fixed public corpus indexing; no use of query labels or test tuning.

    A scoped private corpus is not fitted jointly: use the separate public
    retrieval benchmark or implement authorised tenant-specific indexes.
    """
    if chunks.patient_id.ne("").any() or chunks.encounter_id.ne("").any():
        raise ValueError("Shared corpus fitting is public-only; use scoped indexes")
    texts = chunks.text.tolist()
    ids = chunks.chunk_id.tolist()
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None)
    fit_mask = public_index_mask(chunks, queries)
    vec.fit(chunks.loc[fit_mask, "text"])
    x = vec.transform(texts)
    qx = vec.transform(queries.question)
    dim = min(32, int(fit_mask.sum()) - 1, x.shape[1] - 1)
    if dim < 1:
        raise ValueError("Corpus too small for dense SVD demonstration")
    svd = TruncatedSVD(n_components=dim, random_state=42)
    svd.fit(x[fit_mask])
    xd = normalize(svd.transform(x))
    qd = normalize(svd.transform(qx))
    bm25 = BM25(texts, fit_mask=fit_mask)
    ann = HyperplaneANN(xd)
    rows, approximation = [], []
    for pos, q in enumerate(queries.to_dict("records")):
        mask = eligible(chunks, q).to_numpy()
        scores, ranks, durations = {}, {}, {}
        for name, fn in (
            ("tfidf", lambda: (x @ qx[pos].T).toarray().ravel()),
            ("bm25", lambda: bm25.score(q["question"])),
            ("lsa_dense", lambda: xd @ qd[pos]),
        ):
            start = time.perf_counter()
            scores[name] = fn()
            ranks[name] = rank_indices(scores[name], mask, ids, top_k)
            durations[name] = (time.perf_counter() - start) * 1000
        if medcpt is not None:
            start = time.perf_counter()
            scores["medcpt"] = medcpt[0] @ medcpt[1][pos]
            ranks["medcpt"] = rank_indices(scores["medcpt"], mask, ids, top_k)
            durations["medcpt"] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        candidates = ann.candidates(qd[pos], mask, max(top_k, 2 * top_k))
        amask = np.zeros(len(ids), dtype=bool)
        amask[candidates] = True
        scores["lsa_ann"] = np.zeros(len(ids), dtype=xd.dtype)
        scores["lsa_ann"][candidates] = xd[candidates] @ qd[pos]
        ranks["lsa_ann"] = rank_indices(scores["lsa_ann"], amask, ids, top_k)
        durations["lsa_ann"] = (time.perf_counter() - start) * 1000
        dense = ranks["lsa_dense"]
        approximation.append(
            dict(
                query_id=q["query_id"],
                split=q["split"],
                candidate_count=len(candidates),
                exact_neighbour_recall=len(set(dense) & set(ranks["lsa_ann"]))
                / max(1, len(dense)),
            )
        )
        start = time.perf_counter()
        dense_name = "medcpt" if medcpt is not None else "lsa_dense"
        scores["hybrid_rrf"] = reciprocal_rank_fusion(
            [ranks["bm25"], ranks[dense_name]], len(ids), rrf_constant
        )
        union = np.zeros(len(ids), dtype=bool)
        union[ranks["bm25"] + ranks[dense_name]] = True
        ranks["hybrid_rrf"] = rank_indices(scores["hybrid_rrf"], mask & union, ids, top_k)
        durations["hybrid_rrf"] = (time.perf_counter() - start) * 1000
        for method, order in ranks.items():
            for rank, idx in enumerate(order, 1):
                rows.append(
                    dict(
                        query_id=q["query_id"],
                        chunk_id=ids[idx],
                        rank=rank,
                        score=float(scores[method][idx]),
                        method=method,
                        split=q["split"],
                        latency_ms=durations[method],
                    )
                )
    return pd.DataFrame(rows, columns=RANK_COLUMNS), pd.DataFrame(approximation)


# ========================== 09. Validate Saved Rankings ==========================
def validate_rankings(ranking, chunks, queries, *, method=None):
    """Validate restored results before consuming them as current evidence."""
    if ranking.duplicated(["method", "query_id", "chunk_id"]).any():
        raise ValueError("Duplicate ranked evidence.")
    if not set(ranking.query_id) <= set(queries.query_id) or not set(ranking.chunk_id) <= set(
        chunks.chunk_id
    ):
        raise ValueError("Ranking refers to a different corpus or query roster.")
    query_lookup = queries.set_index("query_id")
    source_lookup = chunks.set_index("chunk_id")
    seen = set()
    for (name, qid), part in ranking.groupby(["method", "query_id"], dropna=False):
        query = query_lookup.loc[qid]
        ranks = part["rank"].to_numpy(float)
        if not np.array_equal(np.sort(ranks), np.arange(1, len(part) + 1)):
            raise ValueError("Ranks must be consecutive and unique per query and method.")
        if not part.split.eq(query["split"]).all():
            raise ValueError("Ranking split differs from the query manifest.")
        allowed = source_lookup.loc[part.chunk_id]
        if not eligible(allowed, query.to_dict()).all():
            raise ValueError("Ranked evidence violates the query time or patient boundary.")
        if name == method:
            seen.add(qid)
    if method is not None:
        for query in queries.to_dict("records"):
            if query["query_id"] not in seen and eligible(chunks, query).any():
                raise ValueError(f"Missing {method} results for query {query['query_id']}.")


# ============================ 10. Ranking Metrics ============================
def ranking_metrics(ranking, queries, qrels, k=5, methods=None):
    """Per-query metrics; no-answer queries have undefined recall/MRR/nDCG."""
    if k < 1 or ranking.duplicated(["method", "query_id", "chunk_id"]).any():
        raise ValueError("Invalid cutoff or duplicate ranks")
    methods = list(methods or ranking.method.unique())
    rows = []
    for method in methods:
        part = ranking[ranking.method == method]
        for q in queries.to_dict("records"):
            rel = (
                qrels[qrels.query_id == q["query_id"]]
                .set_index("chunk_id")
                .relevance.to_dict()
            )
            found = part[part.query_id == q["query_id"]].sort_values("rank").head(k)
            flags = [rel.get(cid, 0) for cid in found.chunk_id]
            hits = sum(v > 0 for v in flags)
            dcg = sum((2**v - 1) / math.log2(i + 2) for i, v in enumerate(flags))
            ideal = sum(
                (2**v - 1) / math.log2(i + 2)
                for i, v in enumerate(sorted(rel.values(), reverse=True)[:k])
            )
            first = next((i + 1 for i, v in enumerate(flags) if v), None)
            rows.append(
                dict(
                    method=method,
                    query_id=q["query_id"],
                    group_id=q["group_id"],
                    split=q["split"],
                    query_type=q["query_type"],
                    k=k,
                    relevant=len(rel),
                    retrieved=len(found),
                    precision_at_k=hits / k,
                    recall_at_k=hits / len(rel) if rel else np.nan,
                    mrr=(1 / first if first else 0.0) if rel else np.nan,
                    ndcg=dcg / ideal if ideal else np.nan,
                    latency_ms=found.latency_ms.iloc[0] if len(found) else np.nan,
                )
            )
    return pd.DataFrame(rows)


# =========================== 11. Summarise Ranking ===========================
def summarise_ranking(metrics):
    columns = ["precision_at_k", "recall_at_k", "mrr", "ndcg", "latency_ms"]
    return (
        metrics.groupby(["method", "split", "query_type", "k"], dropna=False)
        .agg(
            queries=("query_id", "size"),
            answerable=("relevant", lambda s: int((s > 0).sum())),
            **{c: (c, "mean") for c in columns},
        )
        .reset_index()
    )
