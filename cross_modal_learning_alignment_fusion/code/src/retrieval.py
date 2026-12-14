# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit candidate sets, exact cosine search and multi-positive evaluation."""
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from alignment import cosine, pair_masks


# =========================== 01. Retrieval Ranking ===========================
def rank_pairs(
    a,
    b,
    keys,
    *,
    candidate_keys=None,
    direction='x_to_y',
    method='cosine',
    seed=42,
    ks=(1, 5, 10),
):
    """Rank a held-out candidate pool with potentially multiple/no positives.

    ``keys`` refers to X, ``candidate_keys`` to Y (defaults to the same pairs).
    Recall@K is fraction of eligible positives recovered per query, macro-mean.
    Hit@K is whether any positive is found. Ties use candidate ID order.
    """
    ks = tuple(ks)
    if not ks or any(
        isinstance(k, bool) or not isinstance(k, Integral) or k < 1 for k in ks
    ):
        raise ValueError("Retrieval cut-offs must be positive integers.")
    candidate_keys = keys if candidate_keys is None else candidate_keys
    if (
        len(a) != len(keys)
        or len(b) != len(candidate_keys)
        or keys.pair_id.duplicated().any()
        or candidate_keys.pair_id.duplicated().any()
    ):
        raise ValueError('Retrieval arrays and keys disagree.')
    if (
        not len(a)
        or not len(b)
        or a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError('Expected nonempty, compatible finite embeddings.')
    if len(set(keys.split) | set(candidate_keys.split)) != 1:
        raise ValueError('Use one partition per retrieval candidate pool.')
    for name in ('source_namespace', 'release', 'task_id'):
        if name in keys or name in candidate_keys:
            if (
                name not in keys
                or name not in candidate_keys
                or len(set(keys[name]) | set(candidate_keys[name])) != 1
            ):
                raise ValueError(
                    'Candidate provenance differs from query provenance.'
                )
    if direction == 'y_to_x':
        a, b = b, a
        keys, candidate_keys = candidate_keys, keys
    elif direction != 'x_to_y':
        raise ValueError('Unknown retrieval direction.')
    pos = (
        keys.relevance_id.to_numpy()[:, None]
        == candidate_keys.relevance_id.to_numpy()[None, :]
    )
    allowed = pos | (
        keys.group_id.to_numpy()[:, None]
        != candidate_keys.group_id.to_numpy()[None, :]
    )
    if method == 'cosine':
        scores = cosine(a, b)
    elif method == 'exact_index':
        index = NearestNeighbors(metric='cosine', algorithm='brute').fit(b)
        distances, indices = index.kneighbors(a, n_neighbors=len(b))
        scores = np.empty_like(distances)
        np.put_along_axis(scores, indices, 1 - distances, axis=1)
    elif method == 'random':
        scores = np.random.default_rng(seed).random(pos.shape)
    else:
        raise ValueError('Unknown retrieval method.')
    ids = keys.pair_id.to_numpy(str)
    candidates = candidate_keys.pair_id.to_numpy(str)
    rows = []
    queries = []
    missed = []
    for i in range(len(ids)):
        eligible = np.flatnonzero(allowed[i])
        ordered = eligible[
            np.lexsort((candidates[eligible], -scores[i, eligible]))
        ]
        npos = int(pos[i, eligible].sum())
        q = {
            'query_id': ids[i],
            'group_id': keys.group_id.iloc[i],
            'positive_count': npos,
            'candidate_count': len(eligible),
        }
        for k in ks:
            hits = int(pos[i, ordered[:k]].sum())
            q[f'recall@{k}'] = hits / npos if npos else np.nan
            q[f'hit@{k}'] = float(hits > 0) if npos else np.nan
        for rank, j in enumerate(ordered, 1):
            rows.append(
                (
                    ids[i],
                    candidates[j],
                    rank,
                    float(scores[i, j]),
                    bool(pos[i, j]),
                )
            )
        queries.append(q)
        missed.append(npos == 0 or not pos[i, ordered[0]])
    rankings = pd.DataFrame(
        rows, columns=['query_id', 'candidate_id', 'rank', 'score', 'relevant']
    )
    query = pd.DataFrame(queries)
    metrics = {
        k: float(query[k].mean())
        for k in query
        if k.startswith(('recall@', 'hit@'))
    }
    metrics.update(
        queries=len(query),
        eligible_queries=int(query.positive_count.gt(0).sum()),
        no_positive_queries=int(query.positive_count.eq(0).sum()),
    )
    errors = query.loc[missed].copy()
    return rankings, metrics, errors


def matching_metrics(a, b, keys):
    score = cosine(a, b)
    p, m = pair_masks(keys.relevance_id, keys.group_id)
    if not (m & ~p).any():
        raise ValueError('Matching requires negative candidates.')
    predicted = score.copy()
    predicted[~m] = -np.inf
    return {
        'matching_accuracy': float(
            p[np.arange(len(p)), predicted.argmax(1)].mean()
        ),
        'positive_cosine': float(score[p].mean()),
        'negative_cosine': float(score[m & ~p].mean()),
        'x_embedding_std': float(np.std(a, axis=0).mean()),
        'y_embedding_std': float(np.std(b, axis=0).mean()),
    }
