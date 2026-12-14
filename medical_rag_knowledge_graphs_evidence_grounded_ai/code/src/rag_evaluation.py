# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Deterministic source checks, reference coverage and selective answering.

Exact quoted-span support is narrower than semantic entailment; these
benchmarks neither verify medical claims nor establish clinical validity.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from rag_corpus import eligible


# =============================== 01. normalise ===============================
def normalise(text):
    return " ".join(str(text).casefold().split())


def quote_offsets(text, claim):
    """Find a complete quoted span in source characters, preserving original offsets."""
    terms = claim.split()
    if not terms:
        return None
    pattern = r"\s+".join(map(re.escape, terms))
    if re.match(r"\w", claim.strip()[0]):
        pattern = r"(?<!\w)" + pattern
    if re.match(r"\w", claim.strip()[-1]):
        pattern += r"(?!\w)"
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return match.span() if match else None


def verify_answer_roster(answers, queries, backend, variants):
    """Require the declared backend and every planned query/intervention pair."""
    actual = answers[["backend", "variant", "query_id"]]
    expected = {
        (backend, variant, query) for variant in variants for query in queries.query_id
    }
    if (
        expected != set(actual.itertuples(index=False, name=None))
        or actual.duplicated().any()
    ):
        raise ValueError("Incomplete or incompatible matched answer roster.")


# ============================ 02. verify context =============================
def verify_context(chunks, queries, contexts):
    """Check exact source, text span, revision, temporal and patient boundaries."""
    sources = chunks.set_index("chunk_id")
    questions = queries.set_index("query_id")
    records = []
    if contexts.duplicated(["query_id", "variant", "chunk_id"]).any():
        raise ValueError("Duplicate context evidence")
    for _, part in contexts.groupby(["query_id", "variant"], sort=False):
        ranks = np.sort(part.position.to_numpy(float))
        if not np.array_equal(ranks, np.arange(1, len(part) + 1)):
            raise ValueError("Context positions must be consecutive.")
    for row in contexts.to_dict("records"):
        cid, qid = row["chunk_id"], row["query_id"]
        if cid not in sources.index or qid not in questions.index:
            raise ValueError("Unresolved context identifier")
        src = sources.loc[cid]
        exact = all(
            str(src[k]) == str(row[k])
            for k in (
                "text",
                "source_url",
                "revision",
                "start",
                "end",
                "available_at",
                "patient_id",
                "encounter_id",
            )
        )
        allowed = bool(
            eligible(chunks.loc[chunks.chunk_id == cid], questions.loc[qid].to_dict()).iloc[0]
        )
        records.append(
            dict(
                query_id=qid,
                variant=row["variant"],
                chunk_id=cid,
                exact_source=exact,
                eligible=allowed,
                valid=exact and allowed,
            )
        )
    return pd.DataFrame(
        records,
        columns=["query_id", "variant", "chunk_id", "exact_source", "eligible", "valid"],
    )


# ============================ 03. verify answers =============================
def verify_answers(chunks, queries, qrels, answers, contexts):
    """Evaluate correctness and evidence independently, including missing answers."""
    if answers.duplicated(["query_id", "backend", "variant"]).any():
        raise ValueError("Duplicate answer intervention")
    if not set(answers.query_id) <= set(queries.query_id):
        raise ValueError("Unknown answer query")
    integrity = verify_context(chunks, queries, contexts)
    context_map = {}
    for (qid, variant), rows in contexts.groupby(["query_id", "variant"], sort=False):
        context_map[qid, variant] = rows.set_index("chunk_id")
    if not set(context_map) <= set(
        answers[["query_id", "variant"]].itertuples(index=False, name=None)
    ):
        raise ValueError("Context has no corresponding answer intervention.")
    valid = {
        (q, v, c): bool(ok)
        for q, v, c, ok in integrity[["query_id", "variant", "chunk_id", "valid"]].itertuples(
            index=False, name=None
        )
    }
    reference = {
        q: set(map(normalise, group.reference_claim))
        for q, group in qrels.groupby("query_id")
    }
    labels = queries.set_index("query_id")
    source_kind = chunks.source_kind.iloc[0]
    claim_rows, result = [], []
    for row in answers.to_dict("records"):
        q, variant = row["query_id"], row["variant"]
        reference_set = reference.get(q, set())
        if any(row[k] != labels.loc[q, k] for k in ("split", "group_id")):
            raise ValueError("Answer split or group differs from the query manifest.")
        claims = json.loads(row["claims_json"])
        status = row["status"]
        if status not in {
            "answered",
            "abstained",
            "invalid_json",
            "budget_failure",
            "not_generated",
        }:
            raise ValueError("Unknown stored answer status.")
        if (
            not isinstance(claims, list)
            or bool(claims) != (status == "answered")
            or any(
                not isinstance(item, dict)
                or set(item) != {"claim", "chunk_id"}
                or not all(isinstance(value, str) for value in item.values())
                or not item["claim"].strip()
                for item in claims
            )
        ):
            raise ValueError("Invalid stored claims or inconsistent answer status.")
        retrieved = context_map.get((q, variant))
        counted_tokens = int(retrieved.token_count.sum()) if retrieved is not None else 0
        if int(row["context_tokens"]) != counted_tokens:
            raise ValueError("Reported context budget differs from the stored evidence.")
        raw_answered = bool(claims) and row["status"] == "answered"
        attempted = row["status"] != "not_generated"
        seen, supported, matches = set(), 0, set()
        citation_ok, contradictions = 0, 0
        for i, claim in enumerate(claims, 1):
            text = str(claim["claim"])
            cid = str(claim["chunk_id"])
            norm = normalise(text)
            key = (q, variant, cid)
            citation = bool(valid.get(key, False))
            offsets = quote_offsets(retrieved.loc[cid, "text"], text) if citation else None
            quoted = offsets is not None
            start, end = (
                (int(retrieved.loc[cid, "start"]) + offset for offset in offsets)
                if quoted
                else (None, None)
            )
            matched = norm in reference_set
            # Controlled contradictory marker substitutions, not general NLI.
            contradicts = bool(
                source_kind == "synthetic"
                and re.search(r"\bdx\d+\b", norm)
                and any(re.search(r"\bbx\d+\b", s) for s in reference_set)
            )
            duplicate = norm in seen
            seen.add(norm)
            supported += int(quoted)
            citation_ok += int(citation)
            contradictions += int(contradicts)
            if matched:
                matches.add(norm)
            claim_rows.append(
                dict(
                    query_id=q,
                    variant=variant,
                    backend=row["backend"],
                    claim_number=i,
                    claim=text,
                    chunk_id=cid,
                    valid_citation=citation,
                    exact_quote_support=quoted,
                    support_start=start,
                    support_end=end,
                    reference_match=matched,
                    controlled_contradiction=contradicts,
                    duplicate=duplicate,
                )
            )
        correct = (
            raw_answered
            and bool(reference_set)
            and matches == reference_set
            and seen == reference_set
            and len(claims) == len(seen)
        ) or (not reference_set and row["status"] == "abstained" and not claims)
        result.append(
            dict(
                query_id=q,
                group_id=labels.loc[q, "group_id"],
                split=labels.loc[q, "split"],
                query_type=labels.loc[q, "query_type"],
                variant=variant,
                backend=row["backend"],
                attempted=attempted,
                status=row["status"],
                answered=raw_answered,
                correct=bool(correct) if attempted else np.nan,
                answerable=bool(reference_set),
                claims=len(claims),
                valid_citations=citation_ok,
                supported_claims=supported,
                unsupported_claims=len(claims) - supported,
                contradictions=contradictions,
                reference_coverage=len(matches) / len(reference_set)
                if reference_set
                else np.nan,
                quote_support_rate=supported / len(claims) if claims else np.nan,
                citation_rate=citation_ok / len(claims) if claims else np.nan,
                context_count=len(retrieved) if retrieved is not None else 0,
                context_tokens=counted_tokens,
            )
        )
    return (
        pd.DataFrame(result),
        pd.DataFrame(
            claim_rows,
            columns=[
                "query_id",
                "variant",
                "backend",
                "claim_number",
                "claim",
                "chunk_id",
                "valid_citation",
                "exact_quote_support",
                "support_start",
                "support_end",
                "reference_match",
                "controlled_contradiction",
                "duplicate",
            ],
        ),
        integrity,
    )


# =========================== 04. summarise answers ===========================
def summarise_answers(results):
    rows = []
    for (backend, variant, split), raw in results.groupby(["backend", "variant", "split"]):
        group = raw[raw.attempted]
        answered = group[group.answered]
        n_claims = int(group.claims.sum())
        rows.append(
            dict(
                backend=backend,
                variant=variant,
                split=split,
                queries=len(raw),
                attempted=len(group),
                answered=len(answered),
                failures=int(group.status.isin(["invalid_json", "budget_failure"]).sum()),
                correctness=group.correct.mean() if len(group) else np.nan,
                coverage=len(answered) / len(group) if len(group) else np.nan,
                selective_error=1 - answered.correct.astype(float).mean()
                if len(answered)
                else np.nan,
                reference_coverage=group.reference_coverage.mean(),
                claims=n_claims,
                citation_precision=group.valid_citations.sum() / n_claims
                if n_claims
                else np.nan,
                unsupported_claim_rate=group.unsupported_claims.sum() / n_claims
                if n_claims
                else np.nan,
                controlled_contradictions=int(group.contradictions.sum()),
            )
        )
    return pd.DataFrame(rows)


# ========================= 05. calibration features ==========================
def calibration_features(frame):
    """Inference-visible signals only; no use of reference coverage or labels."""
    return np.column_stack(
        [
            frame.citation_rate.fillna(0).to_numpy(float),
            frame.quote_support_rate.fillna(0).to_numpy(float),
            np.log1p(frame.claims.to_numpy(float)),
            np.log1p(frame.context_count.to_numpy(float)),
        ]
    )


# ========================= 06. selective calibration =========================
def selective_calibration(results, abstain_cost=0.3):
    """Fit correctness on Validation answered cases; apply once to Test.

    Selection uses a validation decision cost. A small or single-class
    development sample is explicitly insufficient, not silently pooled.
    """
    records, curves = [], []
    for (backend, variant), group in results.groupby(["backend", "variant"]):
        dev = group[(group.split == "validation") & group.answered].copy()
        test = group[(group.split == "test") & group.answered].copy()
        if (
            len(dev) < 10
            or dev.correct.nunique() < 2
            or dev.correct.value_counts().min() < 3
            or not len(test)
        ):
            records.append(
                dict(
                    backend=backend,
                    variant=variant,
                    status="insufficient_calibration_support",
                    validation_answered=len(dev),
                    test_answered=len(test),
                    threshold=np.nan,
                    test_brier=np.nan,
                    test_coverage=np.nan,
                    test_selective_error=np.nan,
                )
            )
            continue
        model = LogisticRegression(random_state=42).fit(
            calibration_features(dev), dev.correct.astype(int)
        )
        pv = model.predict_proba(calibration_features(dev))[:, 1]
        yv = dev.correct.to_numpy(int)
        thresholds = np.unique(np.r_[0.0, pv, 1.000001])
        losses = [np.mean(np.where(pv >= t, 1 - yv, abstain_cost)) for t in thresholds]
        threshold = float(thresholds[int(np.argmin(losses))])
        pt = model.predict_proba(calibration_features(test))[:, 1]
        yt = test.correct.to_numpy(int)
        keep = pt >= threshold
        denominator = len(group[(group.split == "test") & group.attempted])
        records.append(
            dict(
                backend=backend,
                variant=variant,
                status="exploratory_calibrated",
                validation_answered=len(dev),
                test_answered=len(test),
                threshold=threshold,
                test_brier=brier_score_loss(yt, pt),
                test_coverage=keep.sum() / denominator if denominator else np.nan,
                test_selective_error=1 - yt[keep].mean() if keep.any() else np.nan,
            )
        )
        # Descriptive test risk-coverage, not another threshold selection.
        for t in sorted(set([0.0, 0.25, 0.5, 0.75, 1.0, threshold])):
            selected = pt >= t
            curves.append(
                dict(
                    backend=backend,
                    variant=variant,
                    threshold=t,
                    coverage=selected.sum() / denominator,
                    risk=1 - yt[selected].mean() if selected.any() else np.nan,
                )
            )
    return pd.DataFrame(records), pd.DataFrame(
        curves, columns=["backend", "variant", "threshold", "coverage", "risk"]
    )


# ======================== 07. paired group bootstrap =========================
def paired_group_bootstrap(results, backend, first, second, draws=500, seed=42):
    """Paired group bootstrap of exact correctness difference (second - first)."""
    if draws < 1 or first == second:
        raise ValueError("Use two distinct variants and at least one bootstrap draw.")
    selected = results[
        (results.backend == backend)
        & (results.split == "test")
        & results.attempted
        & results.variant.isin([first, second])
    ]
    wide = selected.pivot(index=["group_id", "query_id"], columns="variant", values="correct")
    if first not in wide or second not in wide or wide[[first, second]].isna().any().any():
        raise ValueError("Incomplete paired evaluation")
    delta = (wide[second].astype(float) - wide[first].astype(float)).groupby(level=0).mean()
    if len(delta) < 2:
        raise ValueError("At least two independent groups required")
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta.to_numpy(), size=(draws, len(delta)), replace=True).mean(
        axis=1
    )
    return dict(
        backend=backend,
        first=first,
        second=second,
        groups=len(delta),
        mean_difference=float(delta.mean()),
        lower=float(np.quantile(samples, 0.025)),
        upper=float(np.quantile(samples, 0.975)),
        draws=draws,
        interpretation="exploratory; conditional on benchmark and fixed pipelines",
    )
