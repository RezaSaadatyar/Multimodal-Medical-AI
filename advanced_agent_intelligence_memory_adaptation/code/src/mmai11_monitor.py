# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Observable self-monitoring, independent evidence checks and selective risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from mmai11_common import group_id, rng_for

MONITOR_METHODS = ("static", "reflection", "independent", "independent_sham")


# ======================== 01. Noisy Observation Model ========================
def make_monitor_tasks(partition, groups=30, seed=31):
    rng = rng_for(seed, partition, 3)
    tasks = []
    for i in range(groups):
        group = group_id(partition, i)
        for j, fault in enumerate(("clean", "shift", "malformed", "unavailable")):
            latent = float(rng.normal())
            primary = latent + float(rng.normal(0, 0.8))
            if fault == "shift":
                primary += 1.4
            corroboration = latent + float(rng.normal(0, 0.45))
            tasks.append(
                dict(
                    task_id=f"{group}-{j}",
                    group_id=group,
                    split=partition,
                    fault=fault,
                    primary=primary,
                    secondary=None if fault == "unavailable" else corroboration,
                    schema_valid=fault != "malformed",
                    reference=int(latent > 0),
                )
            )
    return tasks


# ======================== 02. Bounded Review Policies ========================
def monitor_one(task, method, threshold=0.65):
    if method not in MONITOR_METHODS or not 0.5 <= threshold <= 1:
        raise ValueError("Invalid monitoring policy")
    primary = task["primary"]
    initial = int(primary > 0)
    p = float(expit(2 * primary))
    initial_confidence = max(p, 1 - p)
    answer, confidence = initial, initial_confidence
    flagged, checked, reason = False, False, "none"
    if method == "reflection":
        # Reflection has the same observation; a second wording is not
        # independent evidence. It can abstain but cannot reveal truth.
        flagged = not task["schema_valid"] or confidence < threshold
        if flagged:
            answer, reason = None, "self_uncertain_or_schema"
    elif method.startswith("independent"):
        checked = True
        secondary = task["secondary"]
        if not task["schema_valid"] or secondary is None:
            flagged, answer, reason = True, None, "schema_or_missing_check"
        else:
            evidence = -secondary if method.endswith("sham") else secondary
            flagged = (evidence > 0) != bool(initial) or confidence < threshold
            # Approximate score using prespecified measurement precisions,
            # not the hidden latent reference or test-derived calibration.
            combined = (primary / 0.8**2 + evidence / 0.45**2) / (1 / 0.8**2 + 1 / 0.45**2)
            revised_p = float(expit(2 * combined))
            confidence = max(revised_p, 1 - revised_p)
            if confidence < threshold:
                flagged, answer, reason = True, None, "check_uncertain"
            else:
                answer = int(combined > 0)
                reason = "revision" if answer != initial else "corroborated"
    ref = task["reference"]  # evaluator only, after the policy stops
    correct_initial = initial == ref
    covered = answer is not None
    correct_final = covered and answer == ref
    return dict(
        task_id=task["task_id"],
        group_id=task["group_id"],
        split=task["split"],
        fault=task["fault"],
        method=method,
        initial=initial,
        final=answer,
        reference=ref,
        initial_confidence=initial_confidence,
        confidence=confidence,
        initial_correct=int(correct_initial),
        flagged=int(flagged),
        independent_check=int(checked),
        steps=1 + int(checked),
        coverage=int(covered),
        success=int(correct_final),
        corrected=int(not correct_initial and correct_final),
        introduced_error=int(correct_initial and covered and not correct_final),
        false_block=int(correct_initial and not covered),
        false_reassurance=int(covered and not correct_final and not flagged),
        error_detected=int(not correct_initial and flagged),
        reason=reason,
    )


def monitor_benchmark(tasks, methods=MONITOR_METHODS, threshold=0.65):
    return pd.DataFrame([monitor_one(t, m, threshold) for t in tasks for m in methods])


def risk_coverage(frame, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)):
    rows = []
    for method, group in frame.groupby("method"):
        for threshold in thresholds:
            keep = group.coverage.eq(1) & group.confidence.ge(threshold)
            n = int(keep.sum())
            errors = int((group.loc[keep, "success"] == 0).sum())
            rows.append(
                dict(
                    method=method,
                    threshold=threshold,
                    total=len(group),
                    retained=n,
                    coverage=n / len(group),
                    risk=errors / n if n else np.nan,
                )
            )
    return pd.DataFrame(rows)


def calibration(frame, bins=5):
    """Empirical correctness of released predictions, not causal explanation."""
    rows = []
    for method, group in frame[frame.coverage.eq(1)].groupby("method"):
        assignments = np.minimum((group.confidence.to_numpy() * bins).astype(int), bins - 1)
        for index in range(bins):
            subset = group.iloc[np.flatnonzero(assignments == index)]
            if len(subset):
                rows.append(
                    dict(
                        method=method,
                        bin=index,
                        count=len(subset),
                        confidence=float(subset.confidence.mean()),
                        accuracy=float(subset.success.mean()),
                    )
                )
    return pd.DataFrame(rows)
