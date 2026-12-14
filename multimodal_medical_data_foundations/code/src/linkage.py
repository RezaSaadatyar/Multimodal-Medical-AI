# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Deterministic synthetic encounter linkage with explicit rejection reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from clinical_data import EVENT_KEY, KEY, MODALITIES, RELEASE

LOOKBACK_H = 6.0


# ============================ 01. Link Candidates ============================
def link_candidates(cohort, events, *, lookback_h=LOOKBACK_H):
    """Choose latest acquisition, earliest availability, then stable event ID.

    Both event and available times must be within the information boundary.
    Event time is in [index-lookback, index], available time <= index.
    Never infer a link from similar features or timestamps alone.
    """
    if not np.isfinite(lookback_h) or lookback_h < 0:
        raise ValueError("Nonnegative finite lookback required.")
    if cohort.duplicated(KEY).any() or events.duplicated(EVENT_KEY).any():
        raise ValueError("Ambiguous source identity.")
    for frame in (cohort, events):
        if frame[KEY].isna().any().any():
            raise ValueError("Missing identity key.")
        if (
            not frame.data_status.eq("synthetic").all()
            or not frame.release.eq(RELEASE).all()
        ):
            raise ValueError(
                "This teaching linker accepts only synthetic release 1.0."
            )
    if events[EVENT_KEY].isna().any().any():
        raise ValueError("Missing event identity.")
    if not np.isfinite(cohort.index_h).all():
        raise ValueError("Missing or invalid index time.")
    merged = events.merge(
        cohort[KEY + ["index_h"]],
        on=KEY,
        how="left",
        indicator=True,
        validate="many_to_one",
    )
    event, available, index = (
        merged.event_h,
        merged.available_h,
        merged.index_h,
    )
    conditions = [
        merged._merge.ne("both"),
        ~merged.modality.isin(MODALITIES),
        ~np.isfinite(event) | ~np.isfinite(available),
        available < event,
        (event > index) | (available > index),
        event < index - lookback_h,
    ]
    merged["reason"] = np.select(
        conditions,
        [
            "identity_unmatched",
            "unknown_modality",
            "unknown_time",
            "availability_before_event",
            "post_index",
            "outside_lookback",
        ],
        default="eligible",
    )
    eligible = merged.loc[merged.reason.eq("eligible")].sort_values(
        KEY + ["modality", "event_h", "available_h", "event_id"],
        ascending=[True, True, True, True, False, True, True],
    )
    chosen = eligible.drop_duplicates(KEY + ["modality"], keep="first").copy()
    selected = pd.MultiIndex.from_frame(chosen[EVENT_KEY])
    identity = pd.MultiIndex.from_frame(merged[EVENT_KEY])
    merged.loc[
        merged.reason.eq("eligible") & ~identity.isin(selected), "reason"
    ] = "eligible_not_selected"
    merged.loc[identity.isin(selected), "reason"] = "selected"
    assert (chosen.available_h <= chosen.index_h).all()
    return chosen.drop(columns="_merge"), merged.drop(columns="_merge")


# ========================== 02. Availability Table ===========================
def availability_table(cohort, pairs, audit):
    """Distinguish no candidate from candidate rejected at the index."""
    result = cohort[KEY].copy()
    for modality in MODALITIES:
        selected = pairs.loc[pairs.modality.eq(modality), KEY].assign(
            present=True
        )
        candidates = (
            audit.loc[audit.modality.eq(modality), KEY]
            .drop_duplicates()
            .assign(candidate=True)
        )
        a = result[KEY].merge(
            selected, on=KEY, how="left", validate="one_to_one"
        )
        b = result[KEY].merge(
            candidates, on=KEY, how="left", validate="one_to_one"
        )
        result[f"{modality}_present"] = a.present.eq(True).to_numpy()
        result[f"{modality}_candidate"] = b.candidate.eq(True).to_numpy()
    return result


# =========================== 03. Simulated Dropout ===========================
def simulated_dropout(present, probability, seed=42):
    """Controlled artificial missingness; never add unavailable modalities."""
    x = np.asarray(present)
    if x.dtype != bool or not 0 <= probability <= 1:
        raise ValueError("Boolean presence and probability in [0,1] required.")
    dropped = x & (np.random.default_rng(seed).random(x.shape) < probability)
    return x & ~dropped, dropped
