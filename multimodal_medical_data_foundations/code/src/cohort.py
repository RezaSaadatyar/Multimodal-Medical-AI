# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Grouped partitions, training-only transforms and portable synthetic manifests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from clinical_data import (
    EVENT_KEY,
    KEY,
    MODALITIES,
    NAMESPACE,
    OUTCOME_HORIZON_H,
    RELEASE,
)
from linkage import LOOKBACK_H

MANIFEST_VERSION = "1.0"


# ======================== 01. Reconcile Stage Inputs =========================
def reconcile_stage_inputs(cohort, pairs, masks):
    """Verify the stage 03/05 handoff and attach EHR values by encounter key.

    Presence refers to selected synthetic event metadata. All encounters,
    including those without labels, must have consistent availability flags.
    """
    for frame in (cohort, pairs):
        if (
            not frame.data_status.eq("synthetic").all()
            or not frame.release.eq(RELEASE).all()
            or not frame.namespace.eq(NAMESPACE).all()
            or frame[KEY].isna().any().any()
        ):
            raise ValueError(
                "Incompatible source, release or encounter identity."
            )
    if (
        cohort.duplicated(KEY).any()
        or pairs.duplicated(KEY + ["modality"]).any()
        or pairs.duplicated(EVENT_KEY).any()
        or pairs[EVENT_KEY].isna().any().any()
        or not pairs.modality.isin(MODALITIES).all()
    ):
        raise ValueError(
            "Invalid encounter, event identity or selected modality."
        )
    if not np.isfinite(cohort[["index_h", "horizon_h"]]).all().all():
        raise ValueError("Missing time boundary.")

    # Check time against the current cohort rather than trusting the saved index.
    verified = pairs.merge(
        cohort[KEY + ["index_h"]],
        on=KEY,
        how="left",
        suffixes=("_pair", "_cohort"),
        validate="many_to_one",
    )
    if (
        not np.isfinite(verified[["event_h", "available_h"]]).all().all()
        or not verified.index_h_pair.eq(verified.index_h_cohort).all()
        or not verified.event_h.ge(verified.index_h_cohort - LOOKBACK_H).all()
        or not verified.event_h.le(verified.available_h).all()
        or not verified.available_h.le(verified.index_h_cohort).all()
    ):
        raise ValueError("Incompatible or future candidate.")

    presence_columns = [f"{modality}_present" for modality in MODALITIES]
    presence = masks[KEY + presence_columns]
    if presence[KEY].isna().any().any() or not all(
        presence[column].dtype == bool for column in presence_columns
    ):
        raise ValueError(
            "Availability requires valid keys and Boolean presence."
        )
    joined = cohort.merge(
        presence,
        on=KEY,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not joined._merge.eq("both").all() or len(joined) != len(presence):
        raise ValueError("Availability keys differ from encounter keys.")
    joined = joined.drop(columns="_merge")

    # Check presence before excluding unlabelled encounters.
    for modality in MODALITIES:
        event_column = f"{modality}_event_id"
        selected = pairs.loc[pairs.modality.eq(modality), KEY + ["event_id"]]
        joined = joined.merge(
            selected.rename(columns={"event_id": event_column}),
            on=KEY,
            how="left",
            validate="one_to_one",
        )
        if (
            not joined[event_column]
            .notna()
            .eq(joined[f"{modality}_present"])
            .all()
        ):
            raise ValueError(f"Pair/presence mismatch for {modality}.")

    ehr = pairs.loc[pairs.modality.eq("ehr"), KEY + ["value", "unit"]]
    if not ehr.unit.eq("beats/min").all():
        raise ValueError("Unexpected EHR unit.")
    pulse = ehr[KEY + ["value"]].rename(columns={"value": "pulse"})
    return joined.merge(pulse, on=KEY, how="left", validate="one_to_one")


# ============================= 02. Grouped Split =============================
def grouped_split(
    frame, *, group_cols=("namespace", "patient_id"), key_cols=KEY, seed=42
):
    """Partition independent groups, targeting a 60/20/20 allocation."""
    if (
        frame.duplicated(list(key_cols)).any()
        or frame[list(group_cols)].isna().any().any()
    ):
        raise ValueError(
            "Unique encounters and complete group identities required."
        )
    groups = pd.MultiIndex.from_frame(frame[list(group_cols)]).factorize()[0]
    if len(set(groups)) < 3:
        raise ValueError(
            "At least three groups required for three partitions."
        )
    tr, rest = next(
        GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed).split(
            frame, groups=groups
        )
    )
    va, te = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.5, random_state=seed + 1
        ).split(frame.iloc[rest], groups=groups[rest])
    )
    labels = np.empty(len(frame), dtype=object)
    labels[tr], labels[rest[va]], labels[rest[te]] = (
        "train",
        "validation",
        "test",
    )
    columns = list(dict.fromkeys([*key_cols, *group_cols]))
    result = frame[columns].assign(split=labels)
    validate_split(result, group_cols=group_cols, key_cols=key_cols)
    return result


# ============================ 03. Validate Split =============================
def validate_split(
    split, *, group_cols=("namespace", "patient_id"), key_cols=KEY
):
    """Require one partition per group and one row per observation."""
    if (
        split.duplicated(list(key_cols)).any()
        or split[list(key_cols)].isna().any().any()
        or split[list(group_cols)].isna().any().any()
        or set(split.split) != {"train", "validation", "test"}
        or split.groupby(list(group_cols)).split.nunique().max() != 1
    ):
        raise ValueError("Invalid partition or independent group overlap.")


# ======================== 04. Fit Training Transform =========================
def fit_training_transform(frame, features, split):
    """Median imputation and standardisation fitted only on training rows."""
    if len(set(features)) != len(features) or not features:
        raise ValueError("Nonempty unique feature names required.")
    validate_split(split)
    joined = frame.merge(split, on=KEY, validate="one_to_one", how="left")
    if len(joined) != len(split) or joined.split.isna().any():
        raise ValueError("Feature and split keys differ.")
    x = joined[features].to_numpy(float)
    train = joined.split.eq("train").to_numpy()
    if np.isinf(x).any() or np.isnan(x[train]).all(axis=0).any():
        raise ValueError(
            "Infinite values or entirely missing training feature."
        )
    imputer = SimpleImputer(strategy="median").fit(x[train])
    scaler = StandardScaler().fit(imputer.transform(x[train]))
    result = joined[KEY + ["split"]].copy()
    z = scaler.transform(imputer.transform(x))
    for i, name in enumerate(features):
        result[name + "_z"] = z[:, i]
        result[name + "_missing"] = np.isnan(x[:, i])
    settings = dict(
        features=list(features),
        median=imputer.statistics_.tolist(),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        fit_partition="train",
    )
    return result, settings


# ============================= 05. Save Manifest =============================
def save_manifest(path, *, files, settings, seed=42):
    """Store only explicit relative current-file names and reproducibility metadata."""
    path = Path(path)
    manifest = dict(
        schema_version=MANIFEST_VERSION,
        namespace=NAMESPACE,
        source="MMAI01 fictional relational generator",
        release=RELEASE,
        data_status="synthetic",
        time_unit="h",
        observation_unit="encounter",
        independent_unit="patient",
        modalities=list(MODALITIES),
        key_columns=KEY,
        files=files,
        preprocessing=settings,
        seed=seed,
    )
    path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )
    return manifest


# ============================= 06. Load Manifest =============================
def load_manifest(path):
    """Load current, versioned synthetic dataset with key and partition checks."""
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != MANIFEST_VERSION
        or manifest.get("namespace") != NAMESPACE
        or manifest.get("release") != RELEASE
        or manifest.get("data_status") != "synthetic"
        or manifest.get("key_columns") != KEY
        or manifest.get("time_unit") != "h"
    ):
        raise ValueError("Incompatible manifest.")
    files = manifest["files"]
    if set(files) != {"cohort", "split", "features"}:
        raise ValueError("Unexpected manifest file roles.")
    tables = {}
    for role, name in files.items():
        if Path(name).name != name or not name.startswith("06_"):
            raise ValueError("Expected flat stage 06 file.")
        tables[role] = pd.read_csv(
            path.parent / name,
            dtype={
                **dict.fromkeys(KEY, str),
                "release": str,
                **{f"{modality}_event_id": str for modality in MODALITIES},
            },
        )
        if (
            tables[role].duplicated(KEY).any()
            or tables[role][KEY].isna().any().any()
        ):
            raise ValueError("Duplicate or missing sample identity.")
        if not tables[role].namespace.eq(manifest["namespace"]).all():
            raise ValueError("Wrong namespace.")
    validate_split(tables["split"])
    keys = pd.MultiIndex.from_frame(tables["cohort"][KEY])
    for role in ("split", "features"):
        other = pd.MultiIndex.from_frame(tables[role][KEY])
        if len(other) != len(keys) or not keys.difference(other).empty:
            raise ValueError("Sample sets differ.")
    fit = manifest["preprocessing"]
    names = fit["features"]
    if (
        fit.get("fit_partition") != "train"
        or not names
        or len(set(names)) != len(names)
        or any(len(fit[k]) != len(names) for k in ("median", "mean", "scale"))
        or not np.isfinite(
            np.array([fit[k] for k in ("median", "mean", "scale")])
        ).all()
        or np.any(np.asarray(fit["scale"]) <= 0)
    ):
        raise ValueError("Invalid feature/preprocessing contract.")
    for name in names:
        if not {name + "_z", name + "_missing"}.issubset(tables["features"]):
            raise ValueError("Missing transformed features.")
    expected_columns = (
        KEY
        + ["split"]
        + [
            suffix
            for name in names
            for suffix in (name + "_z", name + "_missing")
        ]
    )
    if list(tables["features"].columns) != expected_columns:
        raise ValueError("Unexpected feature order or extra columns.")
    if (
        not np.isfinite(tables["features"][[n + "_z" for n in names]])
        .all()
        .all()
    ):
        raise ValueError("Non-finite transformed features.")
    if not all(
        tables["features"][n + "_missing"].dtype == bool for n in names
    ):
        raise ValueError("Feature missingness mask must be boolean.")
    cohort = tables["cohort"]
    if (
        not cohort.data_status.eq("synthetic").all()
        or not cohort.release.eq(RELEASE).all()
        or not cohort.outcome.isin([0, 1]).all()
        or not cohort.outcome_status.eq("observed").all()
        or not np.isfinite(cohort[["index_h", "horizon_h"]]).all().all()
        or not np.isclose(
            cohort.horizon_h - cohort.index_h, OUTCOME_HORIZON_H
        ).all()
    ):
        raise ValueError("Incompatible cohort target, timing or source.")
    joined = tables["features"].merge(
        tables["split"], on=KEY, suffixes=("_feature", "_map")
    )
    if not joined.split_feature.eq(joined.split_map).all():
        raise ValueError("Feature partition differs from split map.")
    return manifest, tables
