# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit v1 metadata and array validation; no cross-dataset identity inference."""
from __future__ import annotations

import numpy as np

SCHEMA_VERSION = "1.0"
MODALITIES = {
    "image",
    "text",
    "ehr",
    "ecg",
    "eeg",
    "motion",
    "omics",
    "spatial",
}
STATUSES = {"synthetic", "proxy", "original"}
VALUE_STATUS = {"observed", "estimated", "simulated"}
REQUIRED = {
    "schema_version",
    "source",
    "release",
    "namespace",
    "sample_id",
    "modality",
    "axes",
    "shape",
    "dtype",
    "units",
    "data_status",
    "value_status",
}


# =========================== 01. Validate Modality ===========================
def validate_modality(meta, array, mask=None):
    """Check named axes, dtype, units and an element-level validity mask."""
    missing = REQUIRED - set(meta)
    if missing:
        raise ValueError(f"Missing modality metadata: {sorted(missing)}")
    if meta["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported schema version.")
    if (
        meta["modality"] not in MODALITIES
        or meta["data_status"] not in STATUSES
    ):
        raise ValueError("Unsupported modality or data origin.")
    if meta["value_status"] not in VALUE_STATUS:
        raise ValueError("Unknown measurement status.")
    for key in ("source", "release", "namespace", "sample_id", "units"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise ValueError(f"Missing/empty {key}.")
    if (
        meta["data_status"] == "synthetic"
        and meta["value_status"] != "simulated"
    ):
        raise ValueError("Synthetic arrays must be labelled simulated.")
    arr = np.asarray(array)
    axes = list(meta["axes"])
    if (
        len(axes) != arr.ndim
        or len(set(axes)) != len(axes)
        or not all(isinstance(a, str) and a.strip() for a in axes)
        or tuple(meta["shape"]) != arr.shape
        or np.dtype(meta["dtype"]) != arr.dtype
        or arr.size == 0
    ):
        raise ValueError("Axis, shape or dtype mismatch.")
    valid = (
        np.ones(arr.shape, dtype=bool) if mask is None else np.asarray(mask)
    )
    if valid.dtype != bool or valid.shape != arr.shape:
        raise ValueError(
            "Validity mask must be boolean and match array shape."
        )
    if arr.dtype.kind in "fc" and not np.isfinite(arr[valid]).all():
        raise ValueError("Non-finite valid measurements.")
    if meta["data_status"] == "synthetic":
        allowed = {
            "ecg": {"mV", "uV"},
            "eeg": {"uV", "mV"},
            "motion": {"m/s^2", "rad/s"},
            "omics": {"count", "log1p_scaled_count"},
            "text": {"not_applicable"},
            "ehr": {"feature-specific"},
        }
        if (
            meta["modality"] in allowed
            and meta["units"] not in allowed[meta["modality"]]
        ):
            raise ValueError(
                "Unsupported unit for this synthetic representation."
            )
    if "spacing_mm" in meta:
        spacing = np.asarray(meta["spacing_mm"], float)
        if (
            spacing.shape != (arr.ndim,)
            or not np.isfinite(spacing).all()
            or (spacing <= 0).any()
            or not meta.get("frame")
        ):
            raise ValueError(
                "Physical spacing requires positive values and frame."
            )
    if "feature_units" in meta and "feature" in axes:
        if len(meta["feature_units"]) != arr.shape[axes.index("feature")]:
            raise ValueError("Per-feature unit count mismatch.")
    if "spot_ids" in meta and "spot" in axes:
        ids = meta["spot_ids"]
        if len(ids) != arr.shape[axes.index("spot")] or len(set(ids)) != len(
            ids
        ):
            raise ValueError(
                "Spot identifiers do not align with the spot axis."
            )
    if "time" in axes:
        fs = meta.get("sampling_hz")
        if not isinstance(fs, (int, float)) or not np.isfinite(fs) or fs <= 0:
            raise ValueError(
                "Regular time axis requires positive sampling_hz."
            )
        if meta.get("time_unit") != "s":
            raise ValueError("Regular time axes use seconds.")
    if "channel" in axes:
        channels = meta.get("channels", [])
        if len(channels) != arr.shape[axes.index("channel")] or len(
            set(channels)
        ) != len(channels):
            raise ValueError("Channel labels must align with channel axis.")
    if "gene" in axes:
        genes = meta.get("feature_ids", [])
        if len(genes) != arr.shape[axes.index("gene")] or len(
            set(genes)
        ) != len(genes):
            raise ValueError("Gene identifiers must align with gene axis.")
    return dict(
        sample_id=meta["sample_id"],
        modality=meta["modality"],
        elements=arr.size,
        valid_elements=int(valid.sum()),
        missing_elements=int((~valid).sum()),
        units=meta["units"],
        data_status=meta["data_status"],
    )


# ========================== 02. Synthetic Metadata ===========================
def synthetic_metadata(modality, array, axes, units, sample_id, **extra):
    """Metadata for independent, explicitly simulated teaching measurements."""
    a = np.asarray(array)
    return dict(
        schema_version=SCHEMA_VERSION,
        source="MMAI01 simulation",
        release="1.0",
        namespace="mma01_independent",
        sample_id=sample_id,
        modality=modality,
        axes=list(axes),
        shape=list(a.shape),
        dtype=str(a.dtype),
        units=units,
        data_status="synthetic",
        value_status="simulated",
        **extra,
    )
