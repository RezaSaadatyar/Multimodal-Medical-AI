# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent imaging, physiological and molecular preparation examples."""
from __future__ import annotations

import numpy as np
from scipy import signal, sparse, ndimage


# ============================= 01. Filter Signal =============================
def filter_signal(values, fs, band, *, causal=False, order=4):
    """Bandpass along the last (time) axis; offline filtering is non-causal."""
    x = np.asarray(values, dtype=float)
    lo, hi = band
    if (
        not np.isfinite(x).all()
        or not np.isfinite(fs)
        or not 0 < lo < hi < fs / 2
    ):
        raise ValueError("Require finite signal and 0 < low < high < Nyquist.")
    sos = signal.butter(order, [lo, hi], fs=fs, btype="bandpass", output="sos")
    y = (
        signal.sosfilt(sos, x, axis=-1)
        if causal
        else signal.sosfiltfilt(sos, x, axis=-1)
    )
    return y, sos


# ========================== 02. Downsample Integer ===========================
def downsample_integer(values, factor):
    """Offline anti-aliased integer downsampling, not an online transform."""
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 1:
        raise ValueError("Positive integer downsampling factor required.")
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError(
            "Non-finite samples must be handled before resampling."
        )
    return signal.resample_poly(x, 1, factor, axis=-1)


# =========================== 03. Prepare Channels ============================
def prepare_channels(values, names, valid_channels):
    """Return zero-padded channels and explicit validity mask; zero is not observed."""
    a = np.asarray(values, dtype=float)
    valid = np.asarray(valid_channels)
    if (
        a.ndim != 2
        or len(names) != len(a)
        or len(set(names)) != len(names)
        or valid.dtype != bool
        or valid.shape != (len(a),)
    ):
        raise ValueError("Channel/time, names or mask mismatch.")
    if not np.isfinite(a[valid]).all():
        raise ValueError("Non-finite valid channel.")
    return (
        np.where(valid[:, None], a, 0.0),
        np.broadcast_to(valid[:, None], a.shape).copy(),
    )


# =========================== 04. Physical Resample ===========================
def physical_resample(image, spacing, target_spacing):
    """Axis-aligned teaching image only; return actual spacing after rounding."""
    a = np.asarray(image, dtype=float)
    old, target = np.asarray(spacing, float), np.asarray(target_spacing, float)
    if (
        a.ndim != 2
        or old.shape != (2,)
        or target.shape != (2,)
        or not np.isfinite(a).all()
        or not np.isfinite(old).all()
        or not np.isfinite(target).all()
        or np.any(old <= 0)
        or np.any(target <= 0)
    ):
        raise ValueError("Finite 2D array and positive axis spacing required.")
    shape = np.maximum(
        1, np.rint(np.asarray(a.shape) * old / target).astype(int)
    )
    result = ndimage.zoom(
        a, shape / np.asarray(a.shape), order=1, grid_mode=True, mode="nearest"
    )
    actual_spacing = np.asarray(a.shape) * old / np.asarray(result.shape)
    return result, actual_spacing


# =========================== 05. Normalise Counts ============================
def normalise_counts(counts, scale=10000.0):
    """Per-observation library-size scaling and log1p; preserve zero-library mask."""
    x = sparse.csr_matrix(counts, dtype=float)
    if (
        not np.isfinite(x.data).all()
        or (x.data < 0).any()
        or np.any(x.data != np.rint(x.data))
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(
            "Expected nonnegative integer counts and positive scale."
        )
    totals = np.asarray(x.sum(axis=1)).ravel()
    valid = totals > 0
    factors = np.divide(scale, totals, out=np.zeros_like(totals), where=valid)
    y = sparse.diags(factors) @ x
    y.data = np.log1p(y.data)
    return y.tocsr(), valid, totals


# ========================= 06. Validate Mip Features =========================
def validate_mip_features(metadata, features):
    """Optional v1 feature exchange; validates supplied arrays, not permission."""
    required = {
        "interface_version",
        "source",
        "release",
        "namespace",
        "patient_id",
        "study_id",
        "acquisition_h",
        "available_h",
        "modality",
        "frame",
        "affine",
        "units",
        "feature_names",
        "model_version",
        "processing_version",
        "quality_flags",
        "uncertainty",
        "value_status",
        "data_status",
    }
    if required - set(metadata) or metadata.get("interface_version") != "1.0":
        raise ValueError("Incomplete or incompatible MIP v1 interface.")
    for key in (
        "source",
        "release",
        "namespace",
        "patient_id",
        "study_id",
        "modality",
        "frame",
        "units",
        "model_version",
        "processing_version",
    ):
        if not isinstance(metadata[key], str) or not metadata[key].strip():
            raise ValueError(f"Missing {key}.")
    a = np.asarray(features, float)
    affine = np.asarray(metadata["affine"], float)
    names = metadata["feature_names"]
    times = np.asarray(
        [metadata["acquisition_h"], metadata["available_h"]], float
    )
    uncertainty = metadata["uncertainty"]
    if uncertainty is not None:
        uncertainty = np.asarray(uncertainty, float)
        if (
            uncertainty.shape != a.shape
            or not np.isfinite(uncertainty).all()
            or (uncertainty < 0).any()
        ):
            raise ValueError(
                "Uncertainty must be nonnegative and feature-aligned."
            )
    if (
        metadata["modality"] != "image"
        or metadata["data_status"] not in {"synthetic", "proxy", "original"}
        or (
            metadata["data_status"] == "synthetic"
            and metadata["value_status"] != "simulated"
        )
        or not isinstance(metadata["quality_flags"], list)
        or not all(
            isinstance(flag, str) and flag
            for flag in metadata["quality_flags"]
        )
        or not all(isinstance(name, str) and name for name in names)
        or a.ndim != 1
        or not len(a)
        or len(a) != len(names)
        or len(set(names)) != len(names)
        or not np.isfinite(a).all()
        or affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or abs(np.linalg.det(affine[:3, :3])) < 1e-12
        or not np.allclose(affine[3], [0, 0, 0, 1])
        or not np.isfinite(times).all()
        or times[1] < times[0]
        or metadata["value_status"]
        not in {"observed", "estimated", "simulated"}
    ):
        raise ValueError(
            "Invalid geometry, features, time or measurement status."
        )
    return a
