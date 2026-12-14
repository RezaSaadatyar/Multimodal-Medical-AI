# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Known synthetic longitudinal system and availability-safe forecast windows."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HORIZONS = np.array([1.0, 3.0, 6.0])  # simulated months
FEATURES = ('state_proxy_a', 'state_proxy_b', 'state_proxy_c')
SOURCE = 'synthetic.mmai05.dynamics.v1'
KEY = ['patient_id', 'origin']


# ================================ 01. Simulate ===============================
def simulate(n=240, seed=52, shift=False):
    """Simulate noisy asynchronous measurements; reference is known, not clinical."""
    rng = np.random.default_rng(seed)
    events, reference = [], []
    origin = 12.0
    for i in range(n):
        patient = f'{seed}-{i:05d}'
        a, b, phase = (
            rng.normal(0, 0.7),
            rng.normal(0.08, 0.035),
            rng.uniform(-2, 2),
        )
        if shift:
            b += 0.12

        def state(t):
            return a + b * t + 0.4 * np.sin(t / 3 + phase)

        for j in range(3):
            times = np.sort(rng.uniform(0, 18, rng.integers(9, 18)))
            for k, t in enumerate(times):
                if rng.random() < 0.16:
                    continue
                delay = rng.uniform(0, 0.8)
                value = (
                    (1.0, -0.6, 0.8)[j] * state(t)
                    + 0.15 * j
                    + rng.normal(0, 0.18)
                )
                events.append(
                    (patient, f'{patient}-{j}-{k}', t, t + delay, j, value)
                )
        for h in HORIZONS:
            reference.append((patient, origin, h, state(origin + h)))
    return (
        pd.DataFrame(
            events,
            columns=[
                'patient_id',
                'event_id',
                'acquired',
                'available',
                'feature',
                'value',
            ],
        ),
        pd.DataFrame(reference, columns=KEY + ['horizon', 'target']),
    )


# ============================= 02. Split Patients ============================
def split_patients(ids, seed=53):
    ids = np.unique(np.asarray(ids, dtype=str))
    if len(ids) < 20:
        raise ValueError(
            'At least 20 independent simulated patients for four roles.'
        )
    ids = np.random.default_rng(seed).permutation(ids)
    cuts = [int(len(ids) * 0.55), int(len(ids) * 0.70), int(len(ids) * 0.85)]
    return pd.DataFrame(
        [
            (p, role)
            for role, block in zip(
                ('train', 'validation', 'calibration', 'test'),
                np.split(ids, cuts),
            )
            for p in block
        ],
        columns=['patient_id', 'split'],
    )


# ============================ 03. Validate Events ============================
def validate_events(events):
    required = {
        'patient_id',
        'event_id',
        'acquired',
        'available',
        'feature',
        'value',
    }
    if not required.issubset(events) or events.event_id.duplicated().any():
        raise ValueError('Event schema or identity invalid.')
    if events[list(required)].isna().any().any():
        raise ValueError('Use explicit missingness, not malformed events.')
    if not np.isfinite(events[['acquired', 'available', 'value']]).all().all():
        raise ValueError('Non-finite event.')
    if (events.available < events.acquired).any() or not events.feature.isin(
        range(3)
    ).all():
        raise ValueError('Invalid event time or feature.')


# ============================= 04. Build Windows =============================
def build_windows(events, reference, split, steps=12):
    """Grid cells represent newly released records, with explicit feature masks.

    No interpolation from the right; acquisition times can precede release.
    Each row is one patient-origin and future targets never enter x/mask/delta.
    """
    validate_events(events)
    if (
        split.patient_id.duplicated().any()
        or reference.duplicated(KEY + ['horizon']).any()
    ):
        raise ValueError('Duplicate split or forecast reference.')
    if not set(reference.patient_id).issubset(split.patient_id):
        raise ValueError('Missing patient split.')
    manifest = (
        reference[KEY]
        .drop_duplicates()
        .merge(split, on='patient_id', validate='many_to_one')
    )
    manifest = manifest.sort_values(KEY).reset_index(drop=True)
    n = len(manifest)
    x = np.zeros((n, steps, 3), dtype=np.float32)
    mask = np.zeros_like(x, dtype=bool)
    delta = np.zeros_like(x)
    target = np.full((n, len(HORIZONS)), np.nan, dtype=np.float32)
    by_patient = {p: g for p, g in events.groupby('patient_id')}
    for row, rec in enumerate(manifest.itertuples()):
        ev = by_patient.get(rec.patient_id, events.iloc[:0])
        last = np.full(3, rec.origin - steps)
        # Exactly one grid bin owns a release; left edge belongs to first bin.
        for k, edge in enumerate(
            np.arange(rec.origin - steps + 1, rec.origin + 1)
        ):
            inside = (ev.available <= edge) & (
                (ev.available >= edge - 1)
                if k == 0
                else (ev.available > edge - 1)
            )
            for j in range(3):
                eligible = ev.loc[inside & ev.feature.eq(j)].sort_values(
                    ['acquired', 'available', 'event_id']
                )
                delta[row, k, j] = edge - last[j]
                if len(eligible):
                    e = eligible.iloc[-1]
                    x[row, k, j], mask[row, k, j] = e.value, True
                    last[j] = edge
        rr = reference.loc[
            reference.patient_id.eq(rec.patient_id)
            & reference.origin.eq(rec.origin)
        ].set_index('horizon')
        target[row] = rr.target.reindex(HORIZONS).to_numpy()
    manifest['row'] = np.arange(n)
    manifest['source'] = SOURCE
    manifest['time_unit'] = 'simulated_month'
    manifest['origin_status'] = 'simulated'
    return manifest, dict(
        x=x,
        mask=mask,
        delta=delta,
        y=target,
        target_mask=np.isfinite(target),
        horizons=HORIZONS.copy(),
        patient_id=manifest.patient_id.to_numpy(dtype=str),
        origin=manifest.origin.to_numpy(),
    )


# =============================== 05. Save Stage ==============================
def save_stage(folder, manifest, arrays, split):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(folder / '01_state_manifest.parquet', index=False)
    split.to_parquet(folder / '01_longitudinal_split.parquet', index=False)
    np.savez_compressed(folder / '01_state_arrays.npz', **arrays)


# =============================== 06. Load Stage ==============================
def load_stage(folder):
    folder = Path(folder)
    m = pd.read_parquet(folder / '01_state_manifest.parquet')
    split = pd.read_parquet(folder / '01_longitudinal_split.parquet')
    with np.load(folder / '01_state_arrays.npz', allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    manifest_columns = set(KEY + ["split", "row", "source", "time_unit"])
    array_fields = {
        "patient_id",
        "origin",
        "horizons",
        "x",
        "mask",
        "delta",
        "y",
        "target_mask",
    }
    if not (
        manifest_columns <= set(m)
        and {"patient_id", "split"} <= set(split)
        and array_fields <= set(a)
    ):
        raise ValueError(
            "Missing longitudinal manifest, split or array fields."
        )
    if (
        m.duplicated(KEY).any()
        or split.patient_id.duplicated().any()
        or not np.array_equal(
            m.patient_id.to_numpy(dtype=str), a['patient_id']
        )
        or not np.array_equal(m.origin, a['origin'])
        or not np.array_equal(m.row, np.arange(len(m)))
        or not np.array_equal(a['horizons'], HORIZONS)
        or a['x'].shape != a['mask'].shape
        or a['x'].shape != a['delta'].shape
        or a['y'].shape != a['target_mask'].shape
        or len(a['x']) != len(m)
        or a['x'].ndim != 3
        or a['x'].shape[-1] != len(FEATURES)
        or a['y'].shape != (len(m), len(HORIZONS))
        or a['mask'].dtype != bool
        or a['target_mask'].dtype != bool
        or not np.isfinite(a['x'][a['mask']]).all()
        or not np.isfinite(a['delta']).all()
        or (a['delta'] < 0).any()
        or not np.isfinite(m.origin).all()
        or not m.source.eq(SOURCE).all()
        or not m.time_unit.eq('simulated_month').all()
        or not m.split.isin(
            ['train', 'validation', 'calibration', 'test']
        ).all()
        or not np.array_equal(a['target_mask'], np.isfinite(a['y']))
    ):
        raise ValueError('Incompatible longitudinal array/manifest contract.')
    check = m[['patient_id', 'split']].merge(
        split, on='patient_id', suffixes=('_m', '_s'), validate='many_to_one'
    )
    if len(check) != len(m) or not check.split_m.eq(check.split_s).all():
        raise ValueError('Split mismatch.')
    return m, a


# ============================= 07. Scale History =============================
def scale_history(a, train):
    x, mask = a['x'], a['mask']
    obs = np.where(mask[train], x[train], np.nan)
    mean, sd = np.nanmean(obs, axis=(0, 1)), np.nanstd(obs, axis=(0, 1))
    if not np.isfinite(mean).all():
        raise ValueError('Training feature has no measurements.')
    sd = np.maximum(sd, 1e-6)
    return np.where(mask, (x - mean) / sd, 0).astype(np.float32), mean, sd


# =============================== 08. Summaries ===============================
def summaries(x, mask):
    """Last value, mean, count and past-only slope for each feature."""
    out = np.zeros((len(x), 4 * x.shape[-1]))
    for i in range(len(x)):
        for j in range(x.shape[-1]):
            t = np.flatnonzero(mask[i, :, j])
            v = x[i, t, j]
            if len(t):
                out[i, 4 * j : 4 * j + 4] = [
                    v[-1],
                    v.mean(),
                    len(t),
                    np.polyfit(t, v, 1)[0] if len(t) > 1 else 0,
                ]
    return out


# ======================== 09. Inspect Mimic Demo Labs ========================
def inspect_mimic_demo_labs(path, itemids, unit_by_item):
    """Optional real-data source inspection, not a compatible forecast benchmark.

    Accept only explicitly selected item IDs with exact expected units. `storetime`
    is a documented storage timestamp proxy, not proof of clinical availability.
    Patient/encounter boundaries remain source-native. No output is published.
    """
    cols = [
        'labevent_id',
        'subject_id',
        'hadm_id',
        'itemid',
        'charttime',
        'storetime',
        'valuenum',
        'valueuom',
    ]
    lab = pd.read_csv(path, usecols=cols)
    lab = lab[lab.itemid.isin(itemids)].copy()
    if lab.labevent_id.duplicated().any():
        raise ValueError('Duplicate laboratory event.')
    lab['charttime'] = pd.to_datetime(lab.charttime, errors='coerce')
    lab['storetime'] = pd.to_datetime(lab.storetime, errors='coerce')
    lab['eligible'] = (
        lab.charttime.notna()
        & lab.storetime.notna()
        & lab.valuenum.notna()
        & lab.hadm_id.notna()
        & lab.storetime.ge(lab.charttime)
        & lab.valueuom.eq(lab.itemid.map(unit_by_item))
    )
    good = lab.loc[lab.eligible].sort_values(
        ['subject_id', 'hadm_id', 'itemid', 'charttime']
    )
    return lab.groupby('itemid').agg(
        events=('labevent_id', 'size'), eligible=('eligible', 'sum')
    ), good.groupby(['subject_id', 'hadm_id', 'itemid']).size().rename(
        'observations'
    )


# ========================== 10. Controlled Input Shifts =======================
def stress_histories(a, seed=61):
    """Hide an entire modality or create an independent parameter-shift population.

    Only the existing Test role is selected by the caller for masking; independent
    shift subjects have no role in fit or calibration. Recompute elapsed gaps.
    """
    masked = {k: v.copy() for k, v in a.items()}
    masked['mask'][:, :, 1] = False
    masked['x'][:, :, 1] = 0
    masked['delta'][:, :, 1] = np.arange(1, masked['x'].shape[1] + 1)[None, :]
    events, ref = simulate(n=60, seed=seed, shift=True)
    split = pd.DataFrame(
        {'patient_id': ref.patient_id.unique(), 'split': 'test'}
    )
    shift_manifest, shifted = build_windows(events, ref, split)
    return masked, shift_manifest, shifted
