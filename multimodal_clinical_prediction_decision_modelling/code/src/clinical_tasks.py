# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Governed synthetic clinical tasks and identifier-safe data hand-offs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupShuffleSplit

MODALITIES = ('tabular', 'image', 'ecg', 'text')
FEATURES = {m: [f'{m}_{j}' for j in range(4)] for m in MODALITIES}
MASKS = [f'{m}_available' for m in MODALITIES]
KEY = ['record_id', 'patient_id']
SOURCE = 'synthetic.mmai04.clinical'
TASK = 'synthetic_binary_24h'


# ================= 01. Task Definition and Synthetic Cohort ==================

def task_spec(seed=42):
    return dict(source=SOURCE, release='1.0', task=TASK, seed=seed,
                population='Fictional encounters; not patient records',
                unit='encounter', independent_unit='patient_id',
                index_hours=0., lookback_hours=24., horizon_hours=24.,
                binary_target='simulated event within 24 hours',
                continuous_target='simulated continuous response (arbitrary units)',
                feature_units='dimensionless synthetic representations',
                modalities=FEATURES, masks=MASKS,
                partitions=['train', 'validation', 'test'],
                primary_selection='validation average precision',
                missing_label='NaN; excluded from corresponding loss/metric')


def simulate_clinical(n_groups=360, repeats=2, seed=42, shift=0., prefix='base'):
    """One latent simulated person generates genuinely corresponding modalities.

    Time is relative to index in hours. Values measured or released outside
    the allowed interval are removed; hidden values never enter predictors.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * repeats
    person = np.repeat(rng.normal(size=(n_groups, 4)), repeats, axis=0)
    z = person + rng.normal(0, .35, (n, 4)) + shift
    group = np.repeat([f'{prefix}-p{i:05d}' for i in range(n_groups)], repeats)
    frame = pd.DataFrame({'record_id': [f'{prefix}-r{i:06d}' for i in range(n)],
                          'patient_id': group, 'index_h': 0.,
                          'site': np.where(person[:, 3] > 0, 'sim_B', 'sim_A'),
                          'source': SOURCE, 'release': '1.0', 'task': TASK})
    # Each representation carries shared and private information. The outcome
    # is generated from latent variables, never inserted into the predictors.
    private = rng.normal(size=(n, 4))
    logits = -1.65 + .85*z[:, 0] + .6*z[:, 1] + .65*private[:, 1] + .5*private[:, 2]
    y = rng.binomial(1, expit(logits)).astype(float)
    y[rng.random(n) < .035] = np.nan
    continuous = 2*z[:, 0] - .9*z[:, 2] + rng.normal(size=n)
    continuous[rng.random(n) < .04] = np.nan
    frame['target'] = y
    frame['continuous'] = continuous
    for j, mod in enumerate(MODALITIES):
        a = np.column_stack([z[:, j], z[:, (j+1)%4], private[:, j],
                             .4*z[:, j] + rng.normal(size=n)])
        a += rng.normal(0, .30, a.shape)
        measured = -rng.uniform(1, 20, n)
        available = measured + rng.uniform(0, 4, n)
        if mod != 'tabular':
            # A mixture of acquisition failure and late release.
            failure = rng.random(n) < .12
            available[rng.random(n) < .08] = rng.uniform(.1, 5)
        else:
            failure = np.zeros(n, dtype=bool)
            available = np.minimum(available, -.1)
        frame[f'{mod}_measured_h'] = measured
        frame[f'{mod}_released_h'] = available
        frame[f'{mod}_acquired'] = ~failure
        frame[FEATURES[mod]] = a
    return govern_features(frame)


# ====================== 02. Prediction-time Eligibility ======================

def govern_features(frame):
    """Enforce per-record, per-modality measurement and release boundary."""
    f = frame.copy()
    if f.record_id.isna().any() or f.patient_id.isna().any() or f.record_id.duplicated().any():
        raise ValueError('Missing or duplicate record identity.')
    if not np.isfinite(f.index_h).all():
        raise ValueError('Index time must be finite.')
    for mod in MODALITIES:
        mt, rt = f[f'{mod}_measured_h'], f[f'{mod}_released_h']
        a = f[f'{mod}_acquired']
        if not a.isin([True, False]).all():
            raise ValueError(f'Invalid acquisition flags: {mod}')
        valid = a & mt.notna() & rt.notna() & (mt >= f.index_h-24) & (mt <= rt) & (rt <= f.index_h)
        values = f[FEATURES[mod]].to_numpy(dtype=float)
        valid &= np.isfinite(values).all(axis=1)
        f[f'{mod}_available'] = valid.astype(bool)
        f.loc[~valid, FEATURES[mod]] = np.nan
    if not f.target.dropna().isin([0., 1.]).all():
        raise ValueError('Unexpected binary target; unknown is not negative.')
    return f


# =================== 03. Independent Groups and Alignment ====================

def group_split(frame, seed=42):
    """60/20/20 approximate group fractions, not exact row quotas."""
    if frame.patient_id.isna().any():
        raise ValueError('Missing independent unit.')
    idx = np.arange(len(frame))
    tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4, random_state=seed)
                    .split(idx, groups=frame.patient_id))
    va, te = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=seed+1)
                  .split(rest, groups=frame.patient_id.iloc[rest]))
    split = frame[KEY].copy()
    split['split'] = ''
    split.iloc[tr, 2] = 'train'
    split.iloc[rest[va], 2] = 'validation'
    split.iloc[rest[te], 2] = 'test'
    validate_split(split)
    return split


def validate_split(split):
    if split[KEY].isna().any().any() or split.record_id.duplicated().any():
        raise ValueError('Split identities must be unique and complete.')
    if set(split.split) != {'train', 'validation', 'test'}:
        raise ValueError('All three split roles are required.')
    if split.groupby('patient_id').split.nunique().max() != 1:
        raise ValueError('Patient overlap across partitions.')


def attach_split(cohort, split):
    validate_split(split)
    if set(cohort.record_id) != set(split.record_id):
        raise ValueError('Cohort and split record IDs differ.')
    merged = cohort.merge(split, on=KEY, validate='one_to_one', how='left')
    if len(merged) != len(cohort) or merged.split.isna().any():
        raise ValueError('Patient/record alignment failed.')
    return merged


# ======================== 04. Current-file Interfaces ========================

def load_clinical(folder):
    folder = Path(folder)
    spec = json.loads((folder/'01_clinical_task.json').read_text())
    cohort = pd.read_parquet(folder/'01_clinical_cohort.parquet')
    if spec['source'] != SOURCE or spec['task'] != TASK:
        raise ValueError('Default experiment requires the declared synthetic task.')
    if not (cohort.source.eq(spec['source']) & cohort.task.eq(spec['task']) & cohort.release.eq(spec['release'])).all():
        raise ValueError('Source/task/release mismatch.')
    checked = govern_features(cohort)
    if not checked[MASKS].equals(cohort[MASKS]):
        raise ValueError('Saved availability disagrees with timing.')
    return attach_split(checked, pd.read_parquet(folder/'01_clinical_split.parquet'))


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def save_table(path, frame):
    """Replace one owned table atomically after a successful write."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    if path.suffix == '.parquet':
        frame.to_parquet(tmp, index=False, engine='pyarrow')
    elif path.suffix == '.csv':
        frame.to_csv(tmp, index=False)
    else:
        raise ValueError(f'Unsupported table: {path}')
    tmp.replace(path)


# =================== 05. Optional Prepared Exchange Audit ====================

def inspect_prepared_exchange(table, manifest):
    """Read-only contract audit for an authorised prepared clinical exchange.

    This is not a MIMIC downloader or an endpoint harmonisation procedure.
    The producer must supply actual documented availability, units, labels,
    linkage and permission; matching shapes alone cannot establish validity.
    No patient-level records are copied into the synthetic study output.
    """
    required={'source','release','task','prediction_unit','independent_unit',
              'index_definition','horizon_hours','feature_units','provenance','label_definition'}
    if not required.issubset(manifest) or any(manifest[k] in (None,'') for k in required):
        raise ValueError('Prepared manifest lacks essential source/endpoint metadata.')
    if manifest['horizon_hours']<=0: raise ValueError('Positive horizon required.')
    for k in ['source','release','task']:
        if k not in table or not table[k].eq(manifest[k]).all():raise ValueError(f'Inconsistent exchange {k}.')
    audited=govern_features(table)
    return {'records':len(audited),'groups':audited.patient_id.nunique(),
            'known_binary_targets':int(audited.target.notna().sum()),
            'availability':{m:int(audited[f'{m}_available'].sum()) for m in MODALITIES},
            'scope':'Schema and timing audit only; no verified real-cohort compatibility.'}
