# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent synthetic tasks and versioned numeric feature interfaces."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix


# ============================ 01. Grouped Splits =============================
def split_groups(groups, seed=42):
    """Split records by independent groups; no row-wise random partition."""
    groups = np.asarray(groups, dtype=str)
    ids = np.arange(len(groups))
    development, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                                random_state=seed).split(ids, groups=groups))
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                      random_state=seed).split(development, groups=groups[development]))
    split = np.full(len(ids), 'test', dtype='<U10')
    split[development[train]] = 'train'
    split[development[val]] = 'validation'
    validate_split(groups, split)
    return split


def validate_split(groups, split):
    if (len(groups) != len(split) or set(split) != {'train', 'validation', 'test'}
            or pd.isna(groups).any() or any(not str(g).strip() for g in groups)):
        raise ValueError('Expected aligned non-empty train, validation and test partitions.')
    table = pd.DataFrame({'group': groups, 'split': split})
    if table.groupby('group')['split'].nunique().max() != 1:
        raise ValueError('Independent group crosses partitions.')


def classification_scores(y, prediction, groups=None, *, classes=None, draws=200, seed=42):
    """Record-weighted metrics; cluster bootstrap conditional on fitted models.

    Resample complete independent groups, not their constituent records. The
    interval describes sampling variability on this evaluated population,
    not training variability or independent external validation.
    """
    y, prediction = np.asarray(y), np.asarray(prediction)
    classes = np.unique(y) if classes is None else np.asarray(classes)
    if y.shape != prediction.shape or not np.isin(y, classes).all() or not np.isin(prediction, classes).all():
        raise ValueError('Invalid label/prediction alignment.')
    if not len(y):
        raise ValueError('Empty evaluation partition.')
    matrix = confusion_matrix(y, prediction, labels=classes)
    result = {'accuracy': accuracy_score(y, prediction),
              'balanced_accuracy': balanced_accuracy_score(y, prediction),
              'macro_f1': f1_score(y, prediction, labels=classes, average='macro', zero_division=0),
              'n_records': len(y), 'class_support': json.dumps(matrix.sum(1).tolist()),
              'class_order': json.dumps(classes.tolist()), 'confusion': json.dumps(matrix.tolist())}
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(y) or pd.isna(groups).any():
            raise ValueError('Evaluation group alignment mismatch.')
        unique, inv = np.unique(groups, return_inverse=True)
        result['n_groups'] = len(unique)
        if len(unique) > 1 and draws > 0:
            lookup = {label:i for i,label in enumerate(classes)}
            blocks = np.zeros((len(unique), len(classes), len(classes)), dtype=int)
            np.add.at(blocks,(inv,[lookup[v] for v in y],[lookup[v] for v in prediction]),1)
            rng = np.random.default_rng(seed)
            cm = blocks[rng.integers(0,len(unique),(draws,len(unique)))].sum(1)
            # Exclude draws with absent reference classes; record the usable number.
            usable = (cm.sum(2)>0).all(1)
            cm = cm[usable]
            numerator = 2*np.diagonal(cm,axis1=1,axis2=2)
            denom = cm.sum(1)+cm.sum(2)
            f1 = np.divide(numerator,denom,out=np.zeros_like(numerator,dtype=float),where=denom>0).mean(1)
            result['bootstrap_usable_draws'] = len(f1)
            result['macro_f1_ci_low'], result['macro_f1_ci_high'] = np.quantile(f1,[.025,.975]) if len(f1) else (np.nan,np.nan)
    return result


# ========================= 02. Feature Data Contract =========================
def write_features(folder, stem, x, sample_ids, groups, split, names, units,
                   *, source, release, task, modality, encoder, data_kind='synthetic',
                   validity=None, configuration=None, provenance=None):
    """Write numeric pooled embeddings and metadata; never store object arrays."""
    x = np.asarray(x, dtype=np.float32)
    sample_ids, groups, split = map(lambda a: np.asarray(a, dtype=str),
                                   (sample_ids, groups, split))
    names, units = list(names), list(units)
    if (x.ndim != 2 or not np.isfinite(x).all() or x.shape != (len(sample_ids), len(names))
            or len(units) != len(names) or len(set(names)) != len(names)
            or len(set(sample_ids)) != len(sample_ids) or len(groups) != len(sample_ids)):
        raise ValueError('Invalid feature shape, identity, names or units.')
    if not all(isinstance(v, str) and v.strip() for v in (source, release, task, modality, encoder, *names, *units)):
        raise ValueError('Non-empty string provenance required, including release.')
    if data_kind != 'synthetic':
        raise ValueError('This public teaching writer accepts synthetic artefacts only.')
    if any(not v.strip() for v in sample_ids) or any(not v.strip() for v in groups):
        raise ValueError('Empty feature identity.')
    validity = np.ones(x.shape, dtype=bool) if validity is None else np.asarray(validity)
    if validity.dtype != bool or validity.shape != x.shape:
        raise ValueError('Feature validity must be boolean and feature-aligned.')
    validate_split(groups, split)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {'schema_version': '1.0', 'source_namespace': source, 'release': release,
                'task_id': task, 'modality': modality, 'encoder': encoder,
                'data_kind': data_kind, 'fit_partition': 'train', 'representation': 'pooled',
                'feature_names': names, 'units': units, 'shape': list(x.shape),
                'dtype': str(x.dtype), 'acquisition_time': None, 'available_at': None,
                'physical_frame': None, 'qc': 'finite_numeric', 'uncertainty': None,
                'observed_or_estimated': 'simulated', 'publication_permission': 'synthetic_only', 'configuration': configuration or {},
                'provenance': provenance or {}, 'validity': 'feature-aligned boolean',
                'axis_order': ['sample', 'feature']}
    np.savez_compressed(folder / f'{stem}_features.npz', x=x, sample_id=sample_ids,
                        group_id=groups, split=split, valid=validity)
    (folder / ('01_feature_manifest.json' if stem == '01' else f'{stem}_manifest.json')).write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    return manifest


def load_features(folder, stem, *, source, release, task, expected_names=None,
                  expected_units=None, expected_ids=None, expected_split=None, expected_encoder=None):
    folder = Path(folder)
    m = json.loads((folder / ('01_feature_manifest.json' if stem == '01' else f'{stem}_manifest.json')).read_text())
    if (m['schema_version'], m['source_namespace'], m['release'], m['task_id']) != ('1.0', source, release, task):
        raise ValueError('Feature schema or source mismatch.')
    with np.load(folder / f'{stem}_features.npz', allow_pickle=False) as data:
        result = {k: data[k] for k in data.files}
    x = result['x']
    if (m.get('data_kind') != 'synthetic' or m.get('publication_permission') != 'synthetic_only'
            or m.get('fit_partition') != 'train' or m.get('representation') != 'pooled'
            or m.get('axis_order') != ['sample', 'feature']
            or result['valid'].shape != x.shape or result['valid'].dtype != bool
            or len(result['group_id']) != len(x) or len(result['split']) != len(x)
            or result['sample_id'].dtype.kind != 'U' or result['group_id'].dtype.kind != 'U'
            or len(set(m['feature_names'])) != len(m['feature_names'])
            or not all(isinstance(v,str) and v.strip() for v in m['feature_names']+m['units'])
            or (expected_encoder is not None and m['encoder'] != expected_encoder)
            or (expected_names is not None and m['feature_names'] != list(expected_names))
            or (expected_units is not None and m['units'] != list(expected_units))
            or (expected_ids is not None and not np.array_equal(result['sample_id'],expected_ids))
            or (expected_split is not None and not np.array_equal(result['split'],expected_split))
            or list(x.shape) != m['shape'] or x.dtype.name != m['dtype']
            or not np.isfinite(x).all() or len(m['units']) != x.shape[1]
            or len(m['feature_names']) != x.shape[1]
            or len(result['sample_id']) != len(x) or len(set(result['sample_id'])) != len(x)):
        raise ValueError('Feature array does not match manifest.')
    validate_split(result['group_id'], result['split'])
    return result, m


# ========================= 03. Controlled Latent Data =========================
def latent_data(n_groups=120, repeats=2, seed=42):
    rng = np.random.default_rng(seed)
    latent = rng.laplace(size=(n_groups, 4))
    y = (latent[:, 0] + .6 * latent[:, 1] > 0).astype(int)
    groups = np.repeat([f'synthetic-{i:04d}' for i in range(n_groups)], repeats)
    z = np.repeat(latent, repeats, axis=0)
    x = z @ rng.normal(size=(4, 12)) + rng.normal(0, .15, (len(z), 12))
    x *= np.geomspace(1, 10, 12)
    return x, np.repeat(y, repeats), groups, z
