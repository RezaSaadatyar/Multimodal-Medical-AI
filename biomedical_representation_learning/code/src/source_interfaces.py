# ==================== Presented by: Reza Saadatyar (2026) =====================
"""Optional source-specific loaders; nothing is downloaded on import.

Real data and model caches must remain in approved ignored runtime locations.
The synthetic publication writer must never receive real record identifiers.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from representation_contracts import validate_split

MEDMNIST_RELEASE = 'zenodo:6496656'
MEDMNIST_URL = 'https://zenodo.org/records/6496656/files/pneumoniamnist.npz?download=1'
MEDMNIST_MD5 = '28209eda62fecd6e6a2d98b1501bb15f'
PTBXL_RELEASE = '1.0.3'
BIOMEDBERT_ID = 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext'
BIOMEDBERT_REVISION = '1b3e7b435092c6f65dac0650f3d06df4866d6fd4'


# ========================== 01. Image Teaching Data ===========================
def load_pneumoniamnist(root, *, download=False):
    """Read the specified official release, preserving its published splits.

    No patient IDs or physical spacing are supplied by the NPZ. The row IDs
    identify images only; patient-level separation cannot be inferred.
    """
    root = Path(root)
    path = root / 'pneumoniamnist.npz'
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f'Acquire {MEDMNIST_URL} into {path} in a permitted runtime.')
        root.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        try:
            with urlopen(MEDMNIST_URL, timeout=120) as response, temp.open('wb') as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            if hashlib.md5(temp.read_bytes()).hexdigest() != MEDMNIST_MD5:
                raise ValueError('Official MedMNIST file checksum differs.')
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    if hashlib.md5(path.read_bytes()).hexdigest() != MEDMNIST_MD5:
        raise ValueError('Official MedMNIST file checksum differs.')
    images, labels, roles, ids = [], [], [], []
    with np.load(path, allow_pickle=False) as archive:
        for raw, role in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
            x, y = archive[raw+'_images'], archive[raw+'_labels'].reshape(-1)
            if (x.ndim != 3 or x.shape[1:] != (28, 28) or x.dtype != np.uint8
                    or len(x) != len(y) or not np.isin(y, [0, 1]).all()):
                raise ValueError('Unexpected PneumoniaMNIST image or label schema.')
            images.append(x[:, None].astype(np.float32) / 255)
            labels.append(y.astype(int)); roles.extend([role]*len(y))
            ids.extend(f'{raw}:{i}' for i in range(len(y)))
    return np.concatenate(images), np.concatenate(labels), np.asarray(ids), np.asarray(roles)


def cross_partition_duplicates(x, split):
    """Count identical numerical records occurring across partitions.

    This inexpensive integrity audit is not proof of patient independence.
    """
    seen = {}
    for row, role in zip(np.asarray(x), split):
        key = hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest()
        seen.setdefault(key, set()).add(str(role))
    return sum(len(roles) > 1 for roles in seen.values())


# ========================== 02. Optional ECG Records ==========================
def load_ptbxl(root, *, limit_per_fold=None):
    """PTB-XL v1.0.3: NORM versus other diagnostic superclasses.

    Exclude records without a diagnostic superclass and ambiguous mixtures of
    NORM and abnormal superclasses. Fold 1–8 train, 9 validation, 10 test.
    This is a bounded teaching endpoint, not the published multilabel task.
    The release must already be acquired from the official PhysioNet source.
    """
    import wfdb

    root = Path(root).resolve()
    table = pd.read_csv(root/'ptbxl_database.csv', dtype={'ecg_id': str, 'patient_id': str,
                                                         'filename_lr': str})
    statements = pd.read_csv(root/'scp_statements.csv', index_col=0)
    statements.index = statements.index.astype(str)
    mapping = statements.loc[statements.diagnostic.eq(1), 'diagnostic_class'].dropna().to_dict()
    if (table.ecg_id.isna().any() or table.patient_id.isna().any()
            or table.ecg_id.duplicated().any() or not table.strat_fold.isin(range(1, 11)).all()):
        raise ValueError('Invalid PTB-XL identity or fold metadata.')
    if table.groupby('patient_id').strat_fold.nunique().max() != 1:
        raise ValueError('A patient crosses official folds.')
    labels = []
    for raw in table.scp_codes:
        codes = ast.literal_eval(raw)
        classes = {mapping[key] for key in codes if key in mapping}
        labels.append(0 if classes == {'NORM'} else 1 if classes and 'NORM' not in classes else -1)
    table = table.assign(label=labels).loc[lambda d: d.label.ge(0)]
    if limit_per_fold is not None:
        if limit_per_fold < 2:
            raise ValueError('Use at least two records per fold/class.')
        table = table.sort_values('ecg_id').groupby(['strat_fold', 'label'], group_keys=False).head(limit_per_fold)
    roles = np.where(table.strat_fold.le(8), 'train', np.where(table.strat_fold.eq(9), 'validation', 'test'))
    validate_split(table.patient_id.to_numpy(str), roles)
    expected_channels = ('I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6')
    signals = []
    for record in table.filename_lr:
        path = (root / record).resolve()
        if root not in path.parents:
            raise ValueError('Unsafe ECG path.')
        values, meta = wfdb.rdsamp(str(path))
        channels = tuple(str(v).upper() for v in meta['sig_name'])
        if (meta['fs'] != 100 or values.shape != (1000, 12) or channels != expected_channels
                or tuple(meta['units']) != ('mV',)*12 or not np.isfinite(values).all()):
            raise ValueError('Unexpected PTB-XL rate, lead order, unit or length.')
        signals.append(values.T.astype(np.float32))
    y = table.label.to_numpy(int)
    for role in ('train', 'validation', 'test'):
        if len(np.unique(y[roles == role])) != 2:
            raise ValueError(f'Insufficient class support in {role}.')
    return np.stack(signals), y, table.ecg_id.to_numpy(str), table.patient_id.to_numpy(str), roles, expected_channels


# ======================= 03. Frozen Biomedical Language =======================
def biomedical_embeddings(text, device, cache_dir, *, local_files_only=True, max_length=96):
    """Frozen local BiomedBERT; use fictional or explicitly authorised text.

    Both tokenizer and model are pinned to the same revision. No inference API.
    Padded and special tokens are excluded from the content mean.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    args = dict(revision=BIOMEDBERT_REVISION, cache_dir=str(cache_dir),
                local_files_only=local_files_only, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(BIOMEDBERT_ID, **args)
    model = AutoModel.from_pretrained(BIOMEDBERT_ID, use_safetensors=True, **args).to(device).eval()
    pooled = []
    cls = []
    with torch.inference_mode():
        for start in range(0, len(text), 16):
            batch = tokenizer(list(text[start:start+16]), padding=True, truncation=True,
                              max_length=max_length, return_tensors='pt', return_special_tokens_mask=True)
            special = batch.pop('special_tokens_mask').to(device).bool()
            batch = {key: value.to(device) for key, value in batch.items()}
            mask = batch['attention_mask'].bool() & ~special
            if not mask.any(1).all():
                raise ValueError('Empty content after biomedical tokenisation.')
            hidden = model(**batch).last_hidden_state
            pooled.append(((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy())
            cls.append(hidden[:, 0].cpu().numpy())
    return {'biomedbert_mean': np.concatenate(pooled), 'biomedbert_cls': np.concatenate(cls)}


# ======================= 04. Versioned Imaging Exchange =======================
def check_mip_exchange(metadata, features, expected, *, validate_base=None):
    """Extend the actual MMAI01 MIP v1 contract with downstream eligibility.

    Expected keys, feature order, timing, split and versions are supplied by
    the downstream task, not inferred from row order or embedding similarity.
    The existing v1 base contract requires physical geometry; missing geometry
    is rejected rather than invented. No source-specific authority is granted.
    """
    if validate_base is None:
        from multimodal_medical_data_foundations.code.src.preparation import validate_mip_features
        validate_base = validate_mip_features
    a = validate_base(metadata, features)
    keys = ('namespace', 'source', 'release', 'patient_id', 'study_id', 'units',
            'feature_names', 'frame', 'model_version', 'processing_version',
            'representation', 'pooling', 'split', 'fit_partition', 'data_status', 'value_status',
            'acquisition_h', 'available_h')
    if any(key not in expected or metadata.get(key) != expected[key] for key in keys):
        raise ValueError('MIP identity, feature order, units or encoder provenance differs.')
    if metadata['representation'] != 'pooled' or metadata['fit_partition'] != 'train':
        raise ValueError('Only train-fitted pooled v1 records are accepted here.')
    if not np.isfinite(expected['index_h']) or metadata['available_h'] > expected['index_h']:
        raise ValueError('Image representation unavailable at prediction index.')
    if metadata.get('valid') is not True:
        raise ValueError('Invalid or missing image representation.')
    return a


def load_mip_exchange(path, expected_records, *, validate_base=None):
    """Read a permitted local JSON+NPZ exchange; exact order is validated."""
    path = Path(path)
    metadata = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    with np.load(path/'features.npz', allow_pickle=False) as archive:
        features = archive['x']
    if len(metadata) != len(features) or len(metadata) != len(expected_records):
        raise ValueError('MIP metadata, sample count or downstream reference mismatch.')
    keys = [(m['namespace'], m['patient_id'], m['study_id']) for m in metadata]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate image identity.')
    return np.stack([check_mip_exchange(m, a, e, validate_base=validate_base)
                     for m, a, e in zip(metadata, features, expected_records)])


# ====================== 05. Optional MMAI01 Cohort Input ======================
def load_mmai01_cohort(folder):
    """Read the current synthetic MMAI01 06 contract, never run its producer.

    The existing source validator uses an unqualified clinical_data import.
    Import it only through the established study source path in this function;
    the three output tables remain governed by its own validation routine.
    """
    import sys
    from importlib import import_module

    upstream = Path(__file__).resolve().parents[3] / 'multimodal_medical_data_foundations/code/src'
    if not (upstream/'cohort.py').is_file():
        raise FileNotFoundError('MMAI01 source modules are not available in this checkout.')
    path = str(upstream)
    if path not in sys.path:
        sys.path.insert(0, path)
    cohort = import_module('cohort')
    if Path(cohort.__file__).resolve() != (upstream/'cohort.py').resolve():
        raise ImportError('An incompatible cohort module is already loaded.')
    manifest, tables = cohort.load_manifest(Path(folder)/'06_data_manifest.json')
    key = ['namespace', 'patient_id', 'encounter_id']
    names = [name+suffix for name in manifest['preprocessing']['features'] for suffix in ('_z', '_missing')]
    joined = tables['features'].merge(tables['cohort'][key+['outcome']], on=key, validate='one_to_one')
    x = joined[names].to_numpy(np.float32)
    groups = joined.namespace.str.cat(joined.patient_id, sep=':').to_numpy(str)
    ids = joined.namespace.str.cat(joined.encounter_id, sep=':').to_numpy(str)
    split = joined.split.to_numpy(str)
    validate_split(groups, split)
    return x, joined.outcome.to_numpy(int), ids, groups, split, names


# ======================= 06. Local Representation Cache =======================
def save_local_representations(root, folder, representations, ids, groups, split,
                               *, source, release, task, data_status, provenance):
    """Persist optional representations only under ignored data/processed.

    An explicit cache is not permission to publish. The caller supplies known
    provenance and grouping limits; no identity or physical geometry is inferred.
    """
    root, folder = Path(root).resolve(), Path(folder).resolve()
    if (root/'data/processed').resolve() not in folder.parents:
        raise ValueError('Optional features must stay in ignored processed storage.')
    ids, groups, split = map(np.asarray,(ids,groups,split))
    if (ids.dtype.kind!='U' or groups.dtype.kind!='U' or len(ids)!=len(groups)
            or len(ids)!=len(set(ids)) or not all(isinstance(v,str) and v for v in (source,release,task))
            or data_status not in {'synthetic','original','proxy'}):
        raise ValueError('Invalid cache identity or source provenance.')
    validate_split(groups,split)
    features=[]; names=[]
    for name,z in representations.items():
        z=np.asarray(z,dtype=np.float32)
        if z.ndim!=2 or len(z)!=len(ids) or not np.isfinite(z).all():
            raise ValueError('Invalid optional representation array.')
        features.append(z); names.extend(f'{name}_{i}' for i in range(z.shape[1]))
    x=np.concatenate(features,axis=1)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'features.npz',x=x,sample_id=ids,group_id=groups,split=split,valid=np.ones(x.shape,bool))
    manifest={'schema_version':'1.0','source_namespace':source,'release':release,'task_id':task,
              'data_status':data_status,'publication_permission':'not approved for publication',
              'feature_names':names,'shape':list(x.shape),'dtype':str(x.dtype),
              'units':'per-representation; see provenance; no physical geometry inferred',
              'fit_partition':'train or frozen external checkpoint as documented','provenance':provenance}
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    return manifest
