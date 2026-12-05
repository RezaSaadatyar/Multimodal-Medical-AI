# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit sample correspondence, group partitions and synthetic reference data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

SOURCE = 'synthetic.mmai03.latent'
TASK = 'complementary_binary_reference'
KEY = ['pair_id', 'group_id', 'split', 'source_namespace', 'release', 'task_id']


# ========================= 01. Reference and Pairing ==========================
def synthetic_pairs(n_groups=160, repeats=2, seed=42):
    """Known pairs with shared latent factors, private signals and binary target.

    The full arrays are simulated reference values, not measured clinical data.
    Availability is simulated independently of the random feature noise.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * repeats
    group = np.repeat(np.arange(n_groups), repeats)
    z = rng.normal(size=(n, 4)) + .45 * rng.normal(size=(n_groups, 4))[group]
    u, v = rng.normal(size=(2, n))
    x = np.column_stack((z @ rng.normal(size=(4, 8)), u, z[:, 0]))
    y = np.column_stack((z @ rng.normal(size=(4, 10)), v, z[:, 0]))
    x += .20 * rng.normal(size=x.shape)
    y += .20 * rng.normal(size=y.shape)
    target = (0.9*z[:, 0] + u + v + .3*rng.normal(size=n) > .5).astype(int)
    mask = rng.random((n, 2)) > .12
    frame = pd.DataFrame({'pair_id': [f'p{i:05d}' for i in range(n)],
                          'group_id': [f'g{i:04d}' for i in group],
                          'x_id': [f'x{i:05d}' for i in range(n)],
                          'y_id': [f'y{i:05d}' for i in range(n)],
                          'relevance_id': [f'p{i:05d}' for i in range(n)],
                          'source_namespace': SOURCE, 'release': '1.0',
                          'task_id': TASK, 'data_status': 'synthetic',
                          'target': target, 'x_present': mask[:, 0],
                          'y_present': mask[:, 1], 'index_h': 10.,
                          'x_available_h': 8., 'y_available_h': 9.})
    frame['split'] = group_split(frame.group_id, seed)
    return frame, x.astype('float32'), y.astype('float32')


def group_split(groups, seed=42):
    groups = np.asarray(groups)
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.4,
                                        random_state=seed).split(groups, groups=groups))
    val, test = next(GroupShuffleSplit(n_splits=1, test_size=.5,
                                      random_state=seed+1).split(rest, groups=groups[rest]))
    split = np.full(len(groups), 'train', dtype='<U10')
    split[rest[val]], split[rest[test]] = 'validation', 'test'
    return split


def validate_pairs(frame, x, y):
    required = KEY + ['x_id','y_id','relevance_id','data_status','target',
                      'x_present','y_present','index_h','x_available_h','y_available_h']
    if set(required)-set(frame):
        raise ValueError(f'Missing pair columns: {set(required)-set(frame)}')
    if frame[required].isna().any().any() or frame.empty:
        raise ValueError('Missing pair identity or metadata.')
    for col in KEY + ['x_id','y_id','relevance_id']:
        if not frame[col].astype(str).str.strip().ne('').all():
            raise ValueError('Blank identity.')
    if frame[['source_namespace','release','task_id','data_status']].drop_duplicates().shape[0] != 1:
        raise ValueError('Mixed source/task contracts.')
    if frame.pair_id.duplicated().any() or frame.x_id.duplicated().any() or frame.y_id.duplicated().any():
        raise ValueError('This experiment requires unambiguous one-to-one pairs.')
    if set(frame.split) != {'train','validation','test'} or frame.groupby('group_id').split.nunique().max()!=1:
        raise ValueError('Invalid independent partitions.')
    if frame.groupby('relevance_id').group_id.nunique().max()!=1:
        raise ValueError('A relevance set crosses independent groups.')
    if not frame.target.isin([0,1]).all():
        raise ValueError('Binary target required.')
    for a, name in [(x,'x'),(y,'y')]:
        if a.ndim!=2 or len(a)!=len(frame) or a.shape[1]==0:
            raise ValueError('Feature shape differs from pair table.')
        if not pd.api.types.is_bool_dtype(frame[name+'_present']):
            raise ValueError('Availability must be Boolean.')
        present = frame[name+'_present'].to_numpy()
        if not np.isfinite(a[present]).all():
            raise ValueError('Nonfinite observed feature.')
        if not np.isfinite(frame[['index_h',name+'_available_h']]).all().all():
            raise ValueError('Invalid time boundary.')
        if (frame.loc[present,name+'_available_h'] > frame.loc[present,'index_h']).any():
            raise ValueError('Post-index feature detected.')
    return frame


def join_features(pairs, x_keys, x, y_keys, y):
    """Key-based alignment; arrays must carry source-native record identifiers."""
    def order(keys, requested):
        keys = pd.Index(keys)
        if not keys.is_unique:
            raise ValueError('Ambiguous feature record keys.')
        ix = keys.get_indexer(requested)
        if (ix < 0).any():
            raise ValueError('Required feature keys not found.')
        return ix
    if len(x_keys)!=len(x) or len(y_keys)!=len(y):
        raise ValueError('Array and key length mismatch.')
    return x[order(x_keys,pairs.x_id)], y[order(y_keys,pairs.y_id)]


def different_group_permutation(groups, seed=42):
    """One negative per anchor, sampled independently from other groups."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    if len(np.unique(groups))<2:
        raise ValueError('Need at least two groups for negatives.')
    return np.array([rng.choice(np.flatnonzero(groups!=g)) for g in groups])


# ========================== 02. Current Data Interface =========================
def save_pairs(folder, frame, x, y):
    validate_pairs(frame,x,y)
    if frame.data_status.iloc[0]!='synthetic':
        raise ValueError('Study output is for the synthetic teaching track only.')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder/'01_pair_manifest.parquet',index=False)
    frame[KEY].to_parquet(folder/'01_pair_split.parquet',index=False)
    np.savez_compressed(folder/'01_paired_features.npz', x=x,y=y,
                        pair_id=frame.pair_id.to_numpy(str),
                        x_id=frame.x_id.to_numpy(str), y_id=frame.y_id.to_numpy(str))


def load_pairs(folder):
    folder = Path(folder)
    frame = pd.read_parquet(folder/'01_pair_manifest.parquet')
    split = pd.read_parquet(folder/'01_pair_split.parquet')
    if not frame[KEY].reset_index(drop=True).equals(split[KEY].reset_index(drop=True)):
        raise ValueError('Pair/split contract mismatch; regenerate stage 01.')
    with np.load(folder/'01_paired_features.npz',allow_pickle=False) as f:
        for key in ['pair_id','x_id','y_id']:
            if not np.array_equal(frame[key].to_numpy(str),f[key]):
                raise ValueError('Feature/key order mismatch.')
        x,y = f['x'],f['y']
    validate_pairs(frame,x,y)
    if frame.data_status.iloc[0]!='synthetic':
        raise ValueError('Default experiments require synthetic data.')
    return frame,x,y


def fit_scalers(frame,x,y,complete_only=True):
    """Fit on observed Train only, optionally the same complete-case cohort."""
    train = frame.split.eq('train').to_numpy()
    mask = frame[['x_present','y_present']].to_numpy(bool)
    sx,sy = StandardScaler(),StandardScaler()
    ix = train & (mask.all(1) if complete_only else mask[:,0])
    iy = train & (mask.all(1) if complete_only else mask[:,1])
    return sx.fit(x[ix]), sy.fit(y[iy])


def read_mmai01_linkage(folder):
    """Actual MMAI01 CSV contract; only linkage metadata, not fabricated pairs."""
    folder = Path(folder)
    keys = ['namespace','patient_id','encounter_id']
    pairs = pd.read_csv(folder/'05_pairs.csv',dtype=str)
    splits = pd.read_csv(folder/'06_split.csv',dtype=str)
    if pairs.duplicated(keys+['modality']).any() or splits.duplicated(keys).any():
        raise ValueError('Ambiguous upstream pairing or split.')
    if splits.groupby(keys[:2]).split.nunique().max()!=1:
        raise ValueError('Upstream group leakage.')
    return pairs.merge(splits[keys+['split']],on=keys,validate='many_to_one')


def read_mmai02_features(folder,stem,*,source,release,task):
    """Read actual MMAI02 manifest and NPZ; validate before any pairing."""
    folder=Path(folder)
    meta=json.loads((folder/f'{stem}_manifest.json').read_text())
    if (meta.get('schema_version'),meta.get('source_namespace'),meta.get('release'),meta.get('task_id'),meta.get('fit_partition')) != ('1.0',source,release,task,'train'):
        raise ValueError('Incompatible upstream feature provenance.')
    with np.load(folder/f'{stem}_features.npz',allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    x=d['x']; ids=d['sample_id']; groups=d['group_id']; split=d['split']
    if x.ndim!=2 or len(x)!=len(ids) or len(ids)!=len(set(ids)) or len(groups)!=len(ids) or len(split)!=len(ids) or not np.isfinite(x).all():
        raise ValueError('Invalid upstream array and key contract.')
    if pd.DataFrame({'g':groups,'s':split}).groupby('g').s.nunique().max()!=1:
        raise ValueError('Upstream group leakage.')
    return d,meta


# ========================= 03. Optional Prepared Exchange ======================
def validate_prepared_exchange(folder, *, source, release, task):
    """Inspect a permitted, already paired one-to-one feature exchange.

    The provider is responsible for source-native pairing, licence, timing,
    target definition and a documented independent split. This adapter never
    creates clinical pair keys or publishes medical-derived arrays. It returns
    local data for inspection; the six default notebooks remain synthetic.
    """
    folder=Path(folder)
    meta=json.loads((folder/'manifest.json').read_text())
    for key,value in [('schema_version','1.0'),('source_namespace',source),
                      ('release',release),('task_id',task),('fit_partition','train')]:
        if meta.get(key)!=value: raise ValueError(f'Incompatible exchange {key}.')
    if not all(meta.get(k) for k in ('x_encoder_revision','y_encoder_revision','pairing_rule','target_definition','access_terms','x_feature_names','y_feature_names','x_units','y_units')):
        raise ValueError('Exchange provenance or feature schema incomplete.')
    frame=pd.read_parquet(folder/'pairs.parquet')
    with np.load(folder/'features.npz',allow_pickle=False) as f:
        x,y=join_features(frame,f['x_id'],f['x'],f['y_id'],f['y'])
    if len(meta['x_feature_names'])!=x.shape[1] or len(meta['y_feature_names'])!=y.shape[1] or len(meta['x_units'])!=x.shape[1] or len(meta['y_units'])!=y.shape[1]:
        raise ValueError('Feature order/units do not match exchange arrays.')
    validate_pairs(frame,x,y)
    for key,value in [('source_namespace',source),('release',release),('task_id',task)]:
        if not frame[key].eq(value).all(): raise ValueError('Exchange identity differs from manifest.')
    return frame,x,y,meta


def read_mip_exchange(root,folder,expected_records):
    """Reuse MMAI02's actual MIP v1 consumer with no modification to MIP.

    Expected records must supply the downstream keys, feature order, geometry,
    units, versions, time and split. This is read-only; access is not granted.
    """
    import sys
    from importlib import import_module
    root=Path(root).resolve()
    upstream=root/'biomedical_representation_learning/code/src'
    if str(upstream) not in sys.path: sys.path.insert(0,str(upstream))
    module=import_module('source_interfaces')
    if Path(module.__file__).resolve()!=upstream/'source_interfaces.py':
        raise ImportError('Incompatible upstream module already loaded.')
    return module.load_mip_exchange(folder,expected_records)
