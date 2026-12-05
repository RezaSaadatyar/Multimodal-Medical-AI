# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Assay identity, sparse count mathematics and controlled molecular examples."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
SOURCE = 'synthetic.mmai06'
RELEASE = '1.0'
KEY = ['source', 'donor_id', 'specimen_id', 'section_id', 'observation_id']
ROLES = ('train', 'validation', 'calibration', 'test')


# ======================= 02. Assay Schema and Identity =======================

def schema():
    return {'version': 1, 'observation_key': KEY, 'independent_unit': ['source', 'donor_id'], 'states': ['measured', 'normalised', 'embedding', 'estimated', 'simulated', 'unavailable'], 'assays': {'RNA': {'raw_unit': 'UMI count', 'transform': 'log1p(10000 * count/library_size)'}, 'DNA': {'raw_unit': 'allele dosage 0/1/2'}, 'protein': {'raw_unit': 'assay-specific relative intensity'}, 'IR': {'axis': 'wavenumber cm^-1'}, 'MSI': {'axis': 'm/z'}}, 'missing': 'Missing assay is not a measured zero.', 'gene_identity': 'stable source feature IDs; symbols separately'}

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def check_keys(frame, keys=KEY):
    if not set(keys).issubset(frame.columns):
        raise ValueError(f'Missing identity fields: {set(keys) - set(frame.columns)}')
    if frame[keys].isna().any().any() or frame[keys].astype(str).apply(lambda x: x.str.strip().eq('')).any().any() or frame.duplicated(keys).any():
        raise ValueError('Missing or duplicate composite observation keys')


# ======================= 03. Sparse Count Mathematics ========================

def check_counts(x):
    x = sparse.csr_matrix(x, dtype=np.float64)
    if not np.isfinite(x.data).all() or np.any(x.data < 0) or np.any(x.data != np.floor(x.data)):
        raise ValueError('Expected finite non-negative integer counts')
    x.eliminate_zeros()
    return x

def qc_counts(x):
    x = check_counts(x)
    return pd.DataFrame({'library_size': np.asarray(x.sum(1)).ravel(), 'detected_features': x.getnnz(1), 'zero_fraction': 1 - x.getnnz(1) / x.shape[1]})

def log_normalise(x, scale=10000.0):
    x = check_counts(x)
    if scale <= 0:
        raise ValueError('Positive library scale required')
    totals = np.asarray(x.sum(1)).ravel()
    inv = np.divide(scale, totals, out=np.zeros_like(totals), where=totals > 0)
    out = sparse.diags(inv) @ x
    out.data = np.log1p(out.data)
    return out.tocsr().astype(np.float32)


# ===================== 04. Independent Donor Partitions ======================

def donor_split(frame, seed=42):
    """Allocate entire source/donor groups; fail on unknown donors."""
    cols = ['source', 'donor_id']
    if frame[cols].isna().any().any() or frame.donor_id.astype(str).str.lower().isin(['unknown', 'na', 'nan', '', 'not applicable']).any():
        raise ValueError('Unresolved donor identities')
    groups = frame[cols].drop_duplicates().sort_values(cols).reset_index(drop=True)
    if len(groups) < 4:
        raise ValueError('At least four distinct donors for four partition roles')
    order = np.random.default_rng(seed).permutation(len(groups))
    n = len(groups)
    sizes = [max(1, int(n * 0.15))] * 3
    groups['split'] = 'train'
    end = 0
    for role, size in zip(ROLES[1:], sizes):
        groups.loc[order[end:end + size], 'split'] = role
        end += size
    return groups

def attach_split(frame, split):
    keys = ['source', 'donor_id']
    if split.duplicated(keys).any() or not set(split.split).issubset(ROLES):
        raise ValueError('Invalid donor assignment')
    result = frame.merge(split, on=keys, how='left', validate='many_to_one', sort=False)
    if result.split.isna().any() or set(result.split) != set(ROLES):
        raise ValueError('Incomplete four-way donor partition')
    return result


# ==================== 05. Controlled Molecular Reference =====================

def synthetic_cells(donors=24, cells=72, genes=96, seed=42):
    """Three generated cell states with donor and technical variation, not real PBMCs."""
    if genes < 12:
        raise ValueError('At least 12 synthetic features')
    rng = np.random.default_rng(seed)
    rows = []
    blocks = []
    for d in range(donors):
        label = rng.integers(0, 3, cells)
        batch = np.arange(cells) % 2
        log_rate = rng.normal(-0.3, 0.35, (cells, genes)) + rng.normal(0, 0.3, (1, genes))
        for k in range(3):
            log_rate[label == k, k * 4:(k + 1) * 4] += 1.8
        log_rate[:, -8:] += batch[:, None] * 0.55
        count = rng.poisson(np.exp(log_rate) * rng.lognormal(0, 0.4, (cells, 1)))
        blocks.append(count)
        for i in range(cells):
            rows.append([SOURCE, f'cell_d{d:03}', f'pbmc_{d:03}', 'nonspatial', f'cell_{i:04}', f'state_{label[i]}', f'batch_{batch[i]}', 'simulated'])
    frame = pd.DataFrame(rows, columns=KEY + ['cell_type', 'batch', 'provenance'])
    check_keys(frame)
    var = pd.DataFrame({'gene_id': [f'SIM_G{i:04}' for i in range(genes)], 'symbol': [f'SIM{i:04}' for i in range(genes)]})
    return (check_counts(np.vstack(blocks)), frame, var)


# ========================= 06. Typed Output Storage ==========================

def save_parquet(frame, path):
    """Use a real Parquet writer; no CSV masquerading as Parquet."""
    p = Path(path)
    tmp = p.with_suffix('.parquet.tmp')
    try:
        frame.to_parquet(tmp, engine='pyarrow', index=False)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
