# ==================== Presented by: Reza Saadatyar (2026) ====================
"""AnnData contracts, bounded measured-data access and inductive cell analysis."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, f1_score
from sklearn.preprocessing import StandardScaler
from assay_data import KEY, check_keys, check_counts, log_normalise, donor_split, attach_split


# ======================= 02. AnnData and Sparse Counts =======================

def to_anndata(counts, obs, genes):
    import anndata as ad
    check_keys(obs)
    if genes.gene_id.isna().any() or genes.gene_id.duplicated().any() or counts.shape != (len(obs), len(genes)):
        raise ValueError('Gene identities or matrix dimensions do not match')
    obs = obs.copy()
    obs.index = pd.Index([str(i) for i in range(len(obs))], name='row_key')
    var = genes.copy().set_index('gene_id', drop=False)
    var.index.name = 'feature_key'
    data = ad.AnnData(X=log_normalise(counts), obs=obs, var=var)
    data.layers['counts'] = check_counts(counts).astype(np.int32)
    data.uns['expression_scale'] = 'log1p(10000 * count/library_size)'
    return data


# ===================== 03. Train-fitted Representations ======================

def fit_hvg(x, train, n=48):
    """Training-only variance ranking; simple baseline, not Scanpy flavour equivalence."""
    x = sparse.csr_matrix(x)[np.asarray(train, bool)]
    if not x.shape[0]:
        raise ValueError('No training cells')
    mean = np.asarray(x.mean(0)).ravel()
    var = np.asarray(x.power(2).mean(0)).ravel() - mean ** 2
    return np.sort(np.argsort(-var, kind='stable')[:min(n, x.shape[1])])

def process_cells(data, split, n_hvg=48, seed=42, umap=True):
    # Native Scanpy library normalisation; counts remain unchanged.
    # A supported inductive transform, not a full-cohort Scanpy graph.
    """Fit feature selection, scale, PCA, k-means, UMAP on Train only."""
    import scanpy as sc
    data = data.copy()
    data.obs['split'] = attach_split(data.obs.reset_index(drop=True), split).split.to_numpy()
    keep = np.asarray(data.layers['counts'].sum(1)).ravel() > 0
    data = data[keep].copy()
    tr = data.obs.split.eq('train').to_numpy()
    if not tr.any():
        raise ValueError('No positive-library training rows')
    data.X = data.layers['counts'].astype(np.float32).copy()
    sc.pp.normalize_total(data, target_sum=10000.0)
    sc.pp.log1p(data)
    hv = fit_hvg(data.X, tr, n_hvg)
    data.var['hvg_train'] = False
    data.var.iloc[hv, data.var.columns.get_loc('hvg_train')] = True
    x = data.X[:, hv].toarray() if sparse.issparse(data.X) else np.asarray(data.X[:, hv])
    scaler = StandardScaler().fit(x[tr])
    xs = scaler.transform(x)
    pca = PCA(n_components=min(12, len(hv), tr.sum() - 1), random_state=seed).fit(xs[tr])
    z = pca.transform(xs)
    km = KMeans(n_clusters=min(3, tr.sum()), n_init=10, random_state=seed).fit(z[tr])
    cl = km.predict(z)
    data.obsm['X_pca_train'] = z
    data.obs['cluster_train'] = cl.astype(str)
    if umap:
        from umap import UMAP
        reducer = UMAP(n_neighbors=min(15, tr.sum() - 1), n_components=2, random_state=seed, transform_seed=seed, n_jobs=1).fit(z[tr])
        coords = np.empty((len(z), 2))
        coords[tr] = reducer.embedding_
        coords[~tr] = reducer.transform(z[~tr])
        data.obsm['X_umap_train'] = coords
    mapping = {c: pd.Series(data.obs.cell_type.to_numpy()[tr & (cl == c)]).mode().iloc[0] for c in np.unique(cl[tr])}
    data.obs['cluster_label'] = pd.Series(cl).map(mapping).fillna('unmapped').to_numpy()
    data.uns['hvg_gene_ids'] = data.var.gene_id.to_numpy()[hv].astype(str).tolist()
    return data


# ======================= 04. Annotation and Pseudobulk =======================

def annotation_metrics(data):
    rows = []
    for role in ['validation', 'test']:
        a = data.obs[data.obs.split.eq(role)]
        if len(a) and 'cell_type' in a:
            y = a.cell_type.astype(str)
            pred = a.cluster_label.astype(str)
            rows.append({'split': role, 'donors': a.donor_id.nunique(), 'cells': len(a), 'ARI': adjusted_rand_score(y, a.cluster_train), 'NMI': normalized_mutual_info_score(y, a.cluster_train), 'macro_f1': f1_score(y, pred, average='macro', zero_division=0)})
    return pd.DataFrame(rows)

def pseudobulk(data):
    """Sum raw counts within donor and author/generated cell category."""
    rows = []
    for (source, donor, ct), idx in data.obs.groupby(['source', 'donor_id', 'cell_type'], observed=True).indices.items():
        sums = np.asarray(data.layers['counts'][idx].sum(0)).ravel()
        rows.append(pd.DataFrame({'source': source, 'donor_id': donor, 'cell_type': ct, 'gene_id': data.var.gene_id.to_numpy(), 'count': sums, 'n_cells': len(idx)}))
    return pd.concat(rows, ignore_index=True)


# ==================== 05. Optional Measured Census Source ====================

def load_census_subset(release, dataset_id, *, max_per_donor=80, max_donors=20, seed=42):
    # Keep one assay; a union of absent genes across assays is not a count matrix.
    # Read the source dataset's feature presence row by SOMA join ID.
    # The public SOMA schema defines both axes by soma_joinid, not row position.
    # Census presence records feature inclusion, not exact biological absence.
    # A single source dataset and assay are required; no cross-panel zero filling.
    # Keep the included source panel for library totals. A zero count is not proof of biological absence.
    """Fetch bounded raw counts from ONE source dataset; no donor joins across datasets.

    Caller must establish data terms, source release and cloud permission. Census
    metadata do not imply matching to a spatial specimen or another assay.
    """
    import cellxgene_census as cx
    if not release or release in ('stable', 'latest') or (not dataset_id):
        raise ValueError('Pin a Census release and dataset ID')
    import re
    if not re.fullmatch('[0-9a-fA-F-]{36}', dataset_id):
        raise ValueError('Expected a dataset UUID')
    query = f"dataset_id == '{dataset_id}' and is_primary_data == True"
    rng = np.random.default_rng(seed)
    with cx.open_soma(census_version=release) as census:
        obs = cx.get_obs(census, 'homo_sapiens', value_filter=query, column_names=['soma_joinid', 'donor_id', 'assay', 'cell_type', 'dataset_id'])
        obs = obs[obs.donor_id.notna() & ~obs.donor_id.astype(str).str.lower().isin(['unknown', 'na', 'nan', 'not applicable', ''])]
        if obs.empty:
            raise ValueError('No eligible source donors in this release')
        assay = obs.assay.value_counts().index[0]
        obs = obs[obs.assay.eq(assay)]
        donors = np.sort(obs.donor_id.unique())
        donors = rng.choice(donors, min(len(donors), max_donors), replace=False)
        ids = np.concatenate([rng.choice(obs.loc[obs.donor_id.eq(d), 'soma_joinid'].to_numpy(), min(max_per_donor, int(obs.donor_id.eq(d).sum())), replace=False) for d in donors])
        datasets = census['census_info']['datasets'].read().concat().to_pandas()
        source_row = datasets.loc[datasets.dataset_id.eq(dataset_id), 'soma_joinid']
        if len(source_row) != 1:
            raise ValueError('Source dataset missing or ambiguous in release')
        matrix = census['census_data']['homo_sapiens'].ms['RNA']['feature_dataset_presence_matrix']
        presence = matrix.read((int(source_row.iloc[0]), slice(None))).tables().concat().to_pandas()
        present = presence.loc[presence.soma_data.astype(bool), 'soma_dim_1'].to_numpy(np.int64)
        if not len(present):
            raise ValueError('Empty source feature panel')
        a = cx.get_anndata(census, organism='homo_sapiens', X_name='raw', obs_coords=ids, obs_value_filter=query, var_coords=present)
    obs = a.obs.reset_index(drop=True)
    var = a.var.reset_index(drop=True)
    frame = pd.DataFrame({'source': 'cellxgene:' + dataset_id, 'donor_id': obs.donor_id.astype(str), 'specimen_id': 'unavailable', 'section_id': 'nonspatial', 'observation_id': obs.soma_joinid.astype(str), 'cell_type': obs.cell_type.astype(str), 'batch': 'unavailable', 'provenance': 'measured', 'assay': obs.assay.astype(str)})
    measured = np.asarray(a.X.getnnz(0) if sparse.issparse(a.X) else np.count_nonzero(a.X, axis=0)) > 0
    genes = pd.DataFrame({'gene_id': var.feature_id.astype(str), 'symbol': var.feature_name.astype(str)})
    return (to_anndata(a.X, frame, genes), {'release': release, 'dataset_id': dataset_id, 'assay': str(assay), 'genes_with_detected_counts': int(measured.sum())})
