# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Genuine pair keys, physical coordinate transforms and cross-modal retrieval."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge
from assay_data import (
    SOURCE,
    KEY,
    check_keys,
    donor_split,
    attach_split,
    log_normalise,
)
from molecular_encoders import symmetric_nce

IMAGE = [f'image_{i:02}' for i in range(8)]
GENES = [f'SIM_SP_G{i:03}' for i in range(12)]
PROTEIN = [f'protein_{i:02}' for i in range(3)]
GROUP = ['source', 'donor_id', 'specimen_id', 'section_id']


# ===================== 02. Physical Coordinate Geometry ======================


def apply_affine(xy, matrix):
    xy = np.asarray(xy, float)
    a = np.asarray(matrix, float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or a.shape != (3, 3)
        or (not np.allclose(a[2], [0, 0, 1]))
        or (not np.isfinite(xy).all())
        or (not np.isfinite(a).all())
        or (abs(np.linalg.det(a)) < 1e-12)
    ):
        raise ValueError(
            'Finite invertible 2D affine and (n,2) x/y coordinates required'
        )
    return (np.c_[xy, np.ones(len(xy))] @ a.T)[:, :2]


def fit_affine(source, reference):
    x = np.c_[np.asarray(source, float), np.ones(len(source))]
    y = np.asarray(reference, float)
    if (
        x.shape[0] != y.shape[0]
        or y.shape[1] != 2
        or np.linalg.matrix_rank(x) < 3
    ):
        raise ValueError(
            'Three or more non-collinear matched landmarks required'
        )
    a = np.vstack([np.linalg.lstsq(x, y, rcond=None)[0].T, [0, 0, 1]])
    apply_affine(np.asarray(source), a)
    return a


# ================== 03. Controlled Matched Tissue Reference ==================


def synthetic_spots(donors=40, side=7, seed=43):
    # Both classes have almost the same composition; geometry differs.
    # Independent assay noise and image noise; neither measured in a lab.
    """Simulated assay and image descriptors derived from same latent regions.

    No raw image, biological sample or real tumour label is represented.
    Endpoint is a generated spatial organisation class, not diagnosis.
    """
    rng = np.random.default_rng(seed)
    rows = []
    w = rng.normal(size=(3, len(GENES))) * 0.6
    vi = rng.normal(size=(3, len(IMAGE)))
    grid = (
        np.stack(
            np.meshgrid(np.arange(side), np.arange(side)), axis=-1
        ).reshape(-1, 2)
        * 50.0
    )
    for d in range(donors):
        n = len(grid)
        label = d % 2
        order = rng.permutation(n)
        t = np.zeros(n, int)
        if label == 0:
            t[order[: n // 2]] = 1
        else:
            t[np.argsort(grid[:, 0] + rng.normal(0, 10, n))[: n // 2]] = 1
        comp = np.c_[t, 1 - t, rng.uniform(0, 1, n)]
        donor = rng.normal(0, 0.25, (1, 3))
        latent = comp + donor
        physical = grid + rng.normal(0, 1, (n, 2))
        theta = rng.uniform(-0.18, 0.18)
        a = np.array(
            [
                [0.5 * np.cos(theta), -0.5 * np.sin(theta), -12],
                [0.5 * np.sin(theta), 0.5 * np.cos(theta), 19],
                [0, 0, 1],
            ]
        )
        pixels = apply_affine(physical, np.linalg.inv(a))
        ref = apply_affine(pixels, a)
        raw = rng.poisson(
            np.exp(np.clip(latent @ w + 1.3 + d % 3 * 0.12, -2, 4))
        )
        norm = log_normalise(raw).toarray()
        image = latent @ vi + rng.normal(0, 0.45, (n, len(IMAGE)))
        protein = latent + rng.normal(0, 0.3, latent.shape)
        for i in range(n):
            row = dict(
                zip(
                    KEY,
                    [
                        SOURCE,
                        f'spatial_d{d:03}',
                        f'tissue_{d:03}',
                        'section_0',
                        f'spot_{i:03}',
                    ],
                )
            )
            row.update(
                x_px=pixels[i, 0],
                y_px=pixels[i, 1],
                x_um=ref[i, 0],
                y_um=ref[i, 1],
                frame='synthetic_reference_um',
                coordinate_unit='um',
                pixel_size_um=0.5,
                alignment_error_um=float(np.linalg.norm(ref[i] - physical[i])),
                image_available=True,
                assay_available=True,
                assay='simulated_RNA',
                provenance='simulated',
                batch=f'batch_{d % 3}',
                endpoint=int(label),
                spot_state=int(t[i]),
                composition_proxy=float(comp[i, 0] + rng.normal(0, 0.3)),
            )
            row.update(dict(zip(IMAGE, image[i])))
            row.update(dict(zip(GENES, norm[i])))
            row.update(dict(zip(PROTEIN, protein[i])))
            row.update(
                {f'count_{g}': int(raw[i, j]) for j, g in enumerate(GENES)}
            )
            rows.append(row)
    frame = pd.DataFrame(rows)
    check_keys(frame)
    split = donor_split(frame, seed=seed)
    return (attach_split(frame, split), split)


# ====================== 04. Pair Identity and Retrieval ======================


def validate_pairs(frame):
    check_keys(frame)
    needed = (
        IMAGE
        + GENES
        + [
            'x_um',
            'y_um',
            'image_available',
            'assay_available',
            'coordinate_unit',
            'frame',
            'split',
        ]
    )
    if (
        not set(needed).issubset(frame)
        or not np.isfinite(
            frame[IMAGE + GENES + ['x_um', 'y_um']].to_numpy()
        ).all()
    ):
        raise ValueError('Missing/invalid paired representations')
    if (
        not frame.image_available.all()
        or not frame.assay_available.all()
        or (not frame.coordinate_unit.eq('um').all())
    ):
        raise ValueError('Only valid complete physical pairs are eligible')
    if frame.groupby(['source', 'donor_id']).split.nunique().max() != 1:
        raise ValueError('Donor leakage')
    if frame.groupby(GROUP).frame.nunique().max() != 1:
        raise ValueError('Ambiguous spatial frame')


def retrieval(a, b, groups, k=(1, 5, 10)):
    """Exact spot retrieval across held-out donors; also report same-donor candidates.

    Related spots are not asserted to be biologically negative. Exact identity
    is the target, not same-phenotype matching.
    """
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-08)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-08)
    s = a @ b.T
    rows = []
    groups = np.asarray(groups)
    for direction, sim in [('image_to_RNA', s), ('RNA_to_image', s.T)]:
        for pool in ['all_held_out', 'within_donor']:
            rank = []
            chance = []
            for i in range(len(sim)):
                cand = (
                    np.flatnonzero(groups == groups[i])
                    if pool == 'within_donor'
                    else np.arange(len(sim))
                )
                order = cand[np.argsort(-sim[i, cand], kind='stable')]
                rank.append(int(np.flatnonzero(order == i)[0]) + 1)
                chance.append(len(cand))
            for kk in k:
                rows.append(
                    {
                        'direction': direction,
                        'pool': pool,
                        'metric': f'recall@{kk}',
                        'value': float(np.mean(np.asarray(rank) <= kk)),
                        'chance': float(
                            np.mean(np.minimum(kk / np.asarray(chance), 1))
                        ),
                        'n': len(rank),
                    }
                )
            rows.append(
                {
                    'direction': direction,
                    'pool': pool,
                    'metric': 'MRR',
                    'value': float(np.mean(1 / np.asarray(rank))),
                    'chance': np.nan,
                    'n': len(rank),
                }
            )
    return pd.DataFrame(rows)


# =================== 05. Cross-modal Projection Benchmark ====================


def prepare_alignment(frame):
    """Fit modality scaling on Train for every aligned representation."""
    validate_pairs(frame)
    x, y = frame[IMAGE].to_numpy(), frame[GENES].to_numpy()
    split = frame.split.to_numpy(str)
    tr = split == "train"
    return (
        StandardScaler().fit(x[tr]).transform(x),
        StandardScaler().fit(y[tr]).transform(y),
        split,
        frame.donor_id.to_numpy(str),
    )


def fit_cca_projection(prepared):
    x, y, split, _ = prepared
    tr = split == "train"
    cca = CCA(n_components=4, max_iter=1000).fit(x[tr], y[tr])
    return cca.transform(x, y)


def fit_ridge_projection(prepared):
    x, y, split, _ = prepared
    tr = split == "train"
    return Ridge(alpha=10).fit(x[tr], y[tr]).predict(x), y


def fit_dual_projection(prepared, *, epochs=12, seed=43):
    x, y, split, groups = prepared
    tr, va = split == "train", split == "validation"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ax = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 12))
    by = nn.Sequential(nn.Linear(y.shape[1], 32), nn.ReLU(), nn.Linear(32, 12))
    opt = torch.optim.AdamW(
        list(ax.parameters()) + list(by.parameters()), lr=0.003
    )
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    best = float('inf')
    state = None
    for _ in range(epochs):
        ax.train()
        by.train()
        idx = rng.permutation(np.flatnonzero(tr))
        for ix in np.array_split(idx, max(1, int(np.ceil(len(idx) / 96)))):
            if len(ix) < 2:
                continue
            allowed = torch.tensor(
                (groups[ix, None] != groups[None, ix])
                | np.eye(len(ix), dtype=bool)
            )
            loss = symmetric_nce(ax(xt[ix]), by(yt[ix]), allowed)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ax.eval()
        by.eval()
        with torch.no_grad():
            ix = np.flatnonzero(va)
            allowed = torch.tensor(
                (groups[ix, None] != groups[None, ix])
                | np.eye(len(ix), dtype=bool)
            )
            score = float(symmetric_nce(ax(xt[ix]), by(yt[ix]), allowed))
        if score < best:
            best = score
            state = (
                {k: v.detach().clone() for k, v in ax.state_dict().items()},
                {k: v.detach().clone() for k, v in by.state_dict().items()},
            )
    if state is None:
        raise RuntimeError('No finite dual-encoder validation score.')
    ax.load_state_dict(state[0])
    by.load_state_dict(state[1])
    ax.eval()
    by.eval()
    with torch.no_grad():
        u = ax(xt).numpy()
        v = by(yt).numpy()
    shuffles = {}
    for role in ("validation", "test"):
        ix = np.flatnonzero(split == role)
        shuffle = ix.copy()
        for group in np.unique(groups[ix]):
            loc = np.flatnonzero(groups[ix] == group)
            shuffle[loc] = rng.permutation(ix[loc])
        shuffles[role] = shuffle
    return (u, v), shuffles


def compare_alignment(prepared, projections, shuffled):
    """Report exact spot rankings and a within-donor shuffled correspondence."""
    _, _, split, groups = prepared
    rows = []
    for role in ("validation", "test"):
        ix = np.flatnonzero(split == role)
        runs = [(name, a[ix], b[ix]) for name, (a, b) in projections.items()]
        a, b = projections["dual_contrastive"]
        runs.append(("wrong_pair", a[ix], b[shuffled[role]]))
        for name, a, b in runs:
            result = retrieval(a, b, groups[ix])
            result["model"] = name
            result["split"] = role
            result["donors"] = len(np.unique(groups[ix]))
            rows.append(result)
    return pd.concat(rows, ignore_index=True).assign(
        task_id="spatial_exact_spot_retrieval",
        source=SOURCE,
    )


def alignment_benchmark(frame, epochs=12, seed=43):
    prepared = prepare_alignment(frame)
    dual, shuffled = fit_dual_projection(prepared, epochs=epochs, seed=seed)
    return compare_alignment(
        prepared,
        {
            "CCA": fit_cca_projection(prepared),
            "ridge_projection": fit_ridge_projection(prepared),
            "dual_contrastive": dual,
        },
        shuffled,
    )


# =================== 06. Optional Measured Spatial Source ====================


def visium_example(cache):
    """Actual matched 10x breast section, descriptive only, no donor generalisation.

    Scanpy 1.10/1.11 documents this sample; data CC BY 4.0 (10x source).
    Coordinates are full-resolution x/y pixels; image is hires scaled.
    """
    import scanpy as sc
    from pathlib import Path

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    sc.settings.datasetdir = cache
    a = sc.datasets.visium_sge(
        'V1_Breast_Cancer_Block_A_Section_1', include_hires_tiff=False
    )
    if (
        a.obs_names.has_duplicates
        or 'spatial' not in a.obsm
        or len(a.uns.get('spatial', {})) != 1
    ):
        raise ValueError('Invalid Visium identifiers or spatial metadata')
    lib = next(iter(a.uns['spatial'].values()))
    image = lib['images']['hires']
    scale = float(lib['scalefactors']['tissue_hires_scalef'])
    xy = np.asarray(a.obsm['spatial'], float) * scale
    ok = (
        np.isfinite(xy).all(1)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < image.shape[1])
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < image.shape[0])
    )
    if not ok.any():
        raise ValueError('No valid image/spot centres')
    a = a[ok].copy()
    return (a, image, xy[ok], scale)


# =================== 07. MIP10 Versioned Feature Inventory ===================


def inspect_mip10_export(folder):
    # Explicitly align by feature ID; no row-order inference.
    """Read the actual MIP10 v1 patch export as an independent inventory.

    Its current simulated source and normalised coordinates do not establish
    a match to MMAI06. A separate verified specimen/region mapping, physical
    transform, permissions and compatible split would be needed before fusion.
    This adapter never joins these independent teaching cohorts.
    """
    from pathlib import Path

    folder = Path(folder)
    m = pd.read_csv(folder / '07_feature_export_manifest.csv')
    required = {
        'feature_id',
        'level',
        'donor_id',
        'specimen_id',
        'slide_id',
        'x',
        'y',
        'coordinate_frame',
        'physical_mpp',
        'feature_file',
        'dimension',
        'source',
        'split',
        'model',
        'code_revision',
        'feature_status',
        'measurement_status',
        'schema_version',
    }
    if (
        not required.issubset(m.columns)
        or not m.schema_version.eq('MIP10-image-feature-v1').all()
    ):
        raise ValueError('Unsupported MIP10 feature contract')
    patch = m[m.level.eq('patch')].copy()
    if (
        patch.empty
        or patch.feature_id.duplicated().any()
        or (not patch.feature_file.eq('07_patch_embeddings.npz').all())
    ):
        raise ValueError('Invalid patch keys or feature file')
    with np.load(folder / '07_patch_embeddings.npz', allow_pickle=False) as a:
        ids = a['ids'].astype(str)
        z = a['embedding']
    if (
        len(set(ids)) != len(ids)
        or set(ids) != set(patch.feature_id.astype(str))
        or (not np.isfinite(z).all())
        or (z.ndim != 2)
        or (len(ids) != len(z))
        or (not patch.dimension.eq(z.shape[1]).all())
    ):
        raise ValueError('MIP patch embedding/key mismatch')
    order = {k: i for i, k in enumerate(ids)}
    z = z[[order[k] for k in patch.feature_id.astype(str)]]
    return (
        patch,
        z,
        {
            'join_status': 'unavailable: no verified same-specimen/region assay mapping',
            'physical_frame_available': bool(patch.physical_mpp.notna().all()),
            'source': sorted(patch.source.unique().tolist()),
        },
    )
