# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Donor-balanced reliability, spatial controls and provenance-aware exports."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from assay_data import KEY
from tissue_graphs import edges, moran_i


# ================== 02. Correlation and Estimate Validation ==================


def corr(a, b, kind='pearson'):
    a = np.asarray(a)
    b = np.asarray(b)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(
        (pearsonr if kind == 'pearson' else spearmanr)(a, b).statistic
    )


def validate_estimates(p):
    k = KEY + ['task_id', 'gene_id', 'model', 'split']
    if (
        p.duplicated(k).any()
        or p[k].isna().any().any()
        or (
            not set(p.estimate_state).issubset(
                {'estimated_from_simulated', 'estimated'}
            )
        )
        or (not set(p.reference_state).issubset({'simulated', 'measured'}))
    ):
        raise ValueError('Invalid molecular estimate provenance or identities')
    if p.groupby(['source', 'donor_id', 'task_id']).split.nunique().max() != 1:
        raise ValueError('Donor appears in more than one evaluation role')
    if (
        not np.isfinite(p[['reference', 'estimate', 'scale']].to_numpy()).all()
        or (p.scale <= 0).any()
    ):
        raise ValueError('Invalid predictions or uncertainty')
    available = p[['lower', 'upper']].notna()
    if (available.any(axis=1) != available.all(axis=1)).any():
        raise ValueError(
            'Interval bounds must both be present or both be missing'
        )
    f = available.all(axis=1)
    if (p.loc[f, 'lower'] > p.loc[f, 'upper']).any():
        raise ValueError('Invalid interval order')


# ======================= 03. Donor-balanced Evaluation =======================


def donor_metrics(p):
    # Per-gene within-donor correlations, never pool different gene units.
    validate_estimates(p)
    rows = []
    for k, g in p.groupby(
        ['task_id', 'source', 'donor_id', 'model', 'split', 'unit']
    ):
        e = g.estimate - g.reference
        valid = g.lower.notna() & g.upper.notna()
        covered = (g.reference >= g.lower) & (g.reference <= g.upper)
        keep = ~g.abstain
        pc = [corr(h.reference, h.estimate) for _, h in g.groupby('gene_id')]
        sc = [
            corr(h.reference, h.estimate, 'spearman')
            for _, h in g.groupby('gene_id')
        ]
        avg = lambda x: (
            float(np.mean([v for v in x if np.isfinite(v)]))
            if any(np.isfinite(x))
            else np.nan
        )
        row = dict(
            zip(['task_id', 'source', 'donor_id', 'model', 'split', 'unit'], k)
        )
        row.update(
            MAE=float(np.mean(abs(e))),
            RMSE=float(np.sqrt(np.mean(e**2))),
            gene_pearson=avg(pc),
            gene_spearman=avg(sc),
            coverage=float(covered[valid].mean()) if valid.any() else np.nan,
            joint_coverage=float(covered.all()) if valid.all() else np.nan,
            interval_width=(
                float((g.upper - g.lower)[valid].mean())
                if valid.any()
                else np.nan
            ),
            retained=float(keep.mean()),
            selective_MAE=float(abs(e[keep]).mean()) if keep.any() else np.nan,
            n=len(g),
            batch=str(g.batch.iloc[0]),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(d):
    cols = [
        'MAE',
        'RMSE',
        'gene_pearson',
        'gene_spearman',
        'coverage',
        'joint_coverage',
        'interval_width',
        'retained',
        'selective_MAE',
    ]
    out = d.groupby(
        ['task_id', 'source', 'model', 'split', 'unit'], as_index=False
    )[cols].mean()
    counts = (
        d.groupby(
            ['task_id', 'source', 'model', 'split', 'unit'], as_index=False
        )
        .donor_id.nunique()
        .rename(columns={'donor_id': 'donors'})
    )
    return out.merge(counts)


# ================ 04. Clustered Uncertainty and Spatial Null =================


def paired_bootstrap(d, task, model, baseline='ridge', draws=500, seed=46):
    a = d[(d.task_id == task) & (d.split == 'test')]
    keys = ['source', 'donor_id', 'unit']
    m = a[a.model == model]
    ref = a[a.model == baseline]
    if m.duplicated(keys).any() or ref.duplicated(keys).any():
        raise ValueError(
            'Duplicate donor/unit observations in paired comparison'
        )
    units = a.loc[a.model.isin([model, baseline]), 'unit'].unique()
    x = m.set_index(keys).MAE
    y = ref.set_index(keys).MAE
    if len(units) != 1 or set(x.index) != set(y.index) or len(x) < 2:
        return {
            'n': len(x),
            'difference': np.nan,
            'low': np.nan,
            'high': np.nan,
        }
    delta = (x - y.reindex(x.index)).to_numpy()
    rng = np.random.default_rng(seed)
    v = rng.choice(delta, (draws, len(delta)), replace=True).mean(1)
    lo, hi = np.quantile(v, [0.025, 0.975])
    return {
        'n': len(delta),
        'difference': float(delta.mean()),
        'low': float(lo),
        'high': float(hi),
    }


def spatial_null(p, draws=99, seed=46):
    """Within-section permutation of residuals; descriptive, not donor inference."""
    rng = np.random.default_rng(seed)
    rows = []
    a = p[
        (p.task_id == 'image_to_expression')
        & (p.split == 'test')
        & (p.model == 'spatial_conditional')
    ]
    for key, g in a.groupby(
        ['source', 'donor_id', 'specimen_id', 'section_id', 'gene_id']
    ):
        if g[['x_um', 'y_um']].isna().any().any():
            continue
        e = edges(g[['x_um', 'y_um']].to_numpy())
        v = (g.estimate - g.reference).to_numpy()
        obs = moran_i(v, e)
        if not np.isfinite(obs):
            continue
        null = np.array([moran_i(rng.permutation(v), e) for _ in range(draws)])
        rows.append(
            dict(
                zip(
                    [
                        'source',
                        'donor_id',
                        'specimen_id',
                        'section_id',
                        'gene_id',
                    ],
                    key,
                ),
                moran_I=obs,
                null_mean=float(np.mean(null)),
                p_descriptive=float(
                    (1 + (np.abs(null) >= abs(obs)).sum()) / (draws + 1)
                ),
            )
        )
    return pd.DataFrame(rows)


# ================= 05. Qualified Molecular Export and Query ==================


def export_features(p):
    validate_estimates(p)
    a = p[(p.split == 'test') & p.model.isin(['conditional_gaussian'])].copy()
    common = KEY + [
        'task_id',
        'gene_id',
        'unit',
        'frame',
        'coordinate_unit',
        'x_um',
        'y_um',
        'split',
        'source_release',
    ]
    measured = a[common + ['reference', 'reference_state']].rename(
        columns={'reference': 'value', 'reference_state': 'state'}
    )
    measured['method'] = 'reference'
    measured['uncertainty_scale'] = np.nan
    measured['lower'] = np.nan
    measured['upper'] = np.nan
    measured['nominal_coverage'] = np.nan
    measured['eligible'] = True
    estimated = a[
        common
        + [
            'estimate',
            'estimate_state',
            'scale',
            'lower',
            'upper',
            'nominal_coverage',
            'abstain',
            'model',
        ]
    ].rename(
        columns={
            'estimate': 'value',
            'estimate_state': 'state',
            'scale': 'uncertainty_scale',
            'model': 'method',
        }
    )
    estimated['eligible'] = ~estimated.pop('abstain')
    out = pd.concat([measured, estimated], ignore_index=True)
    out['model_version'] = '1.0'
    out['assay'] = out.task_id.map(
        {
            'image_to_expression': 'simulated RNA',
            'blood_to_tissue': 'simulated tissue RNA',
            'spectral_to_molecular': 'simulated MSI',
        }
    )
    out['qc'] = 'eligible controlled example'
    out['evidence_class'] = 'not_laboratory_evidence'
    validate_export(out)
    return out


def validate_export(frame):
    if frame.duplicated(
        KEY + ['task_id', 'gene_id', 'state', 'method']
    ).any() or not set(frame.state).issubset(
        {
            'simulated',
            'estimated_from_simulated',
            'measured',
            'estimated',
            'unavailable',
        }
    ):
        raise ValueError('Invalid evidence record')
    if (
        frame.state.str.startswith('estimated')
        & frame.evidence_class.eq('laboratory_evidence')
    ).any():
        raise ValueError('Estimated assay cannot become measured evidence')


def query_gene(frame, *, gene_id, donor_id, task_id, state):
    """Bounded structured query: exact keys; no free-form biological generation."""
    validate_export(frame)
    m = (
        (frame.gene_id == gene_id)
        & (frame.donor_id == donor_id)
        & (frame.task_id == task_id)
        & (frame.state == state)
        & frame.eligible
    )
    a = frame[m]
    if not len(a):
        return {'status': 'unavailable', 'gene_id': gene_id, 'state': state}
    if a.source.nunique() != 1 or a.unit.nunique() != 1:
        raise ValueError('Ambiguous source or units')
    return {
        'status': 'available',
        'gene_id': gene_id,
        'donor_id': donor_id,
        'source': str(a.source.iloc[0]),
        'state': state,
        'unit': str(a.unit.iloc[0]),
        'mean': float(a.value.mean()),
        'n': len(a),
        'evidence_class': str(a.evidence_class.iloc[0]),
    }


# ================== 06. Per-gene and Selective Reliability ===================


def gene_metrics(p):
    """Per-gene, donor-balanced errors; correlations computed within each donor."""
    rows = []
    for k, g in p.groupby(
        ['task_id', 'source', 'model', 'split', 'gene_id', 'unit', 'donor_id']
    ):
        row = dict(
            zip(
                [
                    'task_id',
                    'source',
                    'model',
                    'split',
                    'gene_id',
                    'unit',
                    'donor_id',
                ],
                k,
            )
        )
        row.update(
            MAE=float(abs(g.estimate - g.reference).mean()),
            pearson=corr(g.reference, g.estimate),
            spearman=corr(g.reference, g.estimate, 'spearman'),
        )
        rows.append(row)
    d = pd.DataFrame(rows)
    return d.groupby(
        ['task_id', 'source', 'model', 'split', 'gene_id', 'unit'],
        as_index=False,
    ).agg(
        MAE=('MAE', 'mean'),
        pearson=('pearson', 'mean'),
        spearman=('spearman', 'mean'),
        donors=('donor_id', 'nunique'),
    )


def risk_curve(p, coverages=(0.25, 0.5, 0.75, 1.0)):
    """Descriptive Test risk–coverage ranking, NOT a fitted operating threshold."""
    rows = []
    for (task, source, model, unit), g in p[p.split == 'test'].groupby(
        ['task_id', 'source', 'model', 'unit']
    ):
        obs = (
            g.assign(error=abs(g.estimate - g.reference))
            .groupby(KEY, as_index=False)
            .agg(error=('error', 'mean'), scale=('scale', 'mean'))
            .sort_values('scale', kind='stable')
        )
        for c in coverages:
            a = obs.iloc[: max(1, int(np.ceil(c * len(obs))))]
            rows.append(
                {
                    'task_id': task,
                    'model': model,
                    'source': source,
                    'unit': unit,
                    'retained': len(a) / len(obs),
                    'MAE_donor_balanced': float(
                        a.groupby(['source', 'donor_id']).error.mean().mean()
                    ),
                    'donors': a.donor_id.nunique(),
                }
            )
    return pd.DataFrame(rows)


# ================ 07. Synthetic Module and Enrichment Example ================


def module_stability(p):
    """Fixed synthetic gene modules: demonstrate aggregation, not pathway discovery."""
    a = p[(p.task_id == 'image_to_expression') & (p.split == 'test')].copy()
    a['module'] = a.gene_id.str.extract('(\\d+)$')[0].astype(int) // 4
    scores = a.groupby(KEY + ['model', 'module'], as_index=False).agg(
        reference=('reference', 'mean'), estimate=('estimate', 'mean')
    )
    rows = []
    for (model, module, donor), g in scores.groupby(
        ['model', 'module', 'donor_id']
    ):
        rows.append(
            {
                'model': model,
                'synthetic_module': int(module),
                'donor_id': donor,
                'MAE': float(abs(g.estimate - g.reference).mean()),
                'pearson': corr(g.reference, g.estimate),
                'status': 'synthetic fixed module, not biological pathway',
            }
        )
    return pd.DataFrame(rows)


def enrichment(selected, background, gene_sets):
    """Over-representation hypergeometric tail + BH; caller verifies GMT licence/IDs."""
    from scipy.stats import hypergeom

    background = set(background)
    selected = set(selected) & background
    if not background or not selected:
        raise ValueError(
            'Non-empty eligible gene universe and selection required'
        )
    rows = []
    for name, genes in gene_sets.items():
        g = set(genes) & background
        if not g:
            continue
        hit = len(selected & g)
        p = float(
            hypergeom.sf(hit - 1, len(background), len(g), len(selected))
        )
        rows.append({'set': name, 'overlap': hit, 'set_size': len(g), 'p': p})
    out = (
        pd.DataFrame(rows, columns=['set', 'overlap', 'set_size', 'p'])
        .sort_values('p')
        .reset_index(drop=True)
    )
    if out.empty:
        out['BH_q'] = pd.Series(dtype=float)
    else:
        out['BH_q'] = np.minimum.accumulate(
            (out.p.to_numpy() * len(out) / np.arange(1, len(out) + 1))[::-1]
        )[::-1].clip(0, 1)
    return out
