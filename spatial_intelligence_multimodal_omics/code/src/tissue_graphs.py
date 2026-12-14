# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical tissue graphs and inductive donor-level fusion in native PyTorch."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from spatial_alignment import IMAGE, GENES, PROTEIN, GROUP, validate_pairs


# ============== 02. Spatial Graphs and Neighbourhood Statistics ==============


def edges(xy, radius=76.0):
    xy = np.asarray(xy, float)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or (not np.isfinite(xy).all())
        or (radius <= 0)
    ):
        raise ValueError('Valid physical coordinates and radius required')
    pairs = (
        cKDTree(xy).query_pairs(radius, output_type='ndarray').reshape(-1, 2)
    )
    return np.concatenate([pairs, pairs[:, ::-1]], axis=0).T.astype(np.int64)


def adjacency(n, edge, device='cpu'):
    a = torch.eye(n, device=device)
    e = torch.as_tensor(edge, dtype=torch.long, device=device)
    if e.shape[0] != 2 or (
        e.numel() and (int(e.min()) < 0 or int(e.max()) >= n)
    ):
        raise ValueError('Invalid graph edges')
    a[e[0], e[1]] = 1.0
    return a


def niche_fraction(labels, edge):
    labels = np.asarray(labels)
    return (
        float(np.mean(labels[edge[0]] == labels[edge[1]]))
        if edge.shape[1]
        else np.nan
    )


def moran_i(values, edge):
    x = np.asarray(values, float)
    z = x - x.mean()
    s = float(z @ z)
    return (
        float(len(x) * np.sum(z[edge[0]] * z[edge[1]]) / (edge.shape[1] * s))
        if s > 0 and edge.shape[1]
        else np.nan
    )


# ===================== 03. Graph Identity and Partition ======================


def graph_records(frame, radius=76.0):
    validate_pairs(frame)
    result = []
    for key, g in frame.groupby(GROUP, sort=True):
        if g.split.nunique() != 1 or g.endpoint.nunique() != 1:
            raise ValueError('Inconsistent tissue partition or endpoint')
        xy = g[['x_um', 'y_um']].to_numpy()
        e = edges(xy, radius)
        result.append(
            {
                'key': list(key),
                'split': str(g.split.iloc[0]),
                'endpoint': int(g.endpoint.iloc[0]),
                'image': g[IMAGE].to_numpy(np.float32),
                'omics': g[GENES + PROTEIN].to_numpy(np.float32),
                'xy': xy.astype(np.float32),
                'edges': e,
                'spot_ids': g.observation_id.astype(str).tolist(),
                'spot_state': g.spot_state.to_numpy(),
                'composition': g.composition_proxy.to_numpy(),
                'batch': str(g.batch.iloc[0]),
            }
        )
    return result


# =============== 04. PyTorch Message Passing and Tissue Fusion ===============


class GCN(nn.Module):

    def __init__(self, dim, width):
        super().__init__()
        self.linear = nn.Linear(dim, width)

    def forward(self, x, a):
        d = a.sum(1).rsqrt()
        return self.linear(d[:, None] * a * d[None, :] @ x).relu()


class GAT(nn.Module):

    def __init__(self, dim, width):
        super().__init__()
        self.linear = nn.Linear(dim, width, bias=False)
        self.left = nn.Linear(width, 1, bias=False)
        self.right = nn.Linear(width, 1, bias=False)

    def forward(self, x, a):
        h = self.linear(x)
        score = torch.nn.functional.leaky_relu(
            self.left(h) + self.right(h).T, 0.2
        )
        score = score.masked_fill(a == 0, -torch.inf)
        return (score.softmax(1) @ h).relu()


class TissueModel(nn.Module):
    # Attention MIL pooling; weights are not cell-level biological evidence.

    def __init__(self, di, dm, mode='gcn'):
        super().__init__()
        self.mode = mode
        self.i = nn.Linear(di, 24)
        self.m = nn.Linear(dm, 24)
        self.gate = nn.Linear(48, 24)
        self.concat = nn.Linear(48, 24)
        self.position = nn.Linear(2, 24)
        self.cross = nn.MultiheadAttention(24, 4, batch_first=True)
        self.gcn = GCN(24, 24)
        self.gat = GAT(24, 24)
        self.read = nn.Linear(24, 1)
        self.head = nn.Linear(24, 1)

    def forward(self, x, y, a, xy=None):
        i = self.i(x).relu()
        m = self.m(y).relu()
        if self.mode == 'image_only':
            h = i
        elif self.mode == 'molecular_only':
            h = m
        elif self.mode == 'concat':
            h = self.concat(torch.cat([i, m], 1)).relu()
        elif self.mode == 'position_token':
            if xy is None:
                raise ValueError('Physical position tokens required')
            h = self.concat(torch.cat([i, m], 1)).relu() + self.position(
                xy / 300.0
            )
            h = (
                h
                + self.cross(h[None], h[None], h[None], need_weights=False)[0][
                    0
                ]
            )
        elif self.mode == 'cross_attention':
            h = (
                i
                + self.cross(i[None], m[None], m[None], need_weights=False)[0][
                    0
                ]
            )
        else:
            g = torch.sigmoid(self.gate(torch.cat([i, m], 1)))
            h = g * i + (1 - g) * m
        if self.mode in ('gcn', 'no_edge', 'shuffled_edge', 'small_radius'):
            h = self.gcn(h, a)
        if self.mode == 'gat':
            h = self.gat(h, a)
        p = torch.softmax(self.read(h).squeeze(1), 0)
        return self.head((p[:, None] * h).sum(0)).squeeze()


# ======================= 05. Train-fitted Graph Inputs =======================


def _scaled(records):
    train = [r for r in records if r['split'] == 'train']
    iscl = StandardScaler().fit(np.concatenate([r['image'] for r in train]))
    mscl = StandardScaler().fit(np.concatenate([r['omics'] for r in train]))
    return [
        (
            r,
            torch.tensor(iscl.transform(r['image']), dtype=torch.float32),
            torch.tensor(mscl.transform(r['omics']), dtype=torch.float32),
        )
        for r in records
    ]


def _a(r, mode, seed):
    e = r['edges']
    n = len(r['xy'])
    if mode == 'no_edge':
        e = np.empty((2, 0), int)
    elif mode == 'shuffled_edge':
        p = np.random.default_rng(seed).permutation(n)
        e = p[e]
    elif mode == 'small_radius':
        e = edges(r['xy'], 55.0)
    return adjacency(n, e)


# ===================== 06. Donor-level Model Comparison ======================

GRAPH_MODES = (
    "image_only",
    "molecular_only",
    "concat",
    "gated_MIL",
    "cross_attention",
    "position_token",
    "gcn",
    "gat",
    "no_edge",
    "shuffled_edge",
    "small_radius",
)


def prepare_graph_fits(records, *, epochs=12, seed=44):
    """Freeze modality scaling, per-candidate initialisation and epoch order."""
    items = _scaled(records)
    train = [i for i, (r, *_) in enumerate(items) if r["split"] == "train"]
    validation = [
        i for i, (r, *_) in enumerate(items) if r["split"] == "validation"
    ]
    rng = np.random.default_rng(seed)
    states, schedules = {}, {}
    # The original shared CPU random stream gives each architecture its own
    # initialisation. Save those values so rerunning a cell is order-independent.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for mode in GRAPH_MODES:
            model = TissueModel(
                items[0][1].shape[1], items[0][2].shape[1], mode
            )
            states[mode] = model.state_dict()
            schedules[mode] = [rng.permutation(train) for _ in range(epochs)]
    return items, validation, states, schedules


def _prediction(r, mode, probability):
    return {
        "source": r["key"][0],
        "donor_id": r["key"][1],
        "specimen_id": r["key"][2],
        "section_id": r["key"][3],
        "split": r["split"],
        "batch": r["batch"],
        "endpoint": r["endpoint"],
        "model": mode,
        "probability": probability,
        "prediction": int(probability >= 0.5),
        "task_id": "synthetic_spatial_organisation",
        "provenance": "simulated",
    }


def fit_graph_candidate(prepared, mode, *, seed=44):
    """Fit one graph or pooling configuration and retain its Validation checkpoint."""
    items, validation, initial_states, schedules = prepared
    with torch.random.fork_rng(devices=[]):
        model = TissueModel(items[0][1].shape[1], items[0][2].shape[1], mode)
    model.load_state_dict(initial_states[mode])
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.003)
    mats = [_a(r, mode, seed + i) for i, (r, *_) in enumerate(items)]
    best, state = float("inf"), None

    def loss_at(j):
        r, x, y = items[j]
        logits = model(x, y, mats[j], torch.tensor(r["xy"]))
        return nn.functional.binary_cross_entropy_with_logits(
            logits,
            torch.tensor(float(r["endpoint"])),
        )

    for order in schedules[mode]:
        model.train()
        for j in order:
            loss = loss_at(j)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            score = float(torch.stack([loss_at(j) for j in validation]).mean())
        if score < best:
            best = score
            state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }
    if state is None:
        raise RuntimeError("No finite graph-model Validation score.")
    model.load_state_dict(state)
    model.eval()
    rows = []
    with torch.no_grad():
        for j, (r, x, y) in enumerate(items):
            if r["split"] in ("validation", "test"):
                probability = float(
                    torch.sigmoid(model(x, y, mats[j], torch.tensor(r["xy"])))
                )
                rows.append(_prediction(r, mode, probability))
    return pd.DataFrame(rows)


def graph_baselines(prepared):
    """Use fixed nonspatial summaries as Training-fitted comparator features."""
    items = prepared[0]
    records = [r for r, _, _ in items]
    y = np.asarray([r["endpoint"] for r in records])
    split = np.asarray([r["split"] for r in records])
    features = {
        "nonspatial_mean": np.stack(
            [np.r_[i.mean(0).numpy(), m.mean(0).numpy()] for _, i, m in items]
        ),
        "composition_proxy": np.array(
            [
                [r["composition"].mean(), r["composition"].std()]
                for r in records
            ]
        ),
    }
    out = []
    for mode, x in features.items():
        model = LogisticRegression(max_iter=500).fit(
            x[split == "train"], y[split == "train"]
        )
        for j in np.flatnonzero(np.isin(split, ["validation", "test"])):
            out.append(
                _prediction(
                    records[j],
                    mode,
                    float(model.predict_proba(x[j : j + 1])[0, 1]),
                )
            )
    return pd.DataFrame(out)


def graph_benchmark(records, epochs=12, seed=44):
    """One tissue per donor in the controlled benchmark."""
    prepared = prepare_graph_fits(records, epochs=epochs, seed=seed)
    outputs = [
        fit_graph_candidate(prepared, mode, seed=seed) for mode in GRAPH_MODES
    ]
    return pd.concat([*outputs, graph_baselines(prepared)], ignore_index=True)


# ====================== 07. Evaluation and Graph Export ======================


def graph_metrics(pred):
    rows = []
    for (model, role), g in pred.groupby(['model', 'split']):
        y = g.endpoint
        p = g.probability
        rows.append(
            {
                'task_id': 'synthetic_spatial_organisation',
                'model': model,
                'split': role,
                'donors': g.donor_id.nunique(),
                'balanced_accuracy': balanced_accuracy_score(y, g.prediction),
                'macro_f1': f1_score(
                    y, g.prediction, average='macro', zero_division=0
                ),
                'AUROC': roc_auc_score(y, p) if y.nunique() > 1 else np.nan,
                'brier': np.mean((p - y) ** 2),
            }
        )
    return pd.DataFrame(rows)


def tensor_bundle(records):
    return [
        {
            'key': r['key'],
            'split': r['split'],
            'spot_ids': r['spot_ids'],
            'endpoint': r['endpoint'],
            'xy': torch.tensor(r['xy']),
            'edge_index': torch.tensor(r['edges']),
            'image': torch.tensor(r['image']),
            'omics': torch.tensor(r['omics']),
        }
        for r in records
    ]
