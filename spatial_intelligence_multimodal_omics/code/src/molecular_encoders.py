# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small PyTorch gene/value encoder; not a pretrained biological model."""

from __future__ import annotations

# ==================== 01. Imports and Research Constants =====================

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score
from scipy import sparse


# ===================== 02. Gene and Value Token Encoder ======================


class GeneValueEncoder(nn.Module):

    def __init__(self, genes, width=32, heads=4, layers=2):
        super().__init__()
        self.genes = genes
        self.tokens = nn.Embedding(genes + 1, width, padding_idx=0)
        self.values = nn.Linear(1, width)
        self.mask_token = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            2 * width,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, enable_nested_tensor=False
        )
        self.decoder = nn.Linear(width, 1)

    def forward(self, values, gene_ids=None, masked=None):
        if gene_ids is None:
            gene_ids = (
                torch.arange(1, self.genes + 1, device=values.device)
                .expand_as(values)
                .long()
            )
        valid = gene_ids.ne(0)
        if not torch.all(valid.any(1)):
            raise ValueError('Every cell needs at least one valid gene token')
        masked = torch.zeros_like(valid) if masked is None else masked & valid
        h = self.values(values.masked_fill(masked | ~valid, 0).unsqueeze(-1))
        h = torch.where(
            masked.unsqueeze(-1), self.mask_token, h
        ) + self.tokens(gene_ids)
        h = self.encoder(h, src_key_padding_mask=~valid)
        pooled = (h * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        return (pooled, self.decoder(h).squeeze(-1))


# =================== 03. Masked and Contrastive Objectives ===================


def masked_loss(pred, target, mask):
    if not mask.any():
        raise ValueError('No observed masked targets')
    return F.mse_loss(pred[mask], target[mask])


def symmetric_nce(a, b, allowed=None, temp=0.15):
    if len(a) < 2:
        raise ValueError('Contrastive batch requires multiple records')
    logits = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / temp
    if allowed is not None:
        if not allowed.diagonal().all():
            raise ValueError('Positive missing from candidate mask')
        logits = logits.masked_fill(~allowed, -torch.inf)
    target = torch.arange(len(a), device=a.device)
    return (
        F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
    ) / 2


# =================== 04. Train-only Representation Fitting ===================


def train_encoder(x, groups, tr, va, epochs=8, seed=42, device='cpu'):
    # Other cells from the same donor are excluded as ambiguous negatives.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    groups = np.asarray(groups)
    model = GeneValueEncoder(x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    history = []
    best = float('inf')
    state = None
    train_idx = np.flatnonzero(tr)
    val_idx = np.flatnonzero(va)
    for epoch in range(epochs):
        model.train()
        losses = []
        for ix in np.array_split(
            rng.permutation(train_idx),
            max(1, int(np.ceil(len(train_idx) / 64))),
        ):
            if len(ix) < 2:
                continue
            v = x[ix].to(device)
            m = torch.rand_like(v) < 0.2
            m[:, 0] = True
            z, p = model(v, masked=m)
            z2, _ = model(v, masked=torch.rand_like(v) < 0.2)
            allowed = torch.as_tensor(
                (groups[ix, None] != groups[None, ix])
                | np.eye(len(ix), dtype=bool),
                device=device,
            )
            loss = masked_loss(p, v, m) + 0.1 * symmetric_nce(z, z2, allowed)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        vals = []
        with torch.no_grad():
            for ix in np.array_split(
                val_idx, max(1, int(np.ceil(len(val_idx) / 64)))
            ):
                v = x[ix].to(device)
                m = torch.zeros_like(v, dtype=torch.bool)
                m[:, ::5] = True
                _, p = model(v, masked=m)
                vals.append((float(masked_loss(p, v, m)), len(ix)))
        score = sum((a * b for a, b in vals)) / sum((b for a, b in vals))
        history.append(
            {
                'epoch': epoch + 1,
                'train_loss': float(np.mean(losses)),
                'validation_masked_mse': score,
            }
        )
        if score < best:
            best = score
            state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
    model.load_state_dict(state)
    return (model, pd.DataFrame(history))


# =================== 05. Frozen Representation and Probes ====================


def embed(model, x, device='cpu'):
    model.eval()
    with torch.no_grad():
        return np.concatenate(
            [
                model(torch.as_tensor(v, dtype=torch.float32, device=device))[
                    0
                ]
                .cpu()
                .numpy()
                for v in np.array_split(x, max(1, int(np.ceil(len(x) / 128))))
            ]
        )


def probe(z, y, split, name):
    tr = split == 'train'
    clf = LogisticRegression(max_iter=500, class_weight='balanced').fit(
        z[tr], y[tr]
    )
    rows = []
    for role in ['validation', 'test']:
        mask = split == role
        p = clf.predict(z[mask])
        rows.append(
            {
                'model': name,
                'split': role,
                'macro_f1': f1_score(
                    y[mask], p, average='macro', zero_division=0
                ),
                'balanced_accuracy': balanced_accuracy_score(y[mask], p),
                'n': int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def prepare_embedding_data(data):
    """Expose the same ordered gene panel and donor roles to both encoders."""
    hv = data.var.hvg_train.to_numpy(bool)
    selected = data.X[:, hv]
    x = (
        selected.toarray()
        if sparse.issparse(selected)
        else np.asarray(selected)
    )
    split = data.obs.split.to_numpy(str)
    labels = data.obs.cell_type.to_numpy(str)
    donors = data.obs.donor_id.to_numpy(str)
    return x.astype("float32"), split, labels, donors


def fit_pca_embedding(prepared, *, seed=42):
    x, split, _, _ = prepared
    train = split == "train"
    pca = PCA(
        n_components=min(12, x.shape[1], train.sum() - 1), random_state=seed
    )
    return pca.fit(x[train]).transform(x)


def fit_gene_embedding(prepared, *, device="cpu", epochs=8, seed=42):
    x, split, _, groups = prepared
    model, history = train_encoder(
        x,
        groups,
        split == "train",
        split == "validation",
        epochs,
        seed,
        device,
    )
    return model, embed(model, x, device), history


def compare_embeddings(data, prepared, pca, embedding):
    _, split, y, _ = prepared
    metrics = pd.concat(
        [
            probe(pca, y, split, "PCA"),
            probe(embedding, y, split, "small_gene_transformer"),
        ],
        ignore_index=True,
    )
    metrics["task_id"] = "cell_annotation"
    metrics["source"] = str(data.obs.source.iloc[0])
    metrics["donors"] = metrics.split.map(
        data.obs.groupby("split", observed=True).donor_id.nunique()
    )
    return metrics


def benchmark(data, device="cpu", epochs=8, seed=42):
    prepared = prepare_embedding_data(data)
    pca = fit_pca_embedding(prepared, seed=seed)
    model, embedding, history = fit_gene_embedding(
        prepared, device=device, epochs=epochs, seed=seed
    )
    metrics = compare_embeddings(data, prepared, pca, embedding)
    return model, embedding, pca, metrics, history


# ================= 06. Label Efficiency and Mask Sensitivity =================


def probe_diagnostics(data, model, z, zp, device='cpu', seed=42):
    """Matched donor-based label budgets and inference-time value masking."""
    rng = np.random.default_rng(seed)
    s = data.obs.split.to_numpy(str)
    g = data.obs.donor_id.to_numpy(str)
    y = data.obs.cell_type.to_numpy(str)
    groups = np.unique(g[s == 'train'])
    order = rng.permutation(groups)
    rows = []
    for fraction in (0.25, 0.5, 1.0):
        train = (s == 'train') & np.isin(
            g, order[: max(1, int(np.ceil(len(groups) * fraction)))]
        )
        if len(np.unique(y[train])) < 2:
            continue
        for name, features in [('PCA', zp), ('small_gene_transformer', z)]:
            clf = LogisticRegression(
                max_iter=500, class_weight='balanced'
            ).fit(features[train], y[train])
            test = s == 'test'
            pred = clf.predict(features[test])
            rows.append(
                {
                    'model': name,
                    'label_budget': fraction,
                    'labelled_donors': int(len(np.unique(g[train]))),
                    'macro_f1': f1_score(
                        y[test], pred, average='macro', zero_division=0
                    ),
                }
            )
    hv = data.var.hvg_train.to_numpy(bool)
    x = (
        data.X[:, hv].toarray()
        if sparse.issparse(data.X)
        else np.asarray(data.X[:, hv])
    )
    test = s == 'test'
    v = torch.tensor(x[test], dtype=torch.float32, device=device)
    model.eval()
    mask = torch.zeros_like(v, dtype=torch.bool)
    mask[:, ::4] = True
    with torch.no_grad():
        z_masked, p = model(v, masked=mask)
    return (
        pd.DataFrame(rows),
        {
            'embedding_variance': float(
                np.var(z[s == 'train'], axis=0).mean()
            ),
            'masked_test_MSE': float(masked_loss(p, v, mask)),
            'mean_embedding_shift': float(
                np.linalg.norm(z[test] - z_masked.cpu().numpy(), axis=1).mean()
            ),
        },
    )


# ========================= 07. Supervised Adaptation =========================


def adapt_small_encoder(data, model, device='cpu', epochs=4, seed=42):
    """Fine-tune a COPY of the study-trained teaching encoder, not scGPT weights."""
    import copy

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(model).to(device)
    s = data.obs.split.to_numpy(str)
    tr = s == 'train'
    va = s == 'validation'
    te = s == 'test'
    labels = data.obs.cell_type.to_numpy(str)
    vocab = np.unique(labels[tr])
    mapping = {v: i for i, v in enumerate(vocab)}
    y = np.array([mapping.get(v, -1) for v in labels])
    hv = data.var.hvg_train.to_numpy(bool)
    x = (
        data.X[:, hv].toarray()
        if sparse.issparse(data.X)
        else np.asarray(data.X[:, hv])
    )
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    yt = torch.tensor(y, device=device)
    head = nn.Linear(model.decoder.in_features, len(vocab)).to(device)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()), lr=0.0007
    )
    best = float('inf')
    state = None
    for _ in range(epochs):
        model.train()
        head.train()
        for ix in np.array_split(
            rng.permutation(np.flatnonzero(tr)),
            max(1, int(np.ceil(tr.sum() / 64))),
        ):
            z, _ = model(xt[ix])
            loss = F.cross_entropy(head(z), yt[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        head.eval()
        valid = va & (y >= 0)
        with torch.no_grad():
            z, _ = model(xt[valid])
            score = float(F.cross_entropy(head(z), yt[valid]))
        if score < best:
            best = score
            state = (
                {k: v.detach().clone() for k, v in model.state_dict().items()},
                {k: v.detach().clone() for k, v in head.state_dict().items()},
            )
    model.load_state_dict(state[0])
    head.load_state_dict(state[1])
    model.eval()
    head.eval()
    rows = []
    with torch.no_grad():
        for role, m in [('validation', va), ('test', te)]:
            z, _ = model(xt[m])
            pred = vocab[head(z).argmax(1).cpu().numpy()]
            rows.append(
                {
                    'model': 'adapted_small_transformer',
                    'split': role,
                    'macro_f1': f1_score(
                        labels[m], pred, average='macro', zero_division=0
                    ),
                    'balanced_accuracy': balanced_accuracy_score(
                        labels[m], pred
                    ),
                    'n': int(m.sum()),
                    'donors': data.obs.loc[m, 'donor_id'].nunique(),
                    'task_id': 'cell_annotation',
                    'source': str(data.obs.source.iloc[0]),
                    'unseen_reference_labels': int(np.sum(y[m] < 0)),
                }
            )
    return pd.DataFrame(rows)
