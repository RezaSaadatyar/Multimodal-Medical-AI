# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Unimodal self-supervision, fixed probes and collapse diagnostics."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from representation_contracts import classification_scores, validate_split


# ========================= 01. Losses and Diagnostics ========================
def info_nce(a, b, temperature=0.2):
    if a.shape != b.shape or len(a) < 2 or temperature <= 0:
        raise ValueError(
            'Paired N,D views with N>=2 and positive temperature required.'
        )
    logits = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / temperature
    labels = torch.arange(len(a), device=a.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )


def masked_mse(prediction, target, mask):
    if (
        prediction.shape != target.shape
        or mask.shape != target.shape
        or not mask.any()
    ):
        raise ValueError(
            'Non-empty target mask with matching shapes required.'
        )
    return (prediction[mask] - target[mask]).square().mean()


def embedding_diagnostics(z, groups=None):
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError('Finite matrix with two or more records required.')
    spectrum = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    if spectrum.sum() < 1e-12:
        rank = 0.0
    else:
        p = spectrum[spectrum > 0] / spectrum.sum()
        rank = np.exp(-(p * np.log(p)).sum())
    norms = np.linalg.norm(z, axis=1)
    normalized = np.divide(
        z, norms[:, None], out=np.zeros_like(z), where=norms[:, None] > 0
    )
    cosine = normalized @ normalized.T
    upper = cosine[np.triu_indices(len(z), 1)]
    result = {
        'mean_variance': float(z.var(0).mean()),
        'effective_rank': float(rank),
        'mean_cosine': float(upper.mean()),
        'near_duplicate_fraction': float(np.mean(upper > 0.999)),
        'zero_vector_fraction': float(np.mean(norms < 1e-12)),
    }
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(z):
            raise ValueError('Diagnostic group alignment mismatch.')
        # Same-group neighbours quantify identity retention, not class accuracy.
        valid = np.array([np.sum(groups == g) > 1 for g in groups])
        np.fill_diagonal(cosine, -np.inf)
        nearest = cosine.argmax(1)
        result['same_group_retrieval_at_1'] = (
            float(np.mean(groups[valid] == groups[nearest[valid]]))
            if valid.any()
            else None
        )
    return result


class MaskAwareLatentEncoder(nn.Module):
    """Keep observed/masked values distinct even when a measured value is zero."""

    def __init__(self, dimensions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dimensions, 64), nn.ReLU(), nn.Linear(64, 8)
        )

    def forward(self, x, observed=None):
        observed = (
            torch.ones_like(x, dtype=torch.bool)
            if observed is None
            else observed
        )
        return self.net(
            torch.cat(
                (x.masked_fill(~observed, 0), observed.to(x.dtype)), dim=1
            )
        )


# ========================= 02. Pretraining Objectives =========================
def pretrain(x, groups, split, method, device, seed=49, epochs=10):
    """Train on one record per training group, avoiding same-group negatives."""
    torch.manual_seed(seed)
    validate_split(groups, split)
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    process = psutil.Process()
    rss_start = process.memory_info().rss
    train = np.flatnonzero(split == 'train')
    _, first = np.unique(groups[train], return_index=True)
    train = train[first]
    d = x.shape[1]
    encoder = MaskAwareLatentEncoder(d).to(device)
    decoder = nn.Linear(8, d).to(device)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3
    )
    loader = DataLoader(
        TensorDataset(torch.as_tensor(x[train], dtype=torch.float32)),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    history = []
    for epoch in range(epochs):
        losses = []
        for (b,) in loader:
            b = b.to(device)
            opt.zero_grad()
            if method == 'contrastive':
                if len(b) < 2:
                    continue
                loss = info_nce(
                    encoder(b + 0.1 * torch.randn_like(b)),
                    encoder(b + 0.1 * torch.randn_like(b)),
                )
            elif method == 'masked':
                mask = torch.rand_like(b) < 0.3
                mask[:, 0] = True
                loss = masked_mse(decoder(encoder(b, ~mask)), b, mask)
            elif method in {'autoencoder', 'denoising'}:
                observed = (
                    b
                    if method == 'autoencoder'
                    else b + 0.1 * torch.randn_like(b)
                )
                loss = F.mse_loss(decoder(encoder(observed)), b)
            else:
                raise ValueError(method)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    encoder.eval()
    with torch.no_grad():
        z = (
            encoder(torch.as_tensor(x, dtype=torch.float32, device=device))
            .cpu()
            .numpy()
        )
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        test = torch.as_tensor(
            x[split == 'test'], dtype=torch.float32, device=device
        )
        if method in {'autoencoder', 'denoising'}:
            reconstruction = float(F.mse_loss(decoder(encoder(test)), test))
        elif method == 'masked':
            observed = torch.ones_like(test, dtype=torch.bool)
            observed[:, ::3] = False
            reconstruction = float(
                masked_mse(decoder(encoder(test, observed)), test, ~observed)
            )
        else:
            reconstruction = None
    info = {
        'seconds': perf_counter() - start,
        'device': str(device),
        'seed': seed,
        'epochs': epochs,
        'n_pretrain_groups': len(train),
        'encoder_parameters': sum(p.numel() for p in encoder.parameters()),
        'trainable_parameters': sum(p.numel() for p in encoder.parameters())
        + (
            0
            if method == 'contrastive'
            else sum(p.numel() for p in decoder.parameters())
        ),
        'rss_start_bytes': rss_start,
        'rss_end_bytes': process.memory_info().rss,
        'peak_cuda_bytes': (
            torch.cuda.max_memory_allocated(device)
            if device.type == 'cuda'
            else None
        ),
        'reconstruction_mse': reconstruction,
    }
    return z, encoder, history, groups[train], info


# ======================= 03. Source and Target Encoding ======================
def pretrain_domains(
    x, target_x, groups, split, method, device, *, seed=49, epochs=10
):
    """Fit on source training groups, then encode both domains without updates."""
    source_z, encoder, history, exposure, info = pretrain(
        x, groups, split, method, device, seed=seed, epochs=epochs
    )
    if set(exposure) != set(groups[split == "train"]) or len(exposure) != len(
        set(exposure)
    ):
        raise ValueError(
            "Pretraining exposure differs from independent training groups."
        )
    target_z = encode_frozen(encoder, target_x, device)
    history_rows = [
        {"encoder": method, "epoch": i, "training_pretext_loss": loss}
        for i, loss in enumerate(history, 1)
    ]
    registry_entry = {
        "encoder": method,
        "source_namespace": "synthetic.latent_domains",
        "release": "1.0",
        "task": "source_label_and_target_shift",
        "data_kind": "synthetic",
        "implementation": "present",
        "execution": "synthetic_executed",
        "evaluation": "fixed_probe_pending",
        "fit_partition": "train",
        "exposed_group_ids": sorted(set(exposure)),
        "embedding_dimension": source_z.shape[1],
        "configuration": {
            "seed": seed,
            "epochs": epochs,
            "temperature": 0.2 if method == "contrastive" else None,
        },
        "checkpoint": "not exported",
    }
    return source_z, target_z, history_rows, info, registry_entry


# ========================== 04. Label-budget Probes ==========================
def label_budget_probes(
    z,
    y,
    groups,
    split,
    budgets=(0.25, 0.5, 1.0),
    seeds=(49, 50, 51),
    *,
    target=None,
    supervised=False,
    device='cpu',
):
    train, val, test = (split == s for s in ('train', 'validation', 'test'))
    rows = []
    # Nested groups within each class; use the same seeds for all encoders.
    unique = np.unique(groups[train])
    gy = np.array([y[groups == g][0] for g in unique])
    if any(len(np.unique(y[groups == g])) != 1 for g in unique):
        raise ValueError(
            'This controlled label-budget task expects group-constant labels.'
        )
    for seed in seeds:
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(unique[gy == c]) for c in np.unique(gy)]
        for budget in budgets:
            selected = np.concatenate(
                [a[: max(1, int(np.ceil(len(a) * budget)))] for a in orders]
            )
            mask = train & np.isin(groups, selected)
            representation = z
            target_rep = target[0] if target is not None else None
            info = {}
            if supervised:
                from neural_representations import supervised_features

                # Other training groups are excluded from supervised fitting, not moved to test.
                roles = np.where((split == 'train') & ~mask, 'unused', split)
                torch.manual_seed(seed)
                encoder = MaskAwareLatentEncoder(z.shape[1])
                representation, info, encoder = supervised_features(
                    encoder, z, y, roles, device, seed=seed, dim=8
                )
                if target is not None:
                    with torch.inference_mode():
                        target_rep = (
                            encoder(
                                torch.as_tensor(
                                    target[0],
                                    dtype=torch.float32,
                                    device=device,
                                )
                            )
                            .cpu()
                            .numpy()
                        )
            candidates = [
                make_pipeline(
                    StandardScaler(), LogisticRegression(C=c, max_iter=500)
                )
                for c in (0.1, 1, 10)
            ]
            for model in candidates:
                model.fit(representation[mask], y[mask])
            best = max(
                candidates,
                key=lambda m: classification_scores(
                    y[val], m.predict(representation[val])
                )['macro_f1'],
            )
            row = {
                'seed': seed,
                'budget': budget,
                'n_train_groups': len(selected),
                'n_validation_groups': len(np.unique(groups[val])),
                'selected_C': best.named_steps['logisticregression'].C,
                **info,
            }
            rows.append(
                {
                    **row,
                    'domain': 'source_test',
                    **classification_scores(
                        y[test],
                        best.predict(representation[test]),
                        groups[test],
                    ),
                }
            )
            if target is not None:
                _, target_y, target_groups = target
                rows.append(
                    {
                        **row,
                        'domain': 'shifted_target',
                        **classification_scores(
                            target_y, best.predict(target_rep), target_groups
                        ),
                    }
                )
    return rows


# ================== 05. Independent Next-sample Prediction ===================
def temporal_prediction(device, seed=50):
    """Controlled independent train sequence task: predict next sample from past."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = np.arange(65) / 64
    x = np.sin(
        2 * np.pi * rng.uniform(2, 5, (80, 1)) * t + rng.uniform(0, 6, (80, 1))
    )
    seq = torch.tensor(x, dtype=torch.float32, device=device)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1)).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    windows = seq.unfold(1, 17, 1)
    train = windows[:60].reshape(-1, 17)
    for _ in range(20):
        opt.zero_grad()
        loss = F.mse_loss(model(train[:, :16]).squeeze(-1), train[:, 16])
        loss.backward()
        opt.step()
    with torch.no_grad():
        test = windows[60:].reshape(-1, 17)
        return {
            'mse': F.mse_loss(
                model(test[:, :16]).squeeze(-1), test[:, 16]
            ).item(),
            'persistence_mse': F.mse_loss(test[:, 15], test[:, 16]).item(),
            'parameters': sum(p.numel() for p in model.parameters()),
            'training_sequences': 60,
            'test_sequences': 20,
        }


# ======================== 06. Independent Domain Shift ========================
def latent_domains(seed=49, n_source=120, n_target=60, repeats=2):
    """Shared latent-to-feature map, separate identities, predeclared target shift.

    Target labels follow the same generating rule; target observations have
    greater noise and feature offsets. No target data enter fitting.
    """
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(4, 12))
    scale = np.geomspace(1, 10, 12)

    def domain(n, name, noise, offset):
        factors = rng.laplace(size=(n, 4))
        labels = (factors[:, 0] + 0.6 * factors[:, 1] > 0).astype(int)
        latent = np.repeat(factors, repeats, axis=0)
        x = (
            latent @ mixing + rng.normal(0, noise, (len(latent), 12)) + offset
        ) * scale
        groups = np.repeat([f'{name}-{i:04d}' for i in range(n)], repeats)
        return x, np.repeat(labels, repeats), groups

    return domain(n_source, 'source', 0.15, 0.0), domain(
        n_target, 'target', 0.5, np.linspace(-0.5, 0.5, 12)
    )


def encode_frozen(encoder, x, device):
    encoder.eval()
    with torch.inference_mode():
        return torch.cat(
            [
                encoder(batch.to(device)).cpu()
                for batch in torch.as_tensor(x, dtype=torch.float32).split(64)
            ]
        ).numpy()


def random_encoder(dimensions, seed=49):
    torch.manual_seed(seed)
    return MaskAwareLatentEncoder(dimensions).eval()


def duplicate_partition_audit(x, groups, split, tolerance=1e-7):
    """Exact/near-identical vector audit across independent split boundaries.

    The threshold is on Euclidean distance in the train-standardised space;
    not a claim to identify all duplicates or pretraining contamination.
    """
    from scipy.spatial.distance import cdist

    validate_split(groups, split)
    result = {}
    for a, b in [
        ('train', 'validation'),
        ('train', 'test'),
        ('validation', 'test'),
    ]:
        distances = cdist(x[split == a], x[split == b])
        result[f'{a}_{b}_near_duplicate_pairs'] = int(
            (distances <= tolerance).sum()
        )
    return result
