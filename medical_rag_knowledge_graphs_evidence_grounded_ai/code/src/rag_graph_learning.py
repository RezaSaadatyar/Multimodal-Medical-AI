# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent, synthetic typed link-prediction comparison in PyTorch."""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


# ========================== 01. synthetic link task ==========================
def synthetic_link_task(n=24):
    """Typed transductive task, separate from the source-evidence graph.

    All candidate entities occur in training. Each molecule has a membership
    edge and a second held-out relation family. No inverse edge is generated.
    This artificial construction cannot establish biomedical prediction.
    """
    if n < 12 or n % 3:
        raise ValueError("Use at least 12 molecules, divisible by three")
    entities = (
        [f"M{i:02d}" for i in range(n)]
        + [f"P{i}" for i in range(3)]
        + [f"A{i}" for i in range(3)]
    )
    rows = []
    for i in range(n):
        rows.append((i, 0, n + i % 3, "train"))
        rows.append(
            (
                i,
                1,
                n + 3 + i % 3,
                "train" if i < n // 2 else "validation" if i < 3 * n // 4 else "test",
            )
        )
        rows.append((i, 2, n + (i + 1) % 3, "train"))
    table = pd.DataFrame(rows, columns=["head", "relation", "tail", "split"])
    candidates = {
        0: list(range(n, n + 3)),
        1: list(range(n + 3, n + 6)),
        2: list(range(n, n + 3)),
    }
    validate_link_split(table, candidates, len(entities))
    return table, entities, ["belongs_to", "has_assay", "neighbour_pathway"], candidates


# ========================== 02. validate link split ==========================
def validate_link_split(table, candidates, n_entities):
    if table.duplicated(["head", "relation", "tail"]).any():
        raise ValueError("Duplicate link across partitions")
    if set(table.split) != {"train", "validation", "test"}:
        raise ValueError("Three independent edge partitions required")
    train = table[table.split == "train"]
    held = table[table.split != "train"]
    support = set(train["head"]) | set(train["tail"])
    if not (set(held["head"]) | set(held["tail"])) <= support:
        raise ValueError(
            "This protocol is transductive; unseen entities need another protocol"
        )
    for h, r, t in table[["head", "relation", "tail"]].itertuples(index=False, name=None):
        if not 0 <= h < n_entities or t not in candidates[r]:
            raise ValueError("Invalid typed triple")
    return True


# ================================ 03. TransE =================================
class TransE(nn.Module):
    def __init__(self, entities, relations, dim=24):
        super().__init__()
        self.entity = nn.Embedding(entities, dim)
        self.relation = nn.Embedding(relations, dim)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def forward(self, triples):
        h, r, t = triples.T
        return -(self.entity(h) + self.relation(r) - self.entity(t)).norm(p=1, dim=-1)


# ================================ 04. RotatE =================================
class RotatE(nn.Module):
    def __init__(self, entities, relations, dim=24):
        super().__init__()
        self.entity = nn.Embedding(entities, 2 * dim)
        self.phase = nn.Embedding(relations, dim)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.uniform_(self.phase.weight, -np.pi, np.pi)

    def forward(self, triples):
        h, r, t = triples.T
        hr, hi = self.entity(h).chunk(2, dim=-1)
        tr, ti = self.entity(t).chunk(2, dim=-1)
        phase = self.phase(r)
        rr, ri = torch.cos(phase), torch.sin(phase)
        real, imag = hr * rr - hi * ri - tr, hr * ri + hi * rr - ti
        return -torch.sqrt(real.square() + imag.square() + 1e-10).sum(dim=-1)


# ============================= 05. GraphEncoder ==============================
class GraphEncoder(nn.Module):
    """Training-edge-only symmetric GCN encoder with relational decoder."""

    def __init__(self, entities, relations, train, dim=24):
        super().__init__()
        adjacency = torch.eye(entities)
        for h, _, t in train.tolist():
            adjacency[h, t] = adjacency[t, h] = 1
        degree = adjacency.sum(dim=1).clamp_min(1).rsqrt()
        self.register_buffer("normalised", degree[:, None] * adjacency * degree[None, :])
        self.entity = nn.Embedding(entities, dim)
        self.layer1 = nn.Linear(dim, dim)
        self.layer2 = nn.Linear(dim, dim)
        self.relation = nn.Embedding(relations, dim)

    def forward(self, triples):
        x = self.entity.weight
        x = F.relu(self.layer1(self.normalised @ x))
        x = self.layer2(self.normalised @ x) + self.entity.weight
        h, r, t = triples.T
        return (x[h] * self.relation(r) * x[t]).sum(dim=-1)


# =========================== 06. negative samples ============================
def negative_samples(train, candidates, generator):
    """Sample typed corruptions; only training facts are used at fitting time."""
    known = {tuple(x) for x in train.tolist()}
    rows = []
    for h, r, t in train.tolist():
        options = [v for v in candidates[r] if (h, r, v) not in known]
        if not options:
            raise ValueError("No valid typed negative; change the experimental task")
        rows.append([h, r, int(generator.choice(options))])
    return torch.tensor(rows, dtype=torch.long, device=train.device)


# ============================ 07. filtered ranks =============================
def filtered_ranks(model, evaluation, known, candidates, device):
    """Tail-only filtered ranks, average tie handling, known truth excluded."""
    model.eval()
    facts = set(map(tuple, known))
    rows = []
    with torch.inference_mode():
        for h, r, t in evaluation:
            eligible = [v for v in candidates[r] if v == t or (h, r, v) not in facts]
            triples = torch.tensor([[h, r, v] for v in eligible], device=device)
            values = model(triples).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite link score")
            true = values[eligible.index(t)]
            rank = (
                1
                + np.count_nonzero(values > true)
                + (np.count_nonzero(values == true) - 1) / 2
            )
            rows.append(
                dict(
                    head=h,
                    relation=r,
                    tail=t,
                    rank=float(rank),
                    candidates=len(eligible),
                    reciprocal_rank=1 / rank,
                    hits1=float(rank <= 1),
                    hits3=float(rank <= 3),
                )
            )
    return pd.DataFrame(rows)


# ============================ 08. fit link models ============================
LINK_MODELS = ("transe", "rotate", "gcn_distmult")


def fit_link_model(
    name,
    table,
    entities,
    relation_names,
    candidates,
    *,
    device="cpu",
    epochs=60,
    seed=42,
    dim=24,
    lr=0.01,
):
    """Fit one predictor; Validation MRR selects the final epoch."""
    validate_link_split(table, candidates, len(entities))
    if name not in LINK_MODELS or epochs < 1:
        raise ValueError("Choose a supported link predictor and at least one epoch.")
    keys = ["head", "relation", "tail"]
    train = torch.tensor(
        table.loc[table.split == "train", keys].to_numpy(), dtype=torch.long, device=device
    )
    validation = table.loc[table.split == "validation", keys].to_numpy().tolist()
    train_known = train.cpu().tolist()
    val_known = train_known + validation
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    args = (len(entities), len(relation_names))
    model = (
        TransE(*args, dim)
        if name == "transe"
        else RotatE(*args, dim)
        if name == "rotate"
        else GraphEncoder(*args, train.cpu(), dim)
    ).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    best, selected, state = -np.inf, None, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        negatives = negative_samples(train, candidates, rng)
        optimiser.zero_grad()
        pos, neg = model(train), model(negatives)
        loss = F.softplus(-(pos - neg)).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        optimiser.step()
        val = filtered_ranks(model, validation, val_known, candidates, device)
        mrr = float(val.reciprocal_rank.mean())
        history.append(
            dict(model=name, epoch=epoch, loss=float(loss.detach().cpu()), validation_mrr=mrr)
        )
        if mrr > best:
            best, selected, state = mrr, epoch, copy.deepcopy(model.state_dict())
    duration = time.perf_counter() - started
    model.load_state_dict(state)

    test = table.loc[table.split == "test", keys].to_numpy().tolist()
    metrics, predictions = [], []
    for split, cases, known in (
        ("validation", validation, val_known),
        ("test", test, val_known + test),
    ):
        part = filtered_ranks(model, cases, known, candidates, device)
        part["model"], part["split"] = name, split
        predictions.append(part)
        metrics.append(
            dict(
                model=name,
                split=split,
                triples=len(part),
                mrr=part.reciprocal_rank.mean(),
                hits1=part.hits1.mean(),
                hits3=part.hits3.mean(),
                selected_epoch=selected,
                train_seconds=duration,
                parameters=sum(p.numel() for p in model.parameters()),
            )
        )
    return (
        pd.DataFrame(metrics),
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(history),
    )


def fit_link_models(
    table,
    entities,
    relation_names,
    candidates,
    *,
    device="cpu",
    epochs=60,
    seed=42,
    dim=24,
    lr=0.01,
):
    """Run all three models with the same split, candidates and fit settings."""
    results = [
        fit_link_model(
            name,
            table,
            entities,
            relation_names,
            candidates,
            device=device,
            epochs=epochs,
            seed=seed,
            dim=dim,
            lr=lr,
        )
        for name in LINK_MODELS
    ]
    metrics, predictions, history = zip(*results)
    return (
        pd.concat(metrics, ignore_index=True),
        pd.concat(predictions, ignore_index=True),
        pd.concat(history, ignore_index=True),
    )
