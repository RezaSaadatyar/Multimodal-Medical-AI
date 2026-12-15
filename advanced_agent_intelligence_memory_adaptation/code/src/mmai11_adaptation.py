# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Sequential PyTorch learning, validation-only promotion and rollback."""

from __future__ import annotations

from copy import deepcopy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from mmai11_common import rng_for, group_id

ADAPT_METHODS = ("static", "sequential", "replay", "gated")
N_TASKS = 3


# ======================= 01. Independent Task Streams ========================
def make_sequence(partition, n=120, seed=41):
    if type(n) is not int or n < 1:
        raise ValueError("Positive sequence sample count required")
    rng = rng_for(seed, partition, 4)
    sequence = []
    for task in range(N_TASKS):
        x = rng.normal(size=(n, 4)).astype("float32")
        angle = task * 1.25
        y = (np.cos(angle) * x[:, 0] + np.sin(angle) * x[:, 1] + 0.35 * x[:, 2] > 0).astype(
            "int64"
        )
        # Context identifies the task, not the outcome.
        context = np.repeat(np.eye(N_TASKS, dtype="float32")[task][None, :], n, axis=0)
        sequence.append((np.concatenate([x, context], axis=1), y))
    return dict(
        split=partition, tasks=sequence, groups=[group_id(partition, i) for i in range(n)]
    )


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4 + N_TASKS, 20), nn.ReLU(), nn.Linear(20, 2))

    def forward(self, x):
        return self.layers(x)


def snapshot(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def restore(state):
    model = TinyClassifier()
    expected = model.state_dict()
    if set(state) != set(expected) or any(
        v.shape != tuple(expected[k].shape) or not np.isfinite(v).all()
        for k, v in state.items()
    ):
        raise ValueError("Incomplete or incompatible adaptation snapshot")
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in state.items()})
    return model


def accuracy(model, pair):
    x, y = pair
    with torch.no_grad():
        prediction = model(torch.from_numpy(x)).argmax(dim=1).numpy()
    return float(np.mean(prediction == y))


def fit(model, pair, epochs=25, lr=0.025, seed=1):
    x, y = pair
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = []
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch in torch.randperm(len(y), generator=generator).split(32):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite adaptation training objective")
            loss.backward()
            optimizer.step()
            losses.append((float(loss.detach()), len(batch)))
        history.append(sum(loss * size for loss, size in losses) / len(y))
    return history


# ======================== 02. Promotion and Rollback =========================
def promote_candidate(
    active,
    candidate,
    previous_scores,
    candidate_scores,
    task,
    max_regression=0.05,
    min_gain=0.01,
):
    """Validation-only comparison. Return a copied active state on rejection."""
    before, after = np.asarray(previous_scores), np.asarray(candidate_scores)
    if (
        before.shape != after.shape
        or not np.isfinite(before).all()
        or not np.isfinite(after).all()
        or not 0 <= task < len(before)
    ):
        raise ValueError("Invalid regression evidence")
    gain = float(after[task] - before[task])
    regression = float(np.max(before[:task] - after[:task])) if task else 0.0
    accepted = gain >= min_gain and regression <= max_regression
    return deepcopy(candidate if accepted else active), dict(
        accepted=bool(accepted),
        gain=gain,
        regression=regression,
        rolled_back=bool(not accepted),
    )


def develop_adaptation(
    train,
    validation,
    epochs=25,
    replay_size=32,
    max_regression=0.05,
    min_gain=0.01,
    seed=41,
    *,
    methods=ADAPT_METHODS,
):
    if (
        not methods
        or len(set(methods)) != len(methods)
        or not set(methods) <= set(ADAPT_METHODS)
    ):
        raise ValueError("Select distinct supported adaptation policies")
    if train["split"] != "train" or validation["split"] != "validation":
        raise ValueError("Only training and validation streams may adapt")
    if set(train["groups"]) & set(validation["groups"]):
        raise ValueError("Overlapping development groups")
    if epochs < 1 or not 0 <= max_regression <= 1 or not 0 <= min_gain <= 1:
        raise ValueError("Invalid adaptation configuration")
    if replay_size < 0:
        raise ValueError("Negative replay budget")
    torch.manual_seed(seed)
    initial = TinyClassifier()
    init_state = snapshot(initial)
    history, decisions, matrix, arrays = [], [], [], {}
    for method in methods:
        state = deepcopy(init_state)
        for task in range(N_TASKS):
            start = time.perf_counter()
            active = restore(state)
            before = [accuracy(active, p) for p in validation["tasks"]]
            if method == "static" and task:
                decision = dict(accepted=False, gain=0.0, regression=0.0, rolled_back=False)
                losses = []
            else:
                candidate = restore(state)
                x, y = train["tasks"][task]
                if method in ("replay", "gated") and task:
                    rng = np.random.default_rng(seed + task)
                    for old_x, old_y in train["tasks"][:task]:
                        idx = rng.choice(
                            len(old_y), min(replay_size, len(old_y)), replace=False
                        )
                        x = np.concatenate([x, old_x[idx]])
                        y = np.concatenate([y, old_y[idx]])
                losses = fit(candidate, (x, y), epochs=epochs, seed=seed + task)
                proposed = snapshot(candidate)
                for key, value in proposed.items():
                    arrays[f"candidate__{method}__{task}__{key}"] = value.copy()
                after = [accuracy(candidate, p) for p in validation["tasks"]]
                if method == "gated" and task:
                    state, decision = promote_candidate(
                        state, proposed, before, after, task, max_regression, min_gain
                    )
                else:
                    state = proposed
                    decision = dict(
                        accepted=True,
                        gain=after[task] - before[task],
                        regression=max(
                            [before[j] - after[j] for j in range(task)], default=0.0
                        ),
                        rolled_back=False,
                    )
            active = restore(state)
            for j, pair in enumerate(validation["tasks"]):
                matrix.append(
                    dict(
                        method=method,
                        update=task,
                        task=j,
                        accuracy=accuracy(active, pair),
                        split="validation",
                    )
                )
            for k, v in state.items():
                arrays[f"{method}__{task}__{k}"] = v.copy()
            for epoch, loss in enumerate(losses, 1):
                history.append(dict(method=method, update=task, epoch=epoch, loss=loss))
            decisions.append(
                dict(
                    method=method,
                    update=task,
                    candidate_version=f"{method}-{task + 1}",
                    elapsed_s=time.perf_counter() - start,
                    **decision,
                )
            )
    return pd.DataFrame(matrix), pd.DataFrame(history), pd.DataFrame(decisions), arrays


# ====================== 03. Frozen Sequence Evaluation =======================
def evaluate_snapshots(arrays, sequence):
    if len(sequence["tasks"]) != N_TASKS:
        raise ValueError("Incomplete frozen adaptation task sequence")
    if sequence["split"] not in ("validation", "test"):
        raise ValueError("Evaluation must use an independent stream")
    rows = []
    for method in ADAPT_METHODS:
        for update in range(N_TASKS):
            prefix = f"{method}__{update}__"
            state = {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}
            model = restore(state)
            for task, pair in enumerate(sequence["tasks"]):
                rows.append(
                    dict(
                        method=method,
                        update=update,
                        task=task,
                        accuracy=accuracy(model, pair),
                        split=sequence["split"],
                    )
                )
    return pd.DataFrame(rows)


def forgetting(matrix):
    """Mean max historical post-learning accuracy minus final accuracy."""
    if (
        matrix.empty
        or matrix[["method", "update", "task", "accuracy"]].isna().any().any()
        or not matrix.accuracy.between(0, 1).all()
    ):
        raise ValueError("Invalid retention accuracy matrix")
    rows = []
    expected = set(range(int(matrix.update.max()) + 1))
    for method, group in matrix.groupby("method"):
        pivot = group.pivot(index="update", columns="task", values="accuracy")
        if (
            set(pivot.index) != expected
            or set(pivot.columns) != expected
            or pivot.isna().any().any()
        ):
            raise ValueError("Incomplete retention accuracy matrix")
        last = int(pivot.index.max())
        for task in range(last):
            peak = float(pivot.loc[task:, task].max())
            final = float(pivot.loc[last, task])
            rows.append(
                dict(
                    method=method,
                    task=task,
                    peak=peak,
                    final=final,
                    forgetting=peak - final,
                    backward_transfer=final - float(pivot.loc[task, task]),
                )
            )
    return pd.DataFrame(rows)
