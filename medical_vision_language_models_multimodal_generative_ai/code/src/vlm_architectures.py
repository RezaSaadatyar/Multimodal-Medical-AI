# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small image-conditioned causal decoders, not pretrained medical VLMs."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from vision_language_tokens import patchify, wrong_images

PAD, BOS, EOS, LEFT, RIGHT, YES, NO, REPORT, LP, LA, RP, RA = range(12)


# ====================== 01. Connectors and Causal Loss ========================
def causal_mask(n, device):
    return torch.ones(n, n, dtype=torch.bool, device=device).triu(1)


def shifted_loss(logits, labels):
    """Targets use -100 outside assistant response. Shift once."""
    if logits.shape[:2] != labels.shape or not labels[:, 1:].ne(-100).any():
        raise ValueError("No valid shifted targets or shape mismatch")
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


class TinyVLM(nn.Module):
    """Linear/MLP visual prefix or cross-attention with shared causal decoder."""

    def __init__(self, mode="prefix", dim=32, p=8, size=32, freeze_visual=False):
        super().__init__()
        if mode not in {"prefix", "cross"}:
            raise ValueError("Unknown connector mode")
        self.mode, self.p, self.n = mode, p, (size // p) ** 2
        self.encoder = nn.Linear(p * p, dim)
        self.connector = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.vpos = nn.Parameter(torch.randn(self.n, dim) * 0.02)
        self.tok = nn.Embedding(12, dim, padding_idx=PAD)
        self.tpos = nn.Parameter(torch.randn(32, dim) * 0.02)
        self.cross = nn.MultiheadAttention(dim, 4, batch_first=True)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout=0, batch_first=True)
        self.decoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(dim, 12)
        if freeze_visual:
            self.encoder.requires_grad_(False)

    def forward(self, x, ids, visual_valid=None):
        if ids.shape[1] > len(self.tpos) or (ids[:, 0] == PAD).any():
            raise ValueError("Text budget or initial token invalid")
        v = self.connector(self.encoder(patchify(x, self.p))) + self.vpos
        mask = (
            torch.ones(v.shape[:2], dtype=torch.bool, device=v.device)
            if visual_valid is None
            else visual_valid.bool()
        )
        if mask.shape != v.shape[:2]:
            raise ValueError("Invalid visual mask")
        t = self.tok(ids) + self.tpos[: ids.shape[1]]
        if self.mode == "prefix":
            # A null visual token is not evidence; it avoids fully masked queries.
            v = v.masked_fill(~mask[..., None], 0)
            valid = mask.clone()
            valid[:, 0] |= ~mask.any(1)
            z = torch.cat([v, t], 1)
            pad = torch.cat([~valid, ids.eq(PAD)], 1)
            z = self.decoder(
                z, mask=causal_mask(z.shape[1], z.device), src_key_padding_mask=pad
            )
            return self.head(z[:, self.n :])
        safe = mask.clone()
        safe[:, 0] |= ~mask.any(1)
        v = v.masked_fill(~mask[..., None], 0)
        c, _ = self.cross(t, v, v, key_padding_mask=~safe, need_weights=False)
        t = t + c * mask.any(1)[:, None, None]
        return self.head(
            self.decoder(
                t, mask=causal_mask(t.shape[1], t.device), src_key_padding_mask=ids.eq(PAD)
            )
        )


def qa_batch(frame):
    """Two questions per image, with explicit independent answer fields."""
    rows = []
    for i, r in frame.reset_index(drop=True).iterrows():
        for field, q in [("left", LEFT), ("right", RIGHT)]:
            rows.append(
                dict(
                    image_index=i,
                    image_id=r.image_id,
                    group_id=r.group_id,
                    split=r.split,
                    question=field,
                    question_token=q,
                    answer=int(r[field]),
                    case_id=f"{r.image_id}:{field}",
                )
            )
    return pd.DataFrame(rows)


def qa_tensors(rows, images, device):
    x = torch.as_tensor(
        images[rows.image_index.to_numpy()], device=device, dtype=torch.float32
    )
    q = torch.tensor(rows.question_token.to_numpy(), device=device)
    a = torch.where(torch.tensor(rows.answer.to_numpy(), device=device).bool(), YES, NO)
    ids = torch.stack([torch.full_like(q, BOS), q, a, torch.full_like(q, EOS)], 1)
    labels = ids.clone()
    labels[:, :2] = -100
    return x, ids, labels


def predict_qa(model, x, q, condition="matched"):
    """Only BOS/question supplied at inference; restricted binary answer probabilities."""
    ids = torch.stack([torch.full_like(q, BOS), q], 1)
    visual = None
    if condition in {"text_only", "missing_image"}:
        x = torch.zeros_like(x)
        if condition == "missing_image":
            visual = torch.zeros((len(x), model.n), dtype=torch.bool, device=x.device)
    if condition == "image_only":
        ids[:, 1] = BOS
    logits = model(x, ids, visual)[:, -1, [NO, YES]]
    return logits.softmax(-1)


def greedy(model, x, prefix, max_new=6):
    """Autoregressive generation; stop per row on EOS, no reference input."""
    ids = prefix.clone()
    finished = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for _ in range(max_new):
        nxt = model(x, ids)[:, -1].argmax(-1)
        nxt = torch.where(finished, torch.full_like(nxt, EOS), nxt)
        ids = torch.cat([ids, nxt[:, None]], 1)
        finished |= nxt.eq(EOS)
        if finished.all():
            break
    return ids[:, prefix.shape[1] :]


# ======================== 02. Educational Train and Evaluation ========================
def fit_tiny_vlm(model, tasks, images, device, *, epochs, learning_rate, seed):
    """Fit one model over Train/Validation data and task-specific tensor builders.

    Validation loss is weighted by the number of shifted assistant targets.
    Use separate task sets for connector QA and joint QA/report learning.
    """
    if epochs < 1 or not tasks:
        raise ValueError("Require a training schedule and at least one task.")
    for train, validation, _ in tasks:
        if train.empty or validation.empty or set(train.group_id) & set(validation.group_id):
            raise ValueError("Training and Validation require disjoint nonempty groups.")
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history, best_loss, selected = [], float("inf"), None
    for epoch in range(epochs):
        model.train()
        losses = []
        for train, _, make_tensors in tasks:
            for batch in np.array_split(
                rng.permutation(len(train)), max(1, len(train) // 32)
            ):
                x, tokens, labels = make_tensors(train.iloc[batch], images, device)
                optimiser.zero_grad()
                loss = shifted_loss(model(x, tokens), labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite educational VLM loss.")
                loss.backward()
                optimiser.step()
                losses.append(loss.item())

        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for _, validation, make_tensors in tasks:
                for start in range(0, len(validation), 64):
                    x, tokens, labels = make_tensors(
                        validation.iloc[start : start + 64], images, device
                    )
                    targets = int(labels[:, 1:].ne(-100).sum())
                    total += shifted_loss(model(x, tokens), labels).item() * targets
                    count += targets
        validation_loss = total / count
        if not np.isfinite(validation_loss):
            raise FloatingPointError("Non-finite Validation NLL.")
        history.append(
            dict(epoch=epoch + 1, train_nll=np.mean(losses), validation_nll=validation_loss)
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            selected = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    model.load_state_dict(selected)
    return model.eval(), pd.DataFrame(history)


@torch.no_grad()
def evaluate_qa_controls(model, name, rows, frame, images, device, conditions, partitions):
    """Score fixed case/question pairs under matched and perturbed inputs."""
    results = []
    for split in partitions:
        for region in ("left", "right"):
            subset = rows[rows.split.eq(split) & rows.question.eq(region)].reset_index(
                drop=True
            )
            if subset.empty:
                raise ValueError(f"Missing {split} {region} references.")
            wrong = (
                wrong_images(frame.iloc[subset.image_index], region)
                if "wrong_image" in conditions
                else None
            )
            for condition in conditions:
                for start in range(0, len(subset), 64):
                    chunk = subset.iloc[start : start + 64]
                    x, tokens, _ = qa_tensors(chunk, images, device)
                    query = tokens[:, 1]
                    if condition == "wrong_image":
                        ids = subset.iloc[
                            wrong[start : start + len(chunk)]
                        ].image_index.to_numpy()
                        x = torch.as_tensor(images[ids], device=device, dtype=x.dtype)
                    if condition == "wrong_question":
                        query = torch.where(query.eq(LEFT), RIGHT, LEFT)
                    p = predict_qa(model, x, query, condition).cpu().numpy()
                    table = (
                        chunk[["case_id", "group_id", "split", "question", "answer"]]
                        .rename(columns={"answer": "reference"})
                        .copy()
                    )
                    table = table.assign(
                        model=name,
                        condition=condition,
                        prediction=p.argmax(1),
                        p_no=p[:, 0],
                        p_yes=p[:, 1],
                        status="valid",
                    )
                    results.append(table)
    return pd.concat(results, ignore_index=True)
