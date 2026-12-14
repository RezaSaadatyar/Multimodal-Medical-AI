# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent synthetic paired images, patch tokens and retrieval methods."""

from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit


# ======================== 01. Paired Synthetic Records ========================
def phantoms(n=240, seed=42, size=32):
    """Two independently labelled regions; no patient observations.

    Each case has two noisy views. The two binary findings define semantic
    relevance, while case_id is the independent split unit. Labels refer to
    the latent geometry, not model-generated reports.
    """
    if n < 12 or size < 16:
        raise ValueError("At least 12 cases and a 16-pixel grid are required")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    rows, images = [], []
    for case in range(n):
        left, right = (case // 2) % 2, case % 2
        for view in range(2):
            im = rng.normal(0.08, 0.025, (size, size)).astype(np.float32)
            for present, centre in [(left, 0.25), (right, 0.75)]:
                x = size * centre + rng.uniform(-1, 1)
                y = size * 0.5 + rng.uniform(-2, 2)
                mask = (xx - x) ** 2 + (yy - y) ** 2 <= rng.uniform(3, 5) ** 2
                if present:
                    im[mask] += 0.75
            im = np.clip(im, 0, 1)[None]
            image_id = f"syn-{seed}-{case:04d}-{view}"
            caption = f"left {'present' if left else 'absent'} right {'present' if right else 'absent'}"
            rows.append(
                dict(
                    image_id=image_id,
                    group_id=f"syn-{seed}-{case:04d}",
                    view=view,
                    left=left,
                    right=right,
                    caption=caption,
                    semantic_id=2 * left + right,
                    source="synthetic",
                    release="phantoms-v1",
                    digest=hashlib.sha256(im.tobytes()).hexdigest(),
                )
            )
            images.append(im)
    return pd.DataFrame(rows), np.stack(images)


def grouped_split(frame, seed=42):
    """Group split before learning; repeated views never cross partitions."""
    f = frame.copy().reset_index(drop=True)
    if f.image_id.duplicated().any():
        raise ValueError("Duplicate image identity")
    if f.groupby("digest").group_id.nunique().max() > 1:
        raise ValueError("Exact duplicates cross groups; reconcile before splitting")
    dev, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
            f, groups=f.group_id
        )
    )
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1).split(
            f.iloc[dev], groups=f.iloc[dev].group_id
        )
    )
    f["split"] = "test"
    f.loc[dev[a], "split"] = "train"
    f.loc[dev[b], "split"] = "validation"
    validate_split(f)
    return f


def validate_split(f):
    if f.image_id.duplicated().any() or f.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("Identity or group overlap")
    if f.groupby("digest").split.nunique().max() != 1:
        raise ValueError("Duplicate image across partitions")
    if set(f.split) != {"train", "validation", "test"}:
        raise ValueError("All three partitions required")


def patchify(x, p):
    """[B,C,H,W] -> [B,N,C*p*p], row-major; reject implicit cropping."""
    if x.ndim != 4 or p <= 0 or x.shape[-2] % p or x.shape[-1] % p:
        raise ValueError("Use a divisible image shape and positive patch size")
    b, c, h, w = x.shape
    return (
        x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c * p * p)
    )


VOCAB = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
    "left": 4,
    "right": 5,
    "present": 6,
    "absent": 7,
}


def tokenize(texts, limit=12):
    """Fixed teaching vocabulary, no fitted corpus statistics. Reject truncation."""
    encoded = [[1] + [VOCAB.get(t, 3) for t in s.split()] + [2] for s in texts]
    if not encoded or max(map(len, encoded)) > limit:
        raise ValueError("Empty input or text exceeds token budget")
    ids = torch.zeros((len(encoded), limit), dtype=torch.long)
    for i, seq in enumerate(encoded):
        ids[i, : len(seq)] = torch.tensor(seq)
    return ids, ids.ne(0)


# ========================== 02. Alignment and Loss ===========================
class DualEncoder(nn.Module):
    def __init__(self, p=8, dim=32, size=32):
        super().__init__()
        self.p = p
        self.visual = nn.Linear(p * p, dim)
        self.position = nn.Parameter(torch.randn((size // p) ** 2, dim) * 0.02)
        self.image_head = nn.Linear((size // p) ** 2 * dim, dim)
        self.text = nn.Embedding(len(VOCAB), dim, padding_idx=0)
        self.text_head = nn.Linear(12 * dim, dim)

    def forward(self, x, ids, mask):
        z = self.visual(patchify(x, self.p)) + self.position
        a = self.image_head(z.flatten(1))
        b = self.text_head((self.text(ids) * mask[..., None]).flatten(1))
        return F.normalize(a, dim=-1), F.normalize(b, dim=-1)


def contrastive_loss(a, b, positive, temperature=0.1, allowed=None):
    """Negative log probability mass of all relevant positives, symmetric."""
    if temperature <= 0 or positive.shape != (len(a), len(b)):
        raise ValueError("Invalid temperature or relevance shape")
    positive = positive.bool()
    allowed = torch.ones_like(positive) if allowed is None else allowed.bool()
    if (positive & ~allowed).any() or not positive.any(0).all() or not positive.any(1).all():
        raise ValueError("Each query needs an allowed positive")
    s = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / temperature

    def direction(z, p, m):
        return (
            torch.logsumexp(z.masked_fill(~m, -torch.inf), 1)
            - torch.logsumexp(z.masked_fill(~p, -torch.inf), 1)
        ).mean()

    return (direction(s, positive, allowed) + direction(s.T, positive.T, allowed.T)) / 2


def rank_gallery(similarity, query_ids, gallery_ids, positive):
    """Stable ID tie break; best relevant rank and fixed-gallery Recall@K."""
    s = np.asarray(similarity)
    pos = np.asarray(positive, dtype=bool)
    if (
        s.shape != pos.shape
        or s.shape != (len(query_ids), len(gallery_ids))
        or not np.isfinite(s).all()
    ):
        raise ValueError("Invalid gallery alignment")
    if len(set(query_ids)) != len(query_ids) or len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("Duplicate query/gallery IDs")
    if not pos.any(axis=1).all():
        raise ValueError("Query without reference positive")
    out = []
    for i, q in enumerate(query_ids):
        order = np.lexsort((np.asarray(gallery_ids), -s[i]))
        rank = int(np.flatnonzero(pos[i, order])[0]) + 1
        out.append(
            dict(
                query_id=q,
                top_id=gallery_ids[order[0]],
                rank=rank,
                reciprocal_rank=1 / rank,
                recall1=int(rank <= 1),
                recall5=int(rank <= 5),
                recall10=int(rank <= 10),
            )
        )
    return pd.DataFrame(out)


def wrong_images(frame, reference_column):
    """Deterministic within-partition wrong-case, opposite reference control."""
    f = frame.reset_index(drop=True)
    out = []
    for _, row in f.iterrows():
        ok = (
            (f.split == row.split)
            & (f.group_id != row.group_id)
            & (f[reference_column] != row[reference_column])
        )
        if not ok.any():
            raise ValueError("No eligible contradictory image")
        out.append(int(np.flatnonzero(ok)[0]))
    return np.array(out)


def image_baseline(x):
    """Handcrafted left/right intensity statistics, not a trained encoder."""
    a = np.asarray(x)
    mid = a.shape[-1] // 2
    return np.stack([a[..., :mid].mean((1, 2, 3)), a[..., mid:].mean((1, 2, 3))], 1)


# ======================= 03. Dual Encoder Experimental Fit =======================
def fit_dual_encoder(
    model, frame, images, token_ids, token_valid, device, *, epochs, learning_rate, seed
):
    """Fit only on Train; choose the lowest Validation multi-positive loss."""
    validate_split(frame)
    if epochs < 1:
        raise ValueError("Require at least one epoch.")
    x = torch.as_tensor(images, device=device)
    ids, valid = token_ids.to(device), token_valid.to(device)
    semantic = torch.as_tensor(frame.semantic_id.to_numpy(), device=device)
    train = frame.index[frame.split.eq("train")].to_numpy()
    validation = frame.index[frame.split.eq("validation")].to_numpy()
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    def batch_loss(rows):
        a, b = model(x[rows], ids[rows], valid[rows])
        return contrastive_loss(a, b, semantic[rows, None] == semantic[None, rows])

    history, best_loss, selected = [], float("inf"), None
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in np.array_split(rng.permutation(train), max(1, len(train) // 32)):
            optimiser.zero_grad()
            loss = batch_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite retrieval training loss.")
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            validation_loss = batch_loss(validation).item()
        if not np.isfinite(validation_loss):
            raise FloatingPointError("Non-finite retrieval Validation loss.")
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
