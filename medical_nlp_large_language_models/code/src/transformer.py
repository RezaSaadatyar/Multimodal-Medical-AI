# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small educational PyTorch transformer; no pretrained-model claims."""
from __future__ import annotations

import math

import torch
from torch import nn


# ===================== 01. Scaled Dot-product Attention ======================
def scaled_attention(q, k, v, allowed):
    """q,k,v: [batch, heads, tokens, head_dim]; True means allowed.

    All-masked queries yield zero attention rather than NaN.
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    allowed = torch.broadcast_to(allowed.bool(), scores.shape)
    safe = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weight = safe.softmax(-1) * allowed
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(
        torch.finfo(weight.dtype).tiny)
    return weight @ v, weight


def attention_mask(valid, causal=True):
    valid = valid.bool()
    allowed = valid[:, None, :, None] & valid[:, None, None, :]
    if causal:
        allowed = allowed & torch.ones(valid.shape[1], valid.shape[1],
                                       dtype=torch.bool, device=valid.device).tril()
    return allowed


# ======================== 02. Educational Transformer ========================
class TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("Width must be divisible by number of heads.")
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width)
        self.proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(),
                                 nn.Linear(4*width, width))

    def forward(self, x, allowed):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(
            b, t, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4)
        y, weights = scaled_attention(q, k, v, allowed)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x)), weights


class EducationalLM(nn.Module):
    def __init__(self, vocab, width=48, heads=4, layers=2, max_length=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width, padding_idx=0)
        self.position = nn.Embedding(max_length, width)
        self.blocks = nn.ModuleList(
            TransformerBlock(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab)
        self.max_length = max_length

    def forward(self, ids, valid, causal=True):
        if ids.ndim != 2 or valid.shape != ids.shape:
            raise ValueError("Expected aligned [B,T] tokens and validity.")
        if ids.shape[1] > self.max_length:
            raise ValueError("Sequence exceeds learned position table.")
        x = self.embedding(ids) + self.position(
            torch.arange(ids.shape[1], device=ids.device))
        allowed = attention_mask(valid, causal)
        for block in self.blocks:
            x, weights = block(x, allowed)
        return self.head(self.norm(x)), weights


def causal_loss(logits, ids, valid):
    target = ids[:, 1:].masked_fill(~(valid[:, 1:] & valid[:, :-1]), -100)
    return token_loss(logits[:, :-1], target)


def token_loss(logits, target):
    count = int(target.ne(-100).sum())
    if count == 0:
        raise ValueError("No valid supervised tokens.")
    total = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                        target.reshape(-1), ignore_index=-100,
                                        reduction="sum")
    return total / count, count


def masked_tokens(ids, valid, mask_id, generator=None):
    """Select valid non-special positions; supervise selected tokens only."""
    chosen = (torch.rand(ids.shape, generator=generator, device=ids.device)
              < .25) & valid & ids.ge(5)
    if not chosen.any():
        eligible = (valid & ids.ge(5)).nonzero()
        if not len(eligible):
            raise ValueError("No maskable tokens.")
        chosen[tuple(eligible[0])] = True
    return ids.masked_fill(chosen, mask_id), ids.masked_fill(~chosen, -100)


# ================== 03. Language Modelling Objective and Fit ==================
def objective_loss(model, ids, valid, *, causal, mask_seed=None):
    """Score shifted next tokens or selected bidirectional mask positions."""
    if causal:
        logits, _ = model(ids, valid)
        return causal_loss(logits, ids, valid)
    generator = None
    if mask_seed is not None:
        generator = torch.Generator(device=ids.device).manual_seed(mask_seed)
    masked, target = masked_tokens(ids, valid, mask_id=4, generator=generator)
    logits, _ = model(masked, valid, causal=False)
    return token_loss(logits, target)


def fit_educational_lm(model, partitions, *, objective, epochs, learning_rate):
    """Train a single objective and reload its lowest Validation NLL weights."""
    if objective not in {"causal", "masked"} or epochs < 1:
        raise ValueError("Require a known LM objective and at least one epoch.")
    causal = objective == "causal"
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history, best, state = [], float("inf"), None
    for epoch in range(epochs):
        for split in ("train", "validation"):
            training = split == "train"
            model.train(training)
            with torch.set_grad_enabled(training):
                loss, count = objective_loss(
                    model, *partitions[split], causal=causal,
                    mask_seed=42 + epoch if training else 100)
                if training:
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
            nll = loss.item()
            if not math.isfinite(nll):
                raise FloatingPointError(f"Non-finite {objective} {split} loss.")
            history.append(dict(objective=objective, epoch=epoch, split=split,
                                nll=nll, valid_tokens=count))
            if not training and nll < best:
                best = nll
                state = {key: value.detach().cpu().clone()
                         for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), history


# =========================== 04. Educational Decoding ========================
@torch.no_grad()
def generate(model, ids, steps=8, temperature=1., top_k=None, eos=2, top_p=1.,
             *, greedy=False):
    """Decode one unpadded sequence; stop at EOS, never sample padding."""
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0 or ids.eq(0).any():
        raise ValueError("Generation expects a single nonempty unpadded sequence.")
    if steps < 0 or temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling parameters.")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive.")
    if ids[0, -1].item() == eos:
        return ids
    for _ in range(steps):
        logits, _ = model(ids[:, -model.max_length:],
                          torch.ones_like(ids[:, -model.max_length:]).bool())
        score = logits[:, -1] / temperature
        score[:, 0] = -torch.inf
        if top_k is not None:
            cutoff = score.topk(min(top_k, score.shape[-1])).values[:, -1:]
            score = score.masked_fill(score < cutoff, -torch.inf)
        if top_p < 1:
            values, order = score.sort(descending=True)
            drop = values.softmax(-1).cumsum(-1) - values.softmax(-1) >= top_p
            score = score.scatter(-1, order, values.masked_fill(drop, -torch.inf))
        nxt = score.argmax(-1, keepdim=True) if greedy else torch.multinomial(score.softmax(-1), 1)
        ids = torch.cat([ids, nxt], dim=1)
        if ids.shape[0] == 1 and nxt.item() == eos:
            break
    return ids
