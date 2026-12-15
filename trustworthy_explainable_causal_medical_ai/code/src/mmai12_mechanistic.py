# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small controlled token model, activation patching and sparse features."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


# ============================= 01. Token fixture =============================
def token_fixture(n, seed):
    """Four tokens: CLS, signal, distractor, shortcut; binary task."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    distractor = rng.integers(0, 2, n)
    shortcut = np.where(rng.random(n) < .85, y, 1-y)
    x = np.column_stack([np.zeros(n, dtype=int), 1+y, 3+distractor, 5+shortcut])
    return torch.as_tensor(x, dtype=torch.long), torch.as_tensor(y, dtype=torch.long)


# ============================== 02. TokenModel ===============================
class TokenModel(nn.Module):
    """One residual attention block; patch at embedding or block output."""
    def __init__(self, width=16):
        super().__init__()
        self.embedding = nn.Embedding(7, width)
        self.position = nn.Parameter(torch.zeros(4, width))
        self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, width*2), nn.ReLU(),
                                nn.Linear(width*2, width))
        self.head = nn.Linear(width, 2)

    def forward(self, tokens, patch=None, return_states=False):
        h = self.embedding(tokens)+self.position
        if patch is not None and patch[0] == "embedding":
            h = h.clone()
            h[:, patch[1]] = patch[2]
        embedding = h
        a, _ = self.attn(h, h, h, need_weights=False)
        h = h+a
        h = h+self.ff(h)
        if patch is not None and patch[0] == "block":
            h = h.clone()
            h[:, patch[1]] = patch[2]
        logits = self.head(h[:, 0])
        if return_states:
            return logits, {"embedding": embedding, "block": h}
        return logits


# ============================ 03. Fit token model ============================
def fit_token_model(x, y, seed=51, epochs=80):
    torch.manual_seed(seed)
    model = TokenModel()
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model.eval()


# ================================ 04. Margin =================================
def margin(logits, y):
    return (logits.gather(1, y[:, None])-logits.gather(1, (1-y)[:, None])).squeeze(1)


# ============================= 05. Patch effects =============================
def patch_effects(model, clean, corrupt, y, seed=7):
    """Paired margin changes, with a different-case shuffle when possible."""
    if clean.shape != corrupt.shape or len(clean) != len(y):
        raise ValueError("Paired fixtures must align")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(y), generator=generator)
    permutation = torch.empty_like(order)
    permutation[order] = order.roll(1)
    records = []
    with torch.no_grad():
        logits, states = model(clean, return_states=True)
        corrupt_logits, _ = model(corrupt, return_states=True)
        original, damaged = margin(logits, y), margin(corrupt_logits, y)
        contrast = original-damaged
        for layer in ("embedding", "block"):
            for pos in range(clean.shape[1]):
                activation = states[layer][:, pos]
                controls = [("clean", activation), ("zero", torch.zeros_like(activation))]
                if len(y) > 1:
                    controls.insert(1, ("shuffled", activation[permutation]))
                for control, source in controls:
                    patched = margin(model(corrupt, patch=(layer, pos, source)), y)
                    effect = patched-damaged
                    for i in range(len(y)):
                        denominator = float(contrast[i])
                        records.append((i, layer, pos, control, float(effect[i]),
                                        denominator, float(effect[i])/denominator
                                        if abs(denominator) > 1e-5 else np.nan))
    return records


# =========================== 06. SparseAutoencoder ===========================
class SparseAutoencoder(nn.Module):
    def __init__(self, width, latent):
        super().__init__()
        self.encoder = nn.Linear(width, latent)
        self.decoder = nn.Linear(latent, width)

    def forward(self, x):
        z = torch.relu(self.encoder(x))
        return self.decoder(z), z


# ======================== 07. Fit sparse autoencoder =========================
def fit_sparse_autoencoder(x, seed=52, epochs=60, penalty=.02):
    torch.manual_seed(seed)
    model = SparseAutoencoder(x.shape[-1], 2*x.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for _ in range(epochs):
        opt.zero_grad()
        reconstruction, latent = model(x)
        loss = (reconstruction-x).square().mean()+penalty*latent.abs().mean()
        loss.backward()
        opt.step()
    return model.eval()
