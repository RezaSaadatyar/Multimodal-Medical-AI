# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact PyTorch teaching encoders and validation-selected frozen features."""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


# =========================== 01. Visual Encoders =============================
class VisualCNN(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Conv2d(16, dim, 3, padding=1),
                                 nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class VisualViT(nn.Module):
    def __init__(self, side=32, patch=8, dim=32):
        super().__init__()
        self.patch = nn.Conv2d(1, dim, patch, stride=patch)
        self.position = nn.Parameter(torch.zeros(1, (side // patch)**2, dim))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 64, batch_first=True), 2)

    def forward(self, x):
        z = self.patch(x).flatten(2).transpose(1, 2)
        return self.encoder(z + self.position).mean(1)


# ========================= 02. Masked Language Encoder ========================
class TextEncoder(nn.Module):
    def __init__(self, vocab_size, length=24, dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.position = nn.Embedding(length, dim)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 64, batch_first=True), 1)

    def forward(self, ids):
        mask = ids != 0
        if not mask.any(1).all():
            raise ValueError('Empty token sequence.')
        z = self.embedding(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        z = self.encoder(z, src_key_padding_mask=~mask)
        return (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)


# ========================= 03. Signal and Motion Models =======================
class TemporalEncoder(nn.Module):
    """Input N,C,T; fixed complete time windows; zeroed leads + explicit masks."""
    def __init__(self, channels, kind='cnn', dim=32):
        super().__init__()
        self.kind = kind
        self.project = nn.Conv1d(2*channels, dim, 1)
        if kind == 'cnn':
            self.net = nn.Sequential(nn.Conv1d(dim, dim, 5, padding=2), nn.ReLU())
        elif kind == 'tcn':
            self.net = nn.ModuleList([nn.Conv1d(dim, dim, 3, dilation=d) for d in (1, 2, 4)])
        elif kind == 'gru':
            self.net = nn.GRU(dim, dim, batch_first=True)
        elif kind == 'transformer':
            self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 64, batch_first=True), 1)
        else:
            raise ValueError(kind)

    def forward(self, x):
        # Second half of channels contains availability (1 measured, 0 masked).
        if x.ndim != 3 or x.shape[1] != self.project.in_channels:
            raise ValueError('Expected N,C,T with value and observation channels.')
        valid_time = x[:,x.shape[1]//2:].gt(0).any(1)
        if not valid_time.any(1).all():
            raise ValueError('Every record needs observed time samples.')
        z = self.project(x)
        if self.kind == 'tcn':
            for layer in self.net:
                z = z + F.relu(layer(F.pad(z, (2*layer.dilation[0], 0))))
        elif self.kind == 'gru':
            z = self.net(z.transpose(1, 2))[0].transpose(1, 2)
        elif self.kind == 'transformer':
            t = torch.arange(z.shape[-1], device=z.device, dtype=z.dtype)
            k = torch.arange(0, z.shape[1], 2, device=z.device, dtype=z.dtype)
            phase = t[:, None] / (10000 ** (k / z.shape[1]))
            pos = torch.stack((phase.sin(), phase.cos()), -1).flatten(1)
            z = self.net(z.transpose(1, 2) + pos, src_key_padding_mask=~valid_time).transpose(1, 2)
        else:
            z = self.net(z)
        return (z * valid_time[:,None]).sum(-1) / valid_time.sum(-1,keepdim=True)


class MotionSTGCN(nn.Module):
    """Input N,C,T,V, adjacency explicitly defines V skeletal nodes."""
    def __init__(self, channels, adjacency, dim=32):
        super().__init__()
        a = torch.as_tensor(adjacency, dtype=torch.float32)
        if (a.ndim != 2 or a.shape[0] != a.shape[1] or not torch.isfinite(a).all()
                or (a < 0).any() or not torch.allclose(a,a.T)):
            raise ValueError('Invalid graph adjacency.')
        a = a + torch.eye(len(a))
        self.register_buffer('adjacency', a / a.sum(1, keepdim=True))
        self.net = nn.Sequential(nn.Conv2d(channels, dim, 1), nn.ReLU(),
                                 nn.Conv2d(dim, dim, (5, 1), padding=(2, 0)), nn.ReLU())

    def forward(self, x):
        if x.shape[-1] != len(self.adjacency):
            raise ValueError('Graph node mismatch.')
        return self.net(torch.einsum('nctv,wv->nctw', x, self.adjacency)).mean((2, 3))


# ========================== 04. Structured Encoders ==========================
class TabularMLP(nn.Module):
    def __init__(self, n_features, dim=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, dim))

    def forward(self, x):
        return self.net(x)


class TabularTransformer(nn.Module):
    def __init__(self, n_features, dim=32):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, dim) * .1)
        self.bias = nn.Parameter(torch.zeros(n_features, dim))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 64, batch_first=True), 1)

    def forward(self, x):
        return self.encoder(x.unsqueeze(-1) * self.weight + self.bias).mean(1)


# ======================== 05. Supervised Feature Training =====================
def supervised_features(encoder, x, y, split, device, *, seed=42, epochs=6, dim=32):
    """Fit classifier on train; select epoch by validation loss, freeze encoder."""
    torch.manual_seed(seed)
    encoder = encoder.to(device)
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    process = psutil.Process()
    rss_start = process.memory_info().rss
    x = torch.as_tensor(x)
    y = torch.as_tensor(y, dtype=torch.long)
    train = np.flatnonzero(split == 'train')
    val = np.flatnonzero(split == 'validation')
    if not len(train) or not len(val) or len(x)!=len(y) or len(y)!=len(split):
        raise ValueError('Invalid aligned training and validation data.')
    classes = np.unique(y[train].numpy())
    if not np.array_equal(classes, np.arange(len(classes))) or len(classes)<2 or not np.isin(y[val].numpy(),classes).all():
        raise ValueError('Training must include contiguous class indices and validation-compatible labels.')
    head = nn.Linear(dim, int(y[train].max())+1).to(device)
    model = nn.Sequential(encoder, head)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(x[train], y[train]), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best, selected, selected_epoch = float('inf'), None, None
    start = perf_counter()
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = F.cross_entropy(model(x[val].to(device)), y[val].to(device)).item()
        if loss < best:
            best, selected, selected_epoch = loss, deepcopy(model.state_dict()), epoch+1
    if selected is None:
        raise RuntimeError('No finite validation loss.')
    model.load_state_dict(selected)
    encoder.eval()
    with torch.no_grad():
        features = torch.cat([encoder(b.to(device)).cpu() for b in x.split(64)]).numpy()
    return features, {'validation_loss': best, 'selected_epoch': selected_epoch,
                      'epochs': epochs, 'seed': seed, 'seconds': perf_counter()-start,
                      'device': str(device), 'n_train': len(train), 'n_validation': len(val),
                      'rss_start_bytes': rss_start, 'rss_end_bytes': process.memory_info().rss,
                      'peak_cuda_bytes': torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                      'encoder_parameters': sum(p.numel() for p in encoder.parameters()),
                      'trainable_parameters': sum(p.numel() for p in model.parameters())}, encoder


# ======================= 06. Category and Assay Tokens ========================
class CategoricalTabularEncoder(nn.Module):
    """Four numeric/missingness inputs and one train-vocabulary category ID."""
    def __init__(self, vocabulary_size, dim=32):
        super().__init__()
        self.scalar_weight = nn.Parameter(torch.randn(4, dim)*.1)
        self.scalar_bias = nn.Parameter(torch.zeros(4, dim))
        self.category = nn.Embedding(vocabulary_size, dim)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim,4,64,batch_first=True),1)

    def forward(self, x):
        if x.ndim!=2 or x.shape[1]!=5 or not torch.all(x[:,-1]==x[:,-1].long()):
            raise ValueError('Expected four numeric fields and one integer category ID.')
        z = x[:,:4,None]*self.scalar_weight + self.scalar_bias
        category = self.category(x[:,-1].long()).unsqueeze(1)
        return self.encoder(torch.cat((z,category),dim=1)).mean(1)


class MolecularTokenEncoder(nn.Module):
    """Gene/token ID and log-normalised count pairs, not a molecular foundation model."""
    def __init__(self, vocabulary_size, n_tokens, dim=32):
        super().__init__()
        self.n_tokens = n_tokens
        self.embedding = nn.Embedding(vocabulary_size,dim)
        self.project = nn.Sequential(nn.Linear(dim+1,dim),nn.ReLU(),nn.Linear(dim,dim))

    def forward(self, x):
        if x.ndim!=2 or x.shape[1]!=2*self.n_tokens:
            raise ValueError('Expected aligned expression and token ID halves.')
        expression, tokens = x.split(self.n_tokens,dim=1)
        if not torch.all(tokens==tokens.long()) or (expression<0).any():
            raise ValueError('Invalid count/token mapping.')
        embedding = self.embedding(tokens.long())
        encoded = self.project(torch.cat((embedding,expression.unsqueeze(-1)),dim=-1))
        weights = expression.unsqueeze(-1)
        return (encoded*weights).sum(1)/weights.sum(1).clamp_min(1e-8)
