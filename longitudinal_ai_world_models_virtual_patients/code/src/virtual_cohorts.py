# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Conditional trajectory generators and individual updating on simulated data."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from continuous_dynamics import kalman, simulate_system, transition


# ================================= 01. Cohort ================================
def cohort(n=300, seed=58):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 2, n)
    a = rng.normal(0.6 * c, 1, n)
    b = rng.normal(0.1 + 0.2 * c, 0.15, n)
    y = a[:, None] + b[:, None] * np.arange(4) + rng.normal(0, 0.15, (n, 4))
    category = (a + rng.normal(0, 0.5, n) > 0).astype(float)
    return np.column_stack([y, category]).astype('float32'), c


# ================================ 02. Resample ===============================
def resample(x, c, condition, rng):
    return np.stack([x[rng.choice(np.flatnonzero(c == k))] for k in condition])


# ================================= 03. Copula ================================
def copula(x, c, condition, rng):
    out = np.empty((len(condition), x.shape[1]))
    for k in (0, 1):
        a = x[c == k]
        n = len(a)
        z = np.column_stack(
            [norm.ppf((rankdata(col) - 0.5) / n) for col in a.T]
        )
        cov = np.corrcoef(z, rowvar=False)
        cov = np.nan_to_num(cov)
        np.fill_diagonal(cov, 1)
        cov = 0.95 * cov + 0.05 * np.eye(a.shape[1])
        s = rng.multivariate_normal(
            np.zeros(a.shape[1]), cov, size=(condition == k).sum()
        )
        u = norm.cdf(s)
        for j in range(a.shape[1]):
            out[condition == k, j] = np.sort(a[:, j])[
                np.minimum((u[:, j] * n).astype(int), n - 1)
            ]
    return out


# ================================== 04. Cvae =================================
class CVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 8))
        self.dec = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 5))

    def loss(self, x, c):
        mu, lv = self.enc(torch.cat([x, c], 1)).chunk(2, 1)
        lv = lv.clamp(-6, 4)
        p = self.dec(
            torch.cat([mu + torch.randn_like(mu) * torch.exp(lv / 2), c], 1)
        )
        return (
            (p[:, :4] - x[:, :4]).square().mean()
            + nn.functional.binary_cross_entropy_with_logits(p[:, 4], x[:, 4])
            + 0.05 * (mu.square() + lv.exp() - lv - 1).sum(1).mean()
        )

    def sample(self, c):
        p = self.dec(torch.cat([torch.randn(len(c), 4), c], 1))
        return torch.cat(
            [p[:, :4], torch.bernoulli(torch.sigmoid(p[:, 4:]))], 1
        )


# ================================ 05. Coupling ===============================
class Coupling(nn.Module):
    def __init__(self, flip):
        super().__init__()
        self.flip = flip
        self.net = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 4))

    def forward(self, x, c, inverse=False):
        a, b = x.chunk(2, 1)
        if self.flip:
            a, b = b, a
        s, t = self.net(torch.cat([a, c], 1)).chunk(2, 1)
        s = s.tanh()
        b = (b - t) * torch.exp(-s) if inverse else b * torch.exp(s) + t
        return (torch.cat([b, a], 1) if self.flip else torch.cat([a, b], 1)), (
            -s if inverse else s
        ).sum(1)


# ============================ 06. Conditionalflow ============================
class ConditionalFlow(nn.Module):
    """Continuous flow plus conditional Bernoulli for discrete output."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Coupling(i % 2) for i in range(4)])
        self.cat = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))

    def transform(self, x, c, inverse=False):
        d = x.new_zeros(len(x))
        for layer in (reversed(self.layers) if inverse else self.layers):
            x, logdet = layer(x, c, inverse)
            d += logdet
        return x, d

    def loss(self, x, c):
        z, d = self.transform(x[:, :4], c)
        logits = self.cat(torch.cat([x[:, :4], c], 1)).squeeze(1)
        return (
            0.5 * z.square().sum(1) - d
        ).mean() + nn.functional.binary_cross_entropy_with_logits(
            logits, x[:, 4]
        )

    def sample(self, c):
        x, _ = self.transform(torch.randn(len(c), 4), c, True)
        b = torch.bernoulli(torch.sigmoid(self.cat(torch.cat([x, c], 1))))
        return torch.cat([x, b], 1)


# ============================= 07. Mixeddiffusion ============================
class MixedDiffusion(nn.Module):
    """Gaussian DDPM and binary symmetric Markov corruption, jointly denoised."""

    def __init__(self, steps=20):
        super().__init__()
        self.steps = steps
        beta = torch.linspace(0.02, 0.22, steps)
        self.register_buffer('beta', beta)
        self.register_buffer('abar', torch.cumprod(1 - beta, 0))
        self.register_buffer('bitprod', torch.cumprod(1 - beta, 0))
        self.net = nn.Sequential(
            nn.Linear(7, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 5),
        )

    def denoise(self, z, b, c, t):
        return self.net(
            torch.cat([z, b, c, t.float().reshape(-1, 1) / self.steps], 1)
        )

    def loss(self, x, c):
        t = torch.randint(self.steps, (len(x),))
        a = self.abar[t, None]
        eps = torch.randn_like(x[:, :4])
        z = a.sqrt() * x[:, :4] + (1 - a).sqrt() * eps
        prob = (1 - self.bitprod[t, None]) / 2
        b = torch.where(torch.rand_like(prob) < prob, 1 - x[:, 4:], x[:, 4:])
        p = self.denoise(z, b, c, t)
        return (
            p[:, :4] - eps
        ).square().mean() + nn.functional.binary_cross_entropy_with_logits(
            p[:, 4:], x[:, 4:]
        )

    def sample(self, c):
        z = torch.randn(len(c), 4)
        b = torch.bernoulli(torch.full_like(c, 0.5))
        for j in reversed(range(self.steps)):
            t = torch.full((len(c),), j)
            p = self.denoise(z, b, c, t)
            beta = self.beta[j]
            a = self.abar[j]
            prev = self.abar[j - 1] if j else a.new_tensor(1.0)
            z = (z - beta * p[:, :4] / torch.sqrt(1 - a)) / torch.sqrt(
                1 - beta
            )
            if j:
                z += torch.sqrt(
                    beta * (1 - prev) / (1 - a)
                ) * torch.randn_like(z)
            # Marginalise q(b_(t-1) | b_t,b_0) against predicted b_0 posterior.
            x0 = torch.sigmoid(p[:, 4:])
            flip = beta / 2
            prior_flip = (
                1 - (self.bitprod[j - 1] if j else a.new_tensor(1.0))
            ) / 2
            likelihood1 = torch.where(b.bool(), 1 - flip, flip)
            likelihood0 = 1 - likelihood1

            def posterior(prior):
                return (
                    likelihood1
                    * prior
                    / (
                        likelihood1 * prior + likelihood0 * (1 - prior)
                    ).clamp_min(1e-8)
                )

            prob = x0 * posterior(1 - prior_flip) + (1 - x0) * posterior(
                prior_flip
            )
            b = torch.bernoulli(prob)
        return torch.cat([z, b], 1)


# ================================ 08. Fidelity ===============================
def fidelity(g, r):
    """Use only defined off-diagonal correlation pairs; report their support."""

    def kernel(a, b):
        return np.exp(-cdist(a, b, 'sqeuclidean') / 4)

    def corr(a):
        centered = a - a.mean(0)
        n = np.linalg.norm(centered, axis=0)
        den = n[:, None] * n[None, :]
        return np.divide(
            centered.T @ centered,
            den,
            out=np.full_like(den, np.nan, dtype=float),
            where=den > 0,
        )

    diff = abs(corr(g) - corr(r))
    valid = np.triu(np.isfinite(diff), 1)
    return dict(
        marginal_mae=float(abs(g.mean(0) - r.mean(0)).mean()),
        dependence_mae=float(diff[valid].mean()) if valid.any() else np.nan,
        defined_correlation_pairs=int(valid.sum()),
        transition_mae=float(
            abs(
                np.diff(g[:, :4], axis=1).mean(0)
                - np.diff(r[:, :4], axis=1).mean(0)
            ).mean()
        ),
        mmd2=float(
            kernel(g, g).mean() + kernel(r, r).mean() - 2 * kernel(g, r).mean()
        ),
        diversity=float(np.unique(g, axis=0).shape[0] / len(g)),
    )


# ========================== 09. Generator Experiment =========================
def prepare_generation(n=300, seed=58):
    """Share the Training-fitted representation and held-out condition schedule."""
    x, c = cohort(n, seed)
    rng = np.random.default_rng(seed)
    tr, te = np.split(rng.permutation(n), [int(n * 0.7)])
    scaler = StandardScaler().fit(x[tr, :4])
    xs = x.copy()
    xs[:, :4] = scaler.transform(x[:, :4])
    return (xs, c, tr, te, scaler), rng


def neural_batch_schedules(data, rng, epochs):
    """Draw each Training schedule once so experiment cells can rerun independently."""
    _, _, tr, _, _ = data
    size = max(1, len(tr) // 32)
    return {
        name: [
            np.array_split(rng.permutation(tr), size) for _ in range(epochs)
        ]
        for name in ("cvae", "flow", "mixed_diffusion")
    }


def fit_generator(name, data, schedule, *, seed=58):
    """Train one conditional generator and sample on the common held-out conditions."""
    xs, c, _, te, _ = data
    torch.manual_seed(seed)
    net = {
        "cvae": CVAE,
        "flow": ConditionalFlow,
        "mixed_diffusion": MixedDiffusion,
    }[name]()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    ct = torch.tensor(c[:, None], dtype=torch.float32)
    tx = torch.tensor(xs)
    for epoch in schedule:
        for batch in epoch:
            loss = net.loss(tx[batch], ct[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net.sample(ct[te]).numpy()


def evaluate_generators(data, samples):
    xs, c, tr, te, sc = data
    cond, test = c[te], xs[te]
    allrows = []
    metrics = []
    privacy = []
    baseline = mean_absolute_error(
        test[:, 3],
        Ridge(1.0)
        .fit(np.column_stack([xs[tr, :3], c[tr]]), xs[tr, 3])
        .predict(np.column_stack([test[:, :3], cond])),
    )
    for name, g in samples.items():
        if not np.isfinite(g).all() or not np.isin(g[:, 4], [0, 1]).all():
            raise ValueError(f'Invalid generated values: {name}')
        for k in (0, 1):
            metrics.append(
                dict(
                    task='conditional_generation',
                    model=name,
                    condition=k,
                    generated=int((cond == k).sum()),
                    reference=int((cond == k).sum()),
                    **fidelity(g[cond == k], test[cond == k]),
                )
            )
        dt = cdist(g, xs[tr]).min(1)
        dh = cdist(g, test).min(1)
        pred = (
            Ridge(1.0)
            .fit(np.column_stack([g[:, :3], cond]), g[:, 3])
            .predict(np.column_stack([test[:, :3], cond]))
        )
        privacy.append(
            dict(
                model=name,
                train_nearest_mean=dt.mean(),
                holdout_nearest_mean=dh.mean(),
                exact_training_duplicates=int((dt < 1e-7).sum()),
                synthetic_to_reference_mae=mean_absolute_error(
                    test[:, 3], pred
                ),
                reference_to_reference_mae=baseline,
            )
        )
        un = g.copy()
        un[:, :4] = sc.inverse_transform(g[:, :4])
        f = pd.DataFrame(
            un,
            columns=['visit0', 'visit1', 'visit2', 'visit3', 'binary_feature'],
        )
        f['condition'] = cond
        f['model'] = name
        f['origin_status'] = 'generated_from_synthetic'
        f['generated_id'] = [f'{name}-{i}' for i in range(len(f))]
        allrows.append(f)
    return (
        pd.concat(allrows, ignore_index=True),
        pd.DataFrame(metrics),
        pd.DataFrame(privacy),
    )


def individual_update(seed=58):
    # Individual-linked state update against an independently simulated next state.
    t, v, m, truth = simulate_system(50, seed + 10)
    err_prior = []
    err_update = []
    for ti, vi, mi, yi in zip(t, v, m, truth):
        z, _, _ = kalman(ti[:5], vi[:5], mi[:5])
        prior = transition(ti[6] - ti[4]) @ z[-1]
        z, _, _ = kalman(ti[:6], vi[:6], mi[:6])
        updated = transition(ti[6] - ti[5]) @ z[-1]
        err_prior.append(abs(prior - yi[6]).mean())
        err_update.append(abs(updated - yi[6]).mean())
    metrics_row = dict(
        task='individual_update',
        model='known_system_filter',
        condition=-1,
        generated=0,
        reference=len(t),
        prior_mae=np.mean(err_prior),
        updated_mae=np.mean(err_update),
    )
    return metrics_row


def generator_experiment(n=300, epochs=80, seed=58):
    data, rng = prepare_generation(n=n, seed=seed)
    xs, c, tr, te, _ = data
    samples = {
        "resampling": resample(xs[tr], c[tr], c[te], rng),
        "copula": copula(xs[tr], c[tr], c[te], rng),
    }
    schedules = neural_batch_schedules(data, rng, epochs)
    for name, schedule in schedules.items():
        samples[name] = fit_generator(name, data, schedule, seed=seed)
    generated, metrics, privacy = evaluate_generators(data, samples)
    metrics = pd.concat(
        [metrics, pd.DataFrame([individual_update(seed)])], ignore_index=True
    )
    return generated, metrics, privacy
