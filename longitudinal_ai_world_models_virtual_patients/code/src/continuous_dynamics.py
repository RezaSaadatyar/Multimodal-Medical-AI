# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Known linear dynamics, forward filtering and differentiable irregular ODEs."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
from scipy.linalg import expm
import torch
from torch import nn

A = np.array([[-0.15, 0.45], [-0.3, -0.12]])
H = np.array([[1.0, 0.0], [0.0, 1.0]])


# =============================== 01. Transition ==============================
def transition(dt):
    if dt < 0:
        raise ValueError('Time must not reverse.')
    return expm(A * dt)


# ================================= 02. Kalman ================================
def kalman(times, values, masks, measurement_var=0.04):
    """Forward-only Kalman updates; the known system has zero process noise."""
    z = np.zeros(2)
    p = np.eye(2)
    last = 0.0
    filtered = []
    cov = []
    innovations = []
    for t, y, m in zip(times, values, masks):
        f = transition(t - last)
        z = f @ z
        p = f @ p @ f.T
        if m.any():
            h = H[m]
            r = np.eye(m.sum()) * measurement_var
            v = y[m] - h @ z
            s = h @ p @ h.T + r
            k = np.linalg.solve(s, h @ p).T
            z = z + k @ v
            j = np.eye(2) - k @ h
            p = j @ p @ j.T + k @ r @ k.T
            innovations.extend(v.tolist())
        filtered.append(z.copy())
        cov.append(p.copy())
        last = t
    return np.array(filtered), np.array(cov), np.array(innovations)


# ============================ 03. Simulate System ============================
def simulate_system(n=120, seed=55):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0.1, 5, (n, 9)), axis=1)
    states = np.array(
        [
            [transition(t) @ z for t in ts]
            for ts, z in zip(times, rng.normal(size=(n, 2)))
        ]
    )
    mask = rng.random(states.shape) > 0.18
    values = np.where(mask, states + rng.normal(0, 0.2, states.shape), 0)
    return (
        times.astype('float32'),
        values.astype('float32'),
        mask,
        states.astype('float32'),
    )


# =============================== 04. Integrate ===============================
def integrate(f, z, dt, steps=8, method='rk4'):
    """Differentiable fixed substeps over each individual elapsed interval."""
    if steps < 1 or (dt < 0).any():
        raise ValueError('Invalid time step.')
    h = dt.reshape(-1, 1) / steps
    for _ in range(steps):
        k = f(z)
        if method == 'euler':
            z = z + h * k
        elif method == 'rk4':
            l = f(z + h * k / 2)
            m = f(z + h * l / 2)
            n = f(z + h * m)
            z = z + h * (k + 2 * l + 2 * m + n) / 6
        else:
            raise ValueError('Unknown solver.')
    return z


# =============================== 05. Neuralode ===============================
class NeuralODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(5, 16, batch_first=True)
        self.init = nn.Linear(16, 2)
        self.field = nn.Sequential(
            nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2)
        )

    def forward(self, t, v, m, future, steps=8):
        gaps = torch.diff(t, dim=1, prepend=torch.zeros_like(t[:, :1]))
        _, h = self.encoder(
            torch.cat(
                [
                    torch.where(m, v, torch.zeros_like(v)),
                    m.float(),
                    gaps.unsqueeze(-1),
                ],
                -1,
            )
        )
        z = self.init(h[-1])
        last = t[:, -1]
        out = []
        for i in range(future.shape[1]):
            z = integrate(self.field, z, future[:, i] - last, steps)
            out.append(z)
            last = future[:, i]
        return torch.stack(out, 1)


# ========================== 06. Dynamics Experiment ==========================
def prepare_dynamics(n=120, seed=55):
    t, v, m, truth = simulate_system(n, seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    tr, va, te = np.split(order, [int(n * 0.6), int(n * 0.8)])
    cut = 6
    return t, v, m, truth, tr, va, te, cut


def known_system_forecast(data):
    t, v, m, _, _, _, _, cut = data
    filt = []
    predictions = []
    covariance = []
    for ti, vi, mi in zip(t, v, m):
        z, p, _ = kalman(ti[:cut], vi[:cut], mi[:cut])
        filt.append(z)
        covariance.append(p)
        predictions.append(
            [transition(float(tt - ti[cut - 1])) @ z[-1] for tt in ti[cut:]]
        )
    return np.asarray(filt), np.asarray(covariance), np.asarray(predictions)


def train_neural_dynamics(data, *, epochs=25, seed=55):
    t, v, m, truth, tr, va, _, cut = data
    torch.manual_seed(seed)
    net = NeuralODE()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    tt, vv, mm, yy = map(torch.tensor, (t, v, m, truth))
    best = float('inf')
    state = None
    # Known future reference is a supervised synthetic target, not an inference input.
    for _ in range(epochs):
        net.train()
        pred = net(tt[tr, :cut], vv[tr, :cut], mm[tr, :cut], tt[tr, cut:])
        loss = (pred - yy[tr, cut:]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val = float(
                (
                    net(tt[va, :cut], vv[va, :cut], mm[va, :cut], tt[va, cut:])
                    - yy[va, cut:]
                )
                .square()
                .mean()
            )
        if val < best:
            best = val
            state = copy.deepcopy(net.state_dict())
    if state is None:
        raise RuntimeError('No finite ODE fit.')
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        ode = net(tt[:, :cut], vv[:, :cut], mm[:, :cut], tt[:, cut:]).numpy()
        coarse = net(
            tt[:, :cut], vv[:, :cut], mm[:, :cut], tt[:, cut:], steps=2
        ).numpy()
    return ode, coarse, best


def collect_dynamics(data, known, neural, *, epochs=25, seed=55):
    t, v, m, truth, _, va, te, cut = data
    filtered, covariance, pred = known
    ode, coarse, best = neural
    n = len(t)
    rows = []
    for name, p in [('known_kalman', pred), ('neural_ode', ode)]:
        for j in range(3):
            rows.append(
                dict(
                    task='known_system',
                    model=name,
                    split='test',
                    step=j + 1,
                    patients=len(te),
                    mae=float(abs(p[te, j] - truth[te, cut + j]).mean()),
                )
            )
    rows.append(
        dict(
            task='solver_sensitivity',
            model='neural_ode',
            split='test',
            step=0,
            patients=len(te),
            mae=float(abs(coarse[te] - ode[te]).mean()),
        )
    )
    roles = np.full(n, 'train', dtype='U11')
    roles[va] = 'validation'
    roles[te] = 'test'
    return (
        dict(
            time=t,
            observations=v,
            mask=m,
            simulator_truth=truth,
            filtered=filtered,
            covariance=covariance,
            kalman_forecast=pred,
            neural_forecast=ode,
            split=roles,
        ),
        pd.DataFrame(rows),
        dict(
            seed=seed,
            epochs=epochs,
            steps=8,
            train_loss_target='known simulated future state',
            validation_mse=best,
        ),
    )


def dynamics_experiment(n=120, epochs=25, seed=55):
    data = prepare_dynamics(n=n, seed=seed)
    return collect_dynamics(
        data,
        known_system_forecast(data),
        train_neural_dynamics(data, epochs=epochs, seed=seed),
        epochs=epochs,
        seed=seed,
    )
