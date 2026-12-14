# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent reference populations and held-out trajectory phenotyping."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


# ========================== 01. Normative Reference ==========================
def normative_reference(n=180, seed=56):
    rng = np.random.default_rng(seed)
    age = rng.uniform(40, 75, n)
    group = rng.integers(0, 3, n)
    group[: n // 2] = (
        0  # explicitly reference-eligible first half, not selected by measured outcome
    )
    site = rng.integers(0, 2, n)
    time = np.arange(5, dtype=float)
    x = age[:, None] + time
    mu = 0.03 * (x - 55) + 0.002 * (x - 55) ** 2 + 0.25 * site[:, None]
    drift = (
        np.where(group == 1, 0.22, np.where(group == 2, -0.22, 0))[:, None]
        * time
    )
    y = mu + drift + rng.normal(0, 0.25, (n, 1)) + rng.normal(0, 0.15, (n, 5))
    return x, site, y, group


# ============================== 02. Trajectoryae =============================
class TrajectoryAE(nn.Module):
    def __init__(self, variational=False):
        super().__init__()
        self.variational = variational
        self.enc = nn.Sequential(
            nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 4 if variational else 2)
        )
        self.dec = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 5))

    def forward(self, x):
        z = self.enc(x)
        if not self.variational:
            return self.dec(z), z, z.new_tensor(0.0)
        mu, lv = z.chunk(2, 1)
        lv = lv.clamp(-6, 4)
        zz = mu + torch.randn_like(mu) * torch.exp(lv / 2)
        return (
            self.dec(zz),
            mu,
            0.5 * (mu.square() + lv.exp() - lv - 1).sum(1).mean(),
        )


# ============================ 03. Norm Experiment ============================
def prepare_normative(n=180, seed=56):
    """Use independent reference and phenotype populations and frozen roles."""
    x, site, y, group = normative_reference(n, seed)
    rng = np.random.default_rng(seed)
    ref = rng.permutation(np.arange(n // 2))
    fit, calibration, ref_test = np.split(
        ref, [int(len(ref) * 0.6), int(len(ref) * 0.8)]
    )
    target = rng.permutation(np.arange(n // 2, n))
    tr, te = np.split(target, [int(len(target) * 0.65)])
    roles = {
        "reference_train": fit,
        "reference_calibration": calibration,
        "reference_test": ref_test,
        "phenotype_train": tr,
        "phenotype_test": te,
    }
    return x, site, y, group, roles


def fit_normative_reference(data, name):
    """Fit one conditional norm on reference Train and scale residuals on Calibration."""
    x, site, y, _, roles = data
    fit, cal = roles["reference_train"], roles["reference_calibration"]
    n, visits = y.shape
    design = np.column_stack([x.ravel(), np.repeat(site, visits)])
    flat = y.ravel()
    idx = (fit[:, None] * visits + np.arange(visits)).ravel()
    converged = None
    if name == "hierarchical_mixed":
        import statsmodels.api as sm

        age = design[:, 0] - 55
        design = np.column_stack(
            [np.ones(len(design)), age, age**2, design[:, 1]]
        )
        mixed = sm.MixedLM(
            flat[idx], design[idx], groups=np.repeat(fit, visits)
        ).fit(reml=True, method="powell", disp=False)
        norm = (design @ np.asarray(mixed.fe_params)).reshape(n, visits)
        scale = np.ones_like(y)
        converged = bool(mixed.converged)
    else:
        models = {
            "linear": Ridge(1.0),
            "spline_gam": make_pipeline(
                ColumnTransformer(
                    [
                        (
                            "age_spline",
                            SplineTransformer(n_knots=5, degree=3),
                            [0],
                        ),
                        ("site", "passthrough", [1]),
                    ]
                ),
                Ridge(0.1),
            ),
            "gp": GaussianProcessRegressor(
                kernel=RBF([10.0, 1.0]) + WhiteKernel(0.1),
                normalize_y=True,
                optimizer=None,
            ),
        }
        model = models[name].fit(design[idx], flat[idx])
        if name == "gp":
            mean, std = model.predict(design, return_std=True)
            norm, scale = mean.reshape(n, visits), std.reshape(n, visits)
        else:
            norm, scale = model.predict(design).reshape(
                n, visits
            ), np.ones_like(y)
    res = y - norm
    scale = np.maximum(scale, 1e-6)
    sigma = scale * max(
        float(np.sqrt(np.mean((res[cal] / scale[cal]) ** 2))), 1e-6
    )
    support = (
        (x >= x[fit].min())
        & (x <= x[fit].max())
        & np.isin(site[:, None], np.unique(site[fit]))
    )
    role = np.empty(n, object)
    for label, ids in roles.items():
        role[ids] = label
    rows = [
        (
            p,
            j,
            x[p, j],
            site[p],
            role[p],
            name,
            y[p, j],
            norm[p, j],
            sigma[p, j],
            res[p, j] / sigma[p, j],
            bool(support[p, j]),
        )
        for p in range(n)
        for j in range(visits)
    ]
    metrics = []
    for label in ("reference_calibration", "reference_test", "phenotype_test"):
        ids = roles[label]
        row = dict(
            task="normative",
            model=name,
            split=label,
            patients=len(ids),
            mae=float(abs(res[ids]).mean()),
            coverage=float((abs(res[ids]) <= 1.96 * sigma[ids]).mean()),
            width=float((3.92 * sigma[ids]).mean()),
            out_of_support=int((~support[ids]).sum()),
        )
        if converged is not None:
            row["converged"] = converged
        metrics.append(row)
    frame = pd.DataFrame(
        rows,
        columns=[
            "patient_id",
            "visit",
            "age",
            "site",
            "split",
            "model",
            "simulated_value",
            "norm",
            "residual_scale",
            "deviation",
            "in_reference_support",
        ],
    )
    return frame, metrics, res


def fit_trajectory_phenotype(data, residuals, kind, *, epochs=40, seed=56):
    """Learn a fixed trajectory representation and assign held-out subjects."""
    _, _, _, group, roles = data
    tr, te = roles["phenotype_train"], roles["phenotype_test"]
    z = StandardScaler().fit(residuals[tr]).transform(residuals)
    assigned, rows = [], []
    for run_seed in (seed, seed + 1):
        if kind == "classical":
            embedding = z
        else:
            torch.manual_seed(run_seed)
            net = TrajectoryAE(kind == "vae")
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            tensor = torch.tensor(z, dtype=torch.float32)
            for _ in range(epochs):
                predicted, _, kl = net(tensor[tr])
                loss = (predicted - tensor[tr]).square().mean() + 0.05 * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                _, latent, _ = net(tensor)
                embedding = latent.numpy()
        cluster = KMeans(3, n_init=10, random_state=run_seed).fit(
            embedding[tr]
        )
        predicted = cluster.predict(embedding[te])
        assigned.append(predicted)
        for patient, label in zip(te, predicted):
            rows.append(
                (
                    patient,
                    kind,
                    run_seed,
                    label,
                    int(group[patient]),
                    "phenotype_test",
                )
            )
    metrics = dict(
        task="phenotype",
        model=kind,
        split="phenotype_test",
        patients=len(te),
        ari_reference=adjusted_rand_score(group[te], assigned[0]),
        ari_stability=adjusted_rand_score(*assigned),
    )
    frame = pd.DataFrame(
        rows,
        columns=[
            "patient_id",
            "model",
            "seed",
            "cluster",
            "simulated_group",
            "split",
        ],
    )
    return frame, metrics


def collect_normative_runs(reference_runs, phenotype_runs):
    norms = pd.concat(
        [frame for frame, _, _ in reference_runs.values()], ignore_index=True
    )
    assignments = pd.concat(
        [frame for frame, _ in phenotype_runs.values()], ignore_index=True
    )
    metrics = [row for _, rows, _ in reference_runs.values() for row in rows]
    metrics.extend(row for _, row in phenotype_runs.values())
    return norms, assignments, pd.DataFrame(metrics)


def norm_experiment(n=180, epochs=40, seed=56):
    data = prepare_normative(n=n, seed=seed)
    reference = {
        name: fit_normative_reference(data, name)
        for name in ("linear", "spline_gam", "gp", "hierarchical_mixed")
    }
    phenotypes = {
        name: fit_trajectory_phenotype(
            data,
            reference["spline_gam"][2],
            name,
            epochs=epochs,
            seed=seed,
        )
        for name in ("classical", "ae", "vae")
    }
    return collect_normative_runs(reference, phenotypes)
