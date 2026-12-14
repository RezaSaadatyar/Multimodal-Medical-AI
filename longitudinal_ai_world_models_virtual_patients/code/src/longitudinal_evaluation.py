# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Patient-level conformal forecast intervals and bounded simulator comparisons."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

KEY = ['patient_id', 'origin', 'horizon', 'split', 'task']


# ============================== 01. Conformal Q ==============================
def conformal_q(scores, alpha=0.1):
    scores = np.asarray(scores, float)
    if not 0 < alpha < 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Invalid calibration scores.')
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else float('inf')


# ======================== 02. Validate Prediction Pair =======================
def validate_prediction_pair(a, b):
    metadata = ["time_unit", "target_status"]
    if any((field in a) != (field in b) for field in metadata):
        raise ValueError("Incompatible prediction metadata.")
    keys = KEY + [field for field in metadata if field in a]
    for frame in (a, b):
        if frame[keys].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Missing or duplicated comparison keys.")
    paired = a.merge(
        b,
        on=keys,
        how="outer",
        suffixes=("_a", "_b"),
        indicator=True,
        validate="one_to_one",
    )
    if not paired._merge.eq("both").all() or not np.array_equal(
        paired.target_a.to_numpy(), paired.target_b.to_numpy(), equal_nan=True
    ):
        raise ValueError("Incompatible targets or prediction support.")
    return paired


# ============================= 03. Interval Audit ============================
def interval_audit(frame, alpha=0.1):
    """Use symmetric observed-horizon support for joint calibration and coverage."""
    if not 0 < alpha < 1:
        raise ValueError("Invalid alpha.")
    rows = []
    for model, g in frame.groupby("model"):
        evaluation = g[g.split.isin(["calibration", "test"])]
        horizons = np.sort(evaluation.horizon.unique())
        if set(evaluation.split) != {"calibration", "test"} or not len(
            horizons
        ):
            raise ValueError("Calibration/test support missing.")
        cal = evaluation[evaluation.split.eq("calibration")]
        test = evaluation[evaluation.split.eq("test")]
        if set(cal.patient_id) & set(test.patient_id):
            raise ValueError("Calibration/test overlap.")
        has_quantiles = {"lower", "upper"}.issubset(g) and evaluation[
            ["lower", "upper"]
        ].notna().all().all()
        cal = cal.dropna(subset=["target"])
        test = test.dropna(subset=["target"])
        for method in ("absolute", "cqr") if has_quantiles else ("absolute",):
            if method == "absolute":
                score = abs(cal.target - cal.prediction)
            else:
                score = np.maximum(
                    np.maximum(cal.lower - cal.target, cal.target - cal.upper),
                    0,
                )
            patient_scores = (
                cal.assign(score=score)
                .groupby(["patient_id", "horizon"])
                .score.max()
                .unstack()
                .reindex(columns=horizons)
            )
            complete_calibration = patient_scores.dropna().max(axis=1)
            for mode in ("horizon", "simultaneous"):
                covered = []
                for horizon in horizons:
                    scores = (
                        patient_scores[horizon].dropna()
                        if mode == "horizon"
                        else complete_calibration
                    )
                    q = conformal_q(scores, alpha) if len(scores) else np.inf
                    held = test[test.horizon.eq(horizon)]
                    if method == "absolute":
                        lower, upper = held.prediction - q, held.prediction + q
                    else:
                        lower, upper = held.lower - q, held.upper + q
                    patient = (
                        pd.DataFrame(
                            {
                                "patient_id": held.patient_id,
                                "hit": (held.target >= lower)
                                & (held.target <= upper),
                                "width": upper - lower,
                            }
                        )
                        .groupby("patient_id")
                        .agg({"hit": "all", "width": "mean"})
                    )
                    covered.append(patient.hit.rename(horizon))
                    hits = patient.hit.to_numpy(float)
                    lo = hi = coverage = np.nan
                    if len(hits) and len(scores):
                        rng = np.random.default_rng(59)
                        boot = rng.choice(
                            hits, (200, len(hits)), replace=True
                        ).mean(1)
                        lo, hi = np.quantile(boot, [0.025, 0.975])
                        coverage = hits.mean()
                    rows.append(
                        dict(
                            model=model,
                            method=method,
                            mode=mode,
                            horizon=horizon,
                            patients=len(patient),
                            calibration_patients=len(scores),
                            q=q,
                            coverage=coverage,
                            coverage_low=lo,
                            coverage_high=hi,
                            width=patient.width.mean(),
                        )
                    )
                if mode == "simultaneous":
                    joint = (
                        pd.concat(covered, axis=1)
                        .reindex(columns=horizons)
                        .dropna()
                        .all(1)
                    )
                    rows.append(
                        dict(
                            model=model,
                            method=method,
                            mode="joint",
                            horizon=-1,
                            patients=len(joint),
                            calibration_patients=len(complete_calibration),
                            q=q,
                            coverage=(
                                joint.mean()
                                if len(complete_calibration)
                                else np.nan
                            ),
                            width=np.nan,
                        )
                    )
    return pd.DataFrame(rows)


# ============================= 04. Paired Errors =============================
def paired_errors(a, b, seed=59):
    z = validate_prediction_pair(a, b).dropna(
        subset=['target_a', 'prediction_a', 'prediction_b']
    )
    z = z[z.split.eq('test')]
    out = []
    for h, g in z.groupby('horizon'):
        d = abs(g.prediction_b - g.target_b) - abs(g.prediction_a - g.target_a)
        p = d.groupby(g.patient_id).mean().to_numpy()
        rng = np.random.default_rng(seed)
        boot = rng.choice(p, (300, len(p)), replace=True).mean(1)
        out.append(
            dict(
                task='paired_absolute_error_delta',
                model=f'{b.model.iloc[0]} minus {a.model.iloc[0]}',
                horizon=h,
                patients=len(p),
                delta=p.mean(),
                low=np.quantile(boot, 0.025),
                high=np.quantile(boot, 0.975),
            )
        )
    return pd.DataFrame(out)


ACTIONS = np.array([0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90])


# =============================== 05. Simulator ===============================
def simulator(initial, rate, action, approx=False):
    """Known mathematical system, not a treatment-response model."""
    if not np.any(np.isclose(action, ACTIONS)):
        raise ValueError('Action outside registry.')
    fun = lambda t, z: -rate * z + action + (0 if approx else 0.08 * np.sin(z))
    return float(
        solve_ivp(fun, (0, 5), [initial], rtol=1e-8, atol=1e-10).y[0, -1]
    )


# =============================== 06. Scenarios ===============================
def scenarios(seed=59, n=40, budget=3):
    if not 1 <= budget <= len(ACTIONS):
        raise ValueError('Invalid budget.')
    rng = np.random.default_rng(seed)
    rows = []
    traces = []
    for i in range(n):
        initial = rng.uniform(0.5, 1.5)
        rate = rng.uniform(0.2, 0.5)
        estimated = rate + rng.normal(0, 0.04)
        for policy in ('fixed', 'deterministic', 'bounded_planner'):
            if policy == 'fixed':
                order = np.arange(budget)
            elif policy == 'deterministic':
                order = np.linspace(0, len(ACTIONS) - 1, budget, dtype=int)
            else:
                order = np.argsort(
                    [
                        abs(simulator(initial, estimated, a, True) - 1)
                        for a in ACTIONS
                    ]
                )[:budget]
            # Approximate simulator proposes actions; only queried reference values inform selection.
            results = []
            for step, k in enumerate(order):
                a = ACTIONS[k]
                true = simulator(initial, rate, a)
                approx = simulator(initial, estimated, a, True)
                loss = abs(true - 1) + 0.05 * a
                results.append((loss, a, true))
                traces.append(
                    dict(
                        scenario=i,
                        policy=policy,
                        step=step + 1,
                        action=a,
                        initial=initial,
                        rate=rate,
                        estimated_rate=estimated,
                        reference=true,
                        approx=approx,
                        discrepancy=true - approx,
                        loss=loss,
                        budget=budget,
                    )
                )
            loss, a, out = min(results)
            rows.append(
                dict(
                    scenario=i,
                    policy=policy,
                    action=a,
                    reference=out,
                    loss=loss,
                    queries=budget,
                    prior_sensitivity=abs(
                        simulator(initial, estimated + 0.1, a, True)
                        - simulator(initial, estimated - 0.1, a, True)
                    ),
                    out_of_support=int(not 0.2 <= estimated <= 0.5),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(traces)


# =========================== 06. Stress Calibration ==========================
def stress_audit(base, stress, alpha=0.1):
    """Audit intervals under controlled shifts using original calibration only."""
    records = []
    for (model, condition, h), g in stress.groupby(
        ['model', 'condition', 'horizon']
    ):
        c = base[
            (base.model == model)
            & (base.split == 'calibration')
            & (base.horizon == h)
        ].dropna(subset=['target', 'prediction'])
        if c.empty or set(c.patient_id) & set(g.patient_id):
            raise ValueError('Invalid stress calibration roles.')
        q = conformal_q(
            abs(c.target - c.prediction).groupby(c.patient_id).max(), alpha
        )
        g = g.dropna(subset=['target', 'prediction'])
        e = abs(g.target - g.prediction)
        records.append(
            dict(
                model=model,
                condition=condition,
                horizon=h,
                patients=g.patient_id.nunique(),
                mae=e.groupby(g.patient_id).mean().mean(),
                coverage=(e <= q).groupby(g.patient_id).all().mean(),
                width=2 * q,
                q=q,
            )
        )
    return pd.DataFrame(records)
