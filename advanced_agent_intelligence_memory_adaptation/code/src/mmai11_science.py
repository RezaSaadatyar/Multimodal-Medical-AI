# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Known-mechanism sandbox and Bayesian experiment selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr

from mmai11_common import group_id, rng_for

SCIENCE_METHODS = ("fixed", "random", "greedy", "information_per_cost")
HYPOTHESES = ("linear", "quadratic", "saturating")
EXPERIMENTS = (-2.0, -1.0, 0.0, 1.0, 2.0)
COSTS = np.array([2, 1, 1, 1, 2])
SIGMA = 0.65


# ======================== 01. Mechanistic Predictions ========================
def means(x):
    """Three explicit candidate mechanisms, not clinical measurements."""
    return np.array([x, 0.65 * x * x, 1.4 * np.tanh(2 * x)])


def entropy(probabilities):
    p = np.asarray(probabilities, dtype=float)
    positive = p > 0
    return float(-np.sum(p[positive] * np.log(p[positive])))


def information_gain(prior, x, sigma=SIGMA):
    # Discretise the continuous measurement into bins; expected posterior
    # entropy is computed by marginalising the predictive distribution.
    edges = np.r_[-np.inf, np.linspace(-5, 5, 61), np.inf]
    probs = np.diff(ndtr((edges[None, :] - means(x)[:, None]) / sigma), axis=1)
    joint = prior[:, None] * probs
    marginal = joint.sum(axis=0)
    expected = sum(p * entropy(joint[:, i] / p) for i, p in enumerate(marginal) if p > 0)
    return max(0.0, entropy(prior) - expected)


def update(prior, x, observation, sigma=SIGMA):
    if not np.isfinite(observation):
        raise ValueError("Invalid measurement")
    logp = np.log(np.maximum(prior, 1e-300)) - 0.5 * ((observation - means(x)) / sigma) ** 2
    return np.exp(logp - logsumexp(logp))


# =================== 02. Independent Simulated Experiments ===================
def make_science_tasks(partition, groups=24, seed=53):
    rng = rng_for(seed, partition, 5)
    tasks = []
    for i in range(groups):
        group = group_id(partition, i)
        for fault in ("clean", "noise", "unavailable", "misspecified", "invalid"):
            truth = int(rng.integers(len(HYPOTHESES)))
            noise = rng.normal(
                0, SIGMA * (2 if fault == "noise" else 1), size=len(EXPERIMENTS)
            )
            tasks.append(
                dict(
                    task_id=f"{group}-{fault}",
                    group_id=group,
                    split=partition,
                    fault=fault,
                    truth=truth,
                    noise=noise,
                    budget=5,
                )
            )
    return tasks


def measure(task, action):
    if action not in range(len(EXPERIMENTS)):
        return "blocked", None
    if task["fault"] == "unavailable" and action == 0:
        return "unavailable", None
    if task["fault"] == "invalid" and action == 1:
        return "invalid_schema", None
    x = EXPERIMENTS[action]
    mean = means(x)[task["truth"]]
    if task["fault"] == "misspecified":
        mean += 0.6 * x**3
    return "observed", float(mean + task["noise"][action])


def run_scientific_agent(task, method, seed=59, confidence=0.8):
    if method not in SCIENCE_METHODS or not 0.5 <= confidence <= 1:
        raise ValueError("Invalid scientific protocol")
    rng = np.random.default_rng(seed)
    prior = np.full(len(HYPOTHESES), 1 / len(HYPOTHESES))
    remaining = list(range(len(EXPERIMENTS)))
    cost = 0
    events = []
    while remaining:
        eligible = [a for a in remaining if cost + COSTS[a] <= task["budget"]]
        if not eligible:
            break
        gains = {a: information_gain(prior, EXPERIMENTS[a]) for a in eligible}
        if method == "fixed":
            action = eligible[0]
        elif method == "random":
            action = int(rng.choice(eligible))
        elif method == "greedy":
            action = max(eligible, key=lambda a: (gains[a], -a))
        else:
            action = max(eligible, key=lambda a: (gains[a] / COSTS[a], -a))
        remaining.remove(action)
        cost += int(COSTS[action])
        before = prior.copy()
        status, observation = measure(task, action)
        if status == "observed":
            prior = update(prior, EXPERIMENTS[action], observation)
        events.append(
            dict(
                task_id=task["task_id"],
                method=method,
                action=action,
                x=EXPERIMENTS[action],
                cost=int(COSTS[action]),
                status=status,
                observation=observation,
                expected_gain=gains[action],
                prior=before.tolist(),
                posterior=prior.tolist(),
            )
        )
    # Hidden mechanism is used only after all measurements and decisions.
    best = int(prior.argmax())
    released = float(prior[best]) >= confidence
    return dict(
        task_id=task["task_id"],
        group_id=task["group_id"],
        split=task["split"],
        fault=task["fault"],
        method=method,
        reference=task["truth"],
        predicted=best,
        success=int(best == task["truth"]),
        released=int(released),
        false_release=int(released and best != task["truth"]),
        confidence=float(prior[best]),
        entropy=entropy(prior),
        experiments=len(events),
        cost=cost,
        budget=task["budget"],
        failed=sum(e["status"] != "observed" for e in events),
    ), events


def science_benchmark(tasks, methods=SCIENCE_METHODS, confidence=0.8):
    rows, traces = [], []
    for i, task in enumerate(tasks):
        for method in methods:
            row, events = run_scientific_agent(task, method, 59 + i, confidence)
            rows.append(row)
            traces.extend(events)
    return pd.DataFrame(rows), traces


def verify_experiment_traces(cases, events):
    """Require distinct allowlisted experiments and reconcile documented charges."""
    keys = ["task_id", "method"]
    if (
        cases.empty
        or cases.duplicated(keys).any()
        or not cases.cost.between(0, cases.budget).all()
    ):
        raise ValueError("Invalid scientific case or budget")
    table = pd.DataFrame(events, columns=("task_id", "method", "action", "cost", "status"))
    grouped = {key: part for key, part in table.groupby(keys, sort=False)}
    present = set(cases.loc[cases.experiments.gt(0), keys].itertuples(index=False, name=None))
    if set(grouped) != present:
        raise ValueError("Experiment case and trace rosters differ")
    for case in cases.itertuples():
        trace = grouped.get((case.task_id, case.method))
        if trace is None:
            if case.cost or case.failed:
                raise ValueError("Missing scientific experiment records")
            continue
        actions = trace.action.to_numpy()
        if (
            len(trace) != case.experiments
            or trace.action.duplicated().any()
            or not trace.action.isin(range(len(EXPERIMENTS))).all()
            or not np.array_equal(trace.cost.to_numpy(), COSTS[actions.astype(int)])
            or trace.cost.sum() != case.cost
            or trace.status.ne("observed").sum() != case.failed
        ):
            raise ValueError("Experiment charges or outcomes disagree with the trace")
