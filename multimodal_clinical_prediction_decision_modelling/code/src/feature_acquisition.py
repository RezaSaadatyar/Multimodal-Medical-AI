# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Bounded simulated feature revelation, information gain and learned policy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from clinical_tasks import group_split, attach_split

COSTS = np.array([1.0, 2.0, 3.0, 1.5, 4.0])
BUDGETS = (0.0, 2.0, 4.0, 7.0, 12.0)
PENALTY = 0.04
ABSTAIN_LOSS = 0.20


# ==================== 01. Independent Simulated Scenario =====================


def simulate_acquisition(n=750, seed=88):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.30, n)
    prob = np.where(
        y[:, None] == 1,
        np.array([0.72, 0.84, 0.90, 0.64, 0.92]),
        np.array([0.30, 0.24, 0.20, 0.39, 0.10]),
    )
    x = rng.binomial(1, prob)
    f = pd.DataFrame(x, columns=[f'f{i}' for i in range(len(COSTS))])
    f['target'] = y
    f['record_id'] = [f'acq-r{i:05d}' for i in range(n)]
    f['patient_id'] = f.record_id
    f['site'] = 'simulated'
    return attach_split(f, group_split(f, seed))


def entropy(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


# ================== 02. Train-fitted Posterior and Utility ===================


class RevealModel:
    """Train-only smoothed Bernoulli Naive Bayes; hidden values never passed."""

    def __init__(self, x, y):
        x = np.asarray(x)
        y = np.asarray(y)
        self.prior = (y.sum() + 1) / (len(y) + 2)
        if not np.isin(x, [0, 1]).all() or not np.isin(y, [0, 1]).all():
            raise ValueError('Binary simulator required.')
        self.q = np.stack(
            [(x[y == k].sum(0) + 1) / ((y == k).sum() + 2) for k in [0, 1]]
        )

    def posterior(self, state):
        s = np.asarray(state)
        m = s >= 0
        if not np.isin(s, [-1, 0, 1]).all():
            raise ValueError('State must encode unrevealed as -1.')
        ll = np.where(
            s[m] == 1,
            np.log(self.q[1, m] / self.q[0, m]),
            np.log((1 - self.q[1, m]) / (1 - self.q[0, m])),
        )
        return float(expit(logit(self.prior) + ll.sum()))

    def expected(self, state, j):
        p = self.posterior(state)
        q = (1 - p) * self.q[0, j] + p * self.q[1, j]
        v0 = state.copy()
        v1 = state.copy()
        v0[j] = 0
        v1[j] = 1
        return q, self.posterior(v0), self.posterior(v1)

    def information_gain(self, state, j):
        q, p0, p1 = self.expected(state, j)
        return float(
            entropy(self.posterior(state))
            - (1 - q) * entropy(p0)
            - q * entropy(p1)
        )

    def utility_gain(self, state, j):
        q, p0, p1 = self.expected(state, j)
        loss = lambda p: min(p, 1 - p, ABSTAIN_LOSS)
        return float(
            loss(self.posterior(state))
            - (1 - q) * loss(p0)
            - q * loss(p1)
            - PENALTY * COSTS[j]
        )


# ===================== 03. Permitted Actions and Context =====================


def allowed(state, remaining):
    return np.flatnonzero(
        (np.asarray(state) < 0) & (COSTS <= remaining + 1e-9)
    )


def context(state, remaining, j, model):
    onehot = np.eye(len(COSTS))[j]
    p = model.posterior(state)
    return np.r_[
        state,
        state >= 0,
        remaining,
        p,
        entropy(p),
        onehot,
        p * onehot,
        model.information_gain(state, j),
        COSTS[j],
    ]


def terminal_loss(p, y):
    if min(p, 1 - p) > ABSTAIN_LOSS:
        return ABSTAIN_LOSS
    return float((p >= 0.5) != y)


# ====================== 04. Contextual Reward Learning =======================


def train_bandit(x, y, model, seed=88):
    """Train-only simulator: estimate one-step improvement from random contexts.

    This is supervised contextual reward learning, not causal off-policy
    estimation from clinical logs. All counterfactual revelations are allowed
    only because the controlled simulator supplies complete training features.
    """
    rng = np.random.default_rng(seed)
    contexts = []
    rewards = []
    for row, label in zip(x, y):
        for budget in BUDGETS[1:]:
            s = np.full(len(COSTS), -1)
            remaining = budget
            while len(a := allowed(s, remaining)):
                p = model.posterior(s)
                for j in a:
                    new = s.copy()
                    new[j] = row[j]
                    contexts.append(context(s, remaining, j, model))
                    rewards.append(
                        terminal_loss(p, label)
                        - terminal_loss(model.posterior(new), label)
                        - PENALTY * COSTS[j]
                    )
                j = rng.choice(a)
                s[j] = row[j]
                remaining -= COSTS[j]
    return Ridge(alpha=5.0).fit(contexts, rewards)


# =================== 05. Policy and Environment Separation ===================


def choose(policy, state, remaining, model, rng, bandit=None):
    a = allowed(state, remaining)
    if not len(a):
        return None
    if policy == 'fixed':
        return int(a[0])
    if policy == 'random':
        return int(rng.choice(a))
    if policy == 'greedy_information':
        score = [model.information_gain(state, j) / COSTS[j] for j in a]
        return int(a[np.argmax(score)]) if max(score) > 0 else None
    if policy == 'greedy_utility':
        score = [model.utility_gain(state, j) for j in a]
    elif policy == 'contextual_bandit':
        score = bandit.predict(
            [context(state, remaining, j, model) for j in a]
        )
    else:
        raise ValueError('Unknown policy.')
    return int(a[np.argmax(score)]) if max(score) > 0 else None


def episode(x, policy, budget, model, rng, bandit=None):
    """Environment alone accesses hidden values, never the policy or outcome."""
    state = np.full(len(COSTS), -1)
    remaining = float(budget)
    trace = []
    while True:
        p = model.posterior(state)
        j = choose(policy, state.copy(), remaining, model, rng, bandit)
        if j is None:
            action = 'abstain' if min(p, 1 - p) > ABSTAIN_LOSS else 'stop'
            trace.append(
                dict(
                    step=len(trace),
                    action=action,
                    feature=-1,
                    revealed_value=-1,
                    cost=0.0,
                    remaining=remaining,
                    probability=p,
                    state=' '.join(map(str, state)),
                )
            )
            break
        if j not in allowed(state, remaining):
            raise RuntimeError('Policy attempted unauthorised action.')
        old = ' '.join(map(str, state))
        state[j] = x[j]
        remaining -= COSTS[j]
        trace.append(
            dict(
                step=len(trace),
                action='reveal',
                feature=int(j),
                revealed_value=int(x[j]),
                cost=float(COSTS[j]),
                remaining=remaining,
                probability=p,
                state=old,
            )
        )
    return trace


# ====================== 06. Held-out Budget Evaluation =======================


def fit_acquisition(frame, *, seed=88):
    """Learn the reveal model and contextual reward from Training alone."""
    features = [f"f{i}" for i in range(len(COSTS))]
    tr = frame[frame.split.eq("train")]
    x, y = tr[features].to_numpy(), tr.target.to_numpy()
    model = RevealModel(x, y)
    return model, train_bandit(x, y, model, seed)


def evaluate_policy(frame, policy, model, bandit, *, seed=88):
    """Apply one fixed policy to both held-out splits and every fixed budget."""
    features = [f"f{i}" for i in range(len(COSTS))]
    seeds = [seed, seed + 1, seed + 2] if policy == "random" else [seed]
    all_rows, summaries = [], []
    for role in ("validation", "test"):
        f = frame[frame.split.eq(role)]
        for run in seeds:
            for budget in BUDGETS:
                rng = np.random.default_rng(run)
                ends = []
                for row, target, record in zip(
                    f[features].to_numpy(), f.target, f.record_id
                ):
                    trace = episode(row, policy, budget, model, rng, bandit)
                    all_rows.extend(
                        dict(
                            record_id=record,
                            split=role,
                            policy=policy,
                            seed=run,
                            budget=budget,
                            **step,
                        )
                        for step in trace
                    )
                    end = trace[-1]
                    p = end["probability"]
                    covered = end["action"] == "stop"
                    cost = budget - end["remaining"]
                    ends.append(
                        (
                            cost,
                            len(trace) - 1,
                            covered,
                            float((p >= 0.5) != target),
                            terminal_loss(p, target),
                            (p - target) ** 2,
                        )
                    )
                a = np.asarray(ends, float)
                coverage = a[:, 2].mean()
                conditional_error = (
                    a[a[:, 2] == 1, 3].mean() if coverage else np.nan
                )
                summaries.append(
                    dict(
                        task="controlled_acquisition",
                        split=role,
                        policy=policy,
                        seed=run,
                        budget=budget,
                        n=len(a),
                        mean_cost=a[:, 0].mean(),
                        mean_count=a[:, 1].mean(),
                        coverage=coverage,
                        selective_error=conditional_error,
                        mean_decision_loss=a[:, 4].mean(),
                        mean_objective=(a[:, 4] + PENALTY * a[:, 0]).mean(),
                        brier=a[:, 5].mean(),
                        budget_violations=int((a[:, 0] > budget + 1e-8).sum()),
                    )
                )
    return pd.DataFrame(all_rows), pd.DataFrame(summaries)


def combine_acquisition_runs(runs, model, bandit, *, seed=88):
    traces, summaries = zip(*runs.values())
    trace = pd.concat(traces, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    # Retain original split-first output ordering and stable policy order.
    trace = trace.sort_values(
        "split", ascending=False, kind="stable"
    ).reset_index(drop=True)
    summary = summary.sort_values(
        "split", ascending=False, kind="stable"
    ).reset_index(drop=True)
    val = (
        summary[summary.split.eq("validation")]
        .groupby(["budget", "policy"])
        .mean_objective.mean()
    )
    selected = {str(b): val.loc[b].idxmin() for b in BUDGETS}
    cfg = {
        "source": "synthetic.mmai04.acquisition",
        "release": "1.0",
        "seed": seed,
        "costs": COSTS.tolist(),
        "budgets": list(BUDGETS),
        "cost_unit": "simulated unit",
        "lambda": PENALTY,
        "abstain_loss": ABSTAIN_LOSS,
        "prior": float(model.prior),
        "conditional_probabilities": model.q.tolist(),
        "bandit_coef": bandit.coef_.tolist(),
        "bandit_intercept": float(bandit.intercept_),
        "validation_selected": selected,
    }
    return trace, summary, cfg


def evaluate_acquisition(frame, seed=88):
    model, bandit = fit_acquisition(frame, seed=seed)
    runs = {
        policy: evaluate_policy(frame, policy, model, bandit, seed=seed)
        for policy in (
            "fixed",
            "random",
            "greedy_information",
            "greedy_utility",
            "contextual_bandit",
        )
    }
    return combine_acquisition_runs(runs, model, bandit, seed=seed)
