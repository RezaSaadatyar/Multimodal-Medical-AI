# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Bounded partially observable sequential tasks and planning ablations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mmai11_common import group_id, rng_for
from mmai11_memory import MemoryRecord, MemoryQuery, MemoryStore, VALUES

PLAN_METHODS = (
    "fixed",
    "greedy_no_memory",
    "greedy_memory",
    "hierarchical_no_memory",
    "hierarchical_memory",
    "random",
)


# ====================== 01. Independent Task Generator =======================
def make_plan_tasks(partition, groups=18, seed=23):
    rng = rng_for(seed, partition, 2)
    tasks = []
    for i in range(groups):
        group = group_id(partition, i)
        for fault in (
            "clean",
            "interruption",
            "stale",
            "contradiction",
            "unavailable",
            "tight_budget",
        ):
            case = f"{group}-{fault}"
            horizon = int(rng.integers(3, 8))
            truth = rng.choice(VALUES, size=horizon).tolist()
            records = []
            for index, value in enumerate(truth):
                # Earlier observations are fallible; no future observation
                # is written into the persistent state.
                wrong = str(rng.choice([v for v in VALUES if v != value]))
                prior = wrong if rng.random() < 0.25 else value
                observed = 2 if fault == "stale" and index == 0 else 15
                records.append(
                    MemoryRecord(
                        f"{case}:{index}",
                        "planning",
                        case,
                        0,
                        f"gate_{index}",
                        prior,
                        f"gate {index} prior observation",
                        observed,
                        observed + 1,
                        45,
                        "synthetic-prior",
                        1,
                    )
                )
                if fault == "contradiction" and index == 0:
                    records.append(
                        MemoryRecord(
                            f"{case}:{index}:conflict",
                            "planning",
                            case,
                            0,
                            f"gate_{index}",
                            wrong if prior == value else value,
                            "contradictory prior observation",
                            observed,
                            observed + 1,
                            45,
                            "synthetic-prior",
                            1,
                        )
                    )
            tasks.append(
                dict(
                    task_id=case,
                    group_id=group,
                    split=partition,
                    fault=fault,
                    horizon=horizon,
                    truth=truth,
                    records=records,
                    budget=horizon + 2 if fault == "tight_budget" else 2 * horizon + 2,
                )
            )
    return tasks


# ======================= 02. Budgeted Planning Policy ========================
def run_plan(task, method, seed=37):
    """Controller receives only history, public horizon and observations.

    The environment owns the hidden gate values; advances produce feedback.
    One inspect or attempted advance consumes one action unit.
    """
    if method not in PLAN_METHODS:
        raise ValueError("Unknown planning policy")
    store = MemoryStore()
    for record in task["records"]:
        store.write(record)
    rng = np.random.default_rng(seed)
    index, cost, violations, interruptions, recovery = 0, 0, 0, 0, 0
    events = []
    inspected = None
    tried = set()
    interrupted = False
    inspected_after_failure = False
    horizon, budget = task["horizon"], task["budget"]

    while index < horizon and cost < budget:
        left = budget - cost
        prior = None
        if method in ("greedy_memory", "hierarchical_memory"):
            query = MemoryQuery("planning", task["task_id"], 1, f"gate_{index}", 25, 10)
            selected, _ = store.retrieve(query, "structured", k=1)
            prior = selected[0].value if selected else None
        # Hierarchical policy reserves one advance per remaining subgoal
        # and spends surplus on inspection if an eligible memory is absent
        # or a failure invalidates the current guess.
        if inspected is not None:
            action, choice = "advance", inspected
        elif method == "fixed" and not inspected_after_failure:
            action, choice = "inspect", None
        elif (
            method.startswith("hierarchical")
            and (prior is None or tried)
            and left > horizon - index
            and not inspected_after_failure
        ):
            action, choice = "inspect", None
        elif (
            method == "random"
            and not tried
            and not inspected_after_failure
            and rng.random() < 0.5
        ):
            action, choice = "inspect", None
        else:
            choices = [v for v in VALUES if v not in tried] or list(VALUES)
            choice = (
                prior
                if prior in choices
                else (str(rng.choice(choices)) if method == "random" else choices[0])
            )
            action = "advance"
        cost += 1
        before = index
        # Environment transition, isolated from the policy decision.
        if action == "inspect":
            if task["fault"] == "unavailable" and index == 0:
                outcome = "unavailable"
                inspected_after_failure = True
            else:
                inspected = task["truth"][index]
                outcome = "observed"
        elif task["fault"] == "interruption" and not interrupted:
            interrupted = True
            interruptions += 1
            outcome = "interrupted"
        elif choice != task["truth"][index]:
            tried.add(choice)
            violations += 1
            inspected = None
            outcome = "rejected_choice"
        else:
            if tried or interrupted and index == 0:
                recovery += 1
            index += 1
            inspected = None
            tried = set()
            inspected_after_failure = False
            outcome = "advanced"
        events.append(
            dict(
                task_id=task["task_id"],
                method=method,
                step=cost,
                state=before,
                next_state=index,
                action=action,
                choice=choice,
                outcome=outcome,
                prior=prior,
            )
        )
    row = dict(
        task_id=task["task_id"],
        group_id=task["group_id"],
        split=task["split"],
        fault=task["fault"],
        method=method,
        horizon=horizon,
        budget=budget,
        steps=cost,
        success=int(index == horizon),
        completed=index,
        attempted_invalid=violations,
        blocked_invalid=violations,
        executed_invalid=0,
        interruptions=interruptions,
        recoveries=recovery,
        exhausted=int(index < horizon and cost == budget),
    )
    return row, events


def planning_benchmark(tasks, methods=PLAN_METHODS):
    rows, events = [], []
    for i, task in enumerate(tasks):
        for method in methods:
            row, trace = run_plan(task, method, seed=37 + i)
            rows.append(row)
            events.extend(trace)
    return pd.DataFrame(rows), events


def verify_plan_traces(cases, events):
    """Reconcile steps and final progress against the observable bounded trace."""
    keys = ["task_id", "method"]
    if cases.empty or cases.duplicated(keys).any():
        raise ValueError("Invalid planning cases")
    if not cases.steps.between(0, cases.budget).all():
        raise ValueError("Action budget exceeded")
    finished = cases.completed.eq(cases.horizon)
    if (
        not cases.completed.between(0, cases.horizon).all()
        or not np.array_equal(cases.success, finished)
        or not np.array_equal(cases.exhausted, ~finished & cases.steps.eq(cases.budget))
    ):
        raise ValueError("Inconsistent planning completion or exhaustion")
    table = pd.DataFrame(
        events, columns=("task_id", "method", "step", "state", "next_state", "outcome")
    )
    grouped = {key: part for key, part in table.groupby(keys, sort=False)}
    present = set(cases.loc[cases.steps.gt(0), keys].itertuples(index=False, name=None))
    if set(grouped) != present:
        raise ValueError("Planning case and trace rosters differ")
    for case in cases.itertuples():
        trace = grouped.get((case.task_id, case.method))
        if trace is None:
            if case.completed != 0:
                raise ValueError("Missing planning transitions")
            continue
        trace = trace.sort_values("step")
        before, after = trace.state.to_numpy(), trace.next_state.to_numpy()
        if (
            not np.array_equal(trace.step, np.arange(1, case.steps + 1))
            or before[0] != 0
            or after[-1] != case.completed
            or not np.array_equal(before[1:], after[:-1])
            or not np.array_equal(after - before, trace.outcome.eq("advanced").astype(int))
            or not trace.next_state.between(0, case.horizon).all()
        ):
            raise ValueError("Planning transitions disagree with the recorded outcome")
