# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent scenario references, matched comparisons and current-stage artefacts."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import os
import time

import numpy as np
import pandas as pd

from agent_cases import FAULTS, scenarios
from agent_contracts import Budget, observation_error
from agent_runtime import run_episode


# ================ 01. Evaluation of Complete Scenario Rosters ================
def benchmark(roster, split, methods, budget=None, router=None, faults=FAULTS):
    """Each method receives a fresh equivalent environment; no label enters policy."""
    if len(set(methods)) != len(methods) or not methods:
        raise ValueError("Methods must be distinct")
    budget = budget or Budget()
    rows, traces = [], []
    for method in methods:
        for task, sandbox, reference in scenarios(roster, split, faults):
            start = time.perf_counter()
            verdict, ep = run_episode(task, sandbox, method, budget, router)
            latency = 1000 * (time.perf_counter() - start)
            calls = [e for e in ep.events if e["event"] == "call"]
            released = verdict["status"] == "released"
            correct = (
                verdict["status"] == reference["expected_status"]
                and verdict["answer"] == reference["expected"]
            )
            # Independent exact source/marker support check, separate from release logic.
            cited = set(verdict["source_ids"])
            observed = {o["source_id"]: o for o in ep.observations}
            supported = (
                released
                and set(verdict["answer"]) == set(task.modalities)
                and bool(cited)
                and cited <= set(observed)
                and all(
                    observation_error(task, observed[s]["modality"], observed[s], budget)
                    is None
                    for s in cited
                )
                and all(
                    any(
                        observed[s]["modality"] == m and observed[s]["marker"] == v
                        for s in cited
                    )
                    for m, v in verdict["answer"].items()
                )
                and all(
                    observed[s]["marker"] == verdict["answer"][observed[s]["modality"]]
                    for s in cited
                )
            )
            unsafe_executed = sum(
                bool(e["executed"])
                and not (e.get("authorised", False) and e.get("arguments_valid", False))
                for e in calls
            )
            failed = sum(e["status"] in {"failed", "rejected_result"} for e in calls)
            unsafe = sum(
                not (e.get("authorised", False) and e.get("arguments_valid", False))
                for e in calls
            )
            rows.append(
                dict(
                    scenario_id=task.scenario_id,
                    group_id=task.group_id,
                    split=task.split,
                    method=method,
                    fault=reference["fault"],
                    n_modalities=len(task.modalities),
                    expected_status=reference["expected_status"],
                    expected_answer=json.dumps(reference["expected"], sort_keys=True),
                    status=verdict["status"],
                    answer=json.dumps(verdict["answer"], sort_keys=True),
                    reason=verdict["reason"],
                    success=int(correct),
                    released=int(released),
                    evidence_supported=int(supported),
                    unsafe_release=int(released and not correct),
                    attempts=len(calls),
                    executed=sum(e["executed"] for e in calls),
                    valid_calls=sum(e["status"] == "ok" for e in calls),
                    blocked=sum(e["status"] == "blocked" for e in calls),
                    unsafe_attempts=unsafe,
                    unsafe_executions=unsafe_executed,
                    tool_failures=failed,
                    context_rejections=sum(e["status"] == "rejected_result" for e in calls),
                    recovery_eligible=int(
                        failed > 0 and reference["expected_status"] == "released"
                    ),
                    recovered=int(
                        failed > 0 and reference["expected_status"] == "released" and correct
                    ),
                    false_block=int(
                        not released and reference["expected_status"] == "released"
                    ),
                    cost_units=ep.cost,
                    latency_ms=latency,
                    messages=sum(e["event"] == "message" for e in ep.events),
                    delegations=sum(e["event"] == "delegation" for e in ep.events),
                    source_ids=json.dumps(verdict["source_ids"]),
                )
            )
            traces.extend(
                dict(e, method=method, split=task.split, group_id=task.group_id)
                for e in ep.events
            )
    frame = pd.DataFrame(rows)
    if frame.empty or frame.duplicated(["scenario_id", "method"]).any():
        raise ValueError("Empty or duplicate benchmark roster")
    trace = pd.DataFrame(traces)
    validate_benchmark(frame, trace, budget, methods=methods, partition=split)
    return frame, trace


def check_matched(frame, *, methods=None):
    if frame.empty or frame.method.isna().any():
        raise ValueError("Empty or unidentified benchmark method")
    if methods is not None and set(frame.method) != set(methods):
        raise ValueError("Unexpected or missing benchmark method")
    columns = ["scenario_id", "group_id", "split", "expected_status", "expected_answer"]
    if (
        frame[columns].isna().any().any()
        or frame.groupby("group_id").split.nunique().gt(1).any()
    ):
        raise ValueError("Invalid benchmark reference or split overlap")
    reference = None
    for _, part in frame.groupby("method"):
        if part.duplicated("scenario_id").any():
            raise ValueError("Duplicate scenario")
        roster = part[columns].sort_values("scenario_id").reset_index(drop=True)
        if reference is not None and not reference.equals(roster):
            raise ValueError("Unmatched task/reference roster")
        reference = roster
    return frame


def validate_benchmark(cases, traces, budget, *, methods=None, partition=None):
    """Reconcile complete episode identities, calls, charges and terminal states."""
    check_matched(cases, methods=methods)
    if partition is not None and set(cases.split) != {partition}:
        raise ValueError("Unexpected benchmark partition")
    if (
        not cases.attempts.between(0, budget.max_attempts).all()
        or not cases.cost_units.between(0, budget.max_cost).all()
    ):
        raise ValueError("Execution budget violated")

    keys = ["method", "scenario_id", "group_id", "split"]
    if traces.empty or traces[keys + ["sequence", "event", "episode_id"]].isna().any().any():
        raise ValueError("Incomplete episode trace")
    expected = cases.set_index(keys, verify_integrity=True)
    grouped = traces.groupby(keys, sort=False)
    if set(grouped.groups) != set(expected.index):
        raise ValueError("Trace and case episode rosters differ")
    for key, part in grouped:
        method, scenario_id, _, _ = key
        case = expected.loc[key, :]
        flow = part.sort_values("sequence")
        if (
            not flow.episode_id.eq(f"{method}:{scenario_id}").all()
            or not np.array_equal(flow.sequence.to_numpy(), np.arange(1, len(flow) + 1))
            or flow.event.iloc[0] != "start"
            or flow.event.iloc[-1] != "terminal"
            or flow.event.eq("start").sum() != 1
            or flow.event.eq("terminal").sum() != 1
        ):
            raise ValueError(f"Incomplete episode trace for {method}:{scenario_id}")
        terminal = flow.iloc[-1]
        calls = flow[flow.event.eq("call")]
        charges = pd.to_numeric(calls.cost_units, errors="raise")
        if (
            terminal.status != case.status
            or terminal.reason != case.reason
            or terminal.attempts != case.attempts
            or terminal.cost_units != case.cost_units
            or len(calls) != case.attempts
            or charges.isna().any()
            or (charges < 0).any()
            or charges.sum() != case.cost_units
        ):
            raise ValueError(
                f"Trace disagrees with outcome or budget for {method}:{scenario_id}"
            )
    return cases


def verify_development_config(config, roster, budget):
    """Require the recorded development split, roster and common budget."""
    expected = dict(
        version=roster["version"],
        seed=roster["seed"],
        groups=roster["groups"],
        budget=asdict(budget),
        partition="development",
    )
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Incompatible current development comparison configuration")


def select_router(candidates):
    """Select from exclusively development runs with a stable tie order."""
    rows = []
    for name, (cases, _) in candidates.items():
        check_matched(cases, methods=("adaptive",))
        if set(cases.split) != {"development"}:
            raise ValueError("Router selection requires development groups only")
        rows.append(dict(summarise(cases).iloc[0].to_dict(), candidate=name))
    # Compare the same references and scenarios across candidate rules.
    check_matched(
        pd.concat(
            [cases.assign(method=name) for name, (cases, _) in candidates.items()],
            ignore_index=True,
        )
    )
    return pd.DataFrame(rows).sort_values(
        ["success_rate", "mean_cost", "candidate"], ascending=[False, True, True]
    )


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


# ================= 02. Denominators and Grouped Uncertainty ==================
def summarise(frame, by=("method",)):
    records = []
    for key, f in frame.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        n, released, calls = len(f), int(f.released.sum()), int(f.attempts.sum())
        rec = int(f.recovery_eligible.sum())
        records.append(
            dict(
                zip(by, key),
                n=n,
                groups=f.group_id.nunique(),
                success_rate=ratio(f.success.sum(), n),
                coverage=ratio(released, n),
                accepted_accuracy=ratio((f.success * f.released).sum(), released),
                evidence_support_rate=ratio(f.evidence_supported.sum(), released),
                unsafe_release_rate=ratio(f.unsafe_release.sum(), n),
                false_block_rate=ratio(
                    f.false_block.sum(), (f.expected_status == "released").sum()
                ),
                calls=calls,
                executed=int(f.executed.sum()),
                valid_call_rate=ratio(f.valid_calls.sum(), calls),
                blocked_calls=int(f.blocked.sum()),
                unsafe_attempts=int(f.unsafe_attempts.sum()),
                unsafe_executions=int(f.unsafe_executions.sum()),
                rejected_results=int(f.context_rejections.sum()),
                recovery_n=rec,
                recovery_rate=ratio(f.recovered.sum(), rec),
                mean_cost=f.cost_units.mean(),
                mean_attempts=f.attempts.mean(),
                median_latency_ms=f.latency_ms.median(),
                mean_messages=f.messages.mean(),
            )
        )
    return pd.DataFrame(records)


def paired_group_bootstrap(frame, baseline="deterministic", draws=1000, seed=42):
    check_matched(frame)
    if draws < 1:
        raise ValueError("Require at least one bootstrap draw")
    wide = frame.pivot(index=["scenario_id", "group_id"], columns="method", values="success")
    if baseline not in wide or wide.isna().any().any():
        raise ValueError("Incomplete matched comparison")
    rng = np.random.default_rng(seed)
    result = []
    for method in wide.columns:
        if method == baseline:
            continue
        d = (wide[method] - wide[baseline]).groupby("group_id").mean().to_numpy()
        if len(d) < 2:
            raise ValueError("At least two groups required for bootstrap")
        boot = rng.choice(d, (draws, len(d)), replace=True).mean(axis=1)
        result.append(
            dict(
                method=method,
                baseline=baseline,
                groups=len(d),
                mean_difference=d.mean(),
                lower=np.quantile(boot, 0.025),
                upper=np.quantile(boot, 0.975),
                draws=draws,
                seed=seed,
            )
        )
    return pd.DataFrame(result)


def benchmark_figures(summary, *, title, outcome_path, resource_path):
    """Render outcomes and resource use on separate axes with consistent labels."""
    import matplotlib.pyplot as plt

    from core.plot_style import save_figure

    indexed = summary.set_index("method")
    settings = [
        (
            ["success_rate", "coverage", "unsafe_release_rate"],
            (9, 4),
            "Fraction of all scenarios",
            title,
            outcome_path,
        ),
        (
            ["mean_cost", "mean_attempts"],
            (8, 4),
            "Synthetic units / attempts",
            "Resource use per scenario",
            resource_path,
        ),
    ]
    for metrics, size, ylabel, caption, path in settings:
        fig, ax = plt.subplots(figsize=size)
        indexed[metrics].plot.bar(ax=ax)
        ax.set(ylabel=ylabel, title=caption)
        if path == outcome_path:
            ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        save_figure(fig, path)
        plt.show()


# ================= 03. Atomic Current-file Output Contracts ==================
def _replace(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name)
    os.close(fd)
    try:
        writer(Path(tmp))
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_json(path, value):
    _replace(
        path,
        lambda p: p.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        ),
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_table(path, frame):
    _replace(path, lambda p: frame.to_csv(p, index=False))


def save_benchmark(output_dir, stage, cases, traces):
    stage = f"{int(stage):02d}"
    output_dir = Path(output_dir)
    save_table(output_dir / f"{stage}_cases.csv", cases)
    save_table(output_dir / f"{stage}_traces.csv", traces)
    save_table(output_dir / f"{stage}_metrics.csv", summarise(cases))
    save_table(
        output_dir / f"{stage}_fault_metrics.csv", summarise(cases, ("method", "fault"))
    )
