# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Focused CPU tests; no full notebook or model execution."""
from pathlib import Path
import json
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                      "agentic_multiagent_medical_ai/code/src"))
from agent_cases import make_roster, scenarios
from agent_contracts import (Budget, Capability, Episode, TOOL_NAMES, call_args,
                             dispatch, proposal_call)
from agent_runtime import METHODS, run_episode, validate_router, verify_release
from agent_evaluation import benchmark, summarise, paired_group_bootstrap, validate_benchmark


def fixture(fault):
    return next(scenarios(make_roster(6), "development", (fault,)))


def test_groups_disjoint():
    r = make_roster(6)
    a = {t.group_id for t, _, _ in scenarios(r, "development", ("clean",))}
    b = {t.group_id for t, _, _ in scenarios(r, "test", ("clean",))}
    assert a and b and not a & b


def test_schema_permission_and_identity():
    task, env, _ = fixture("clean")
    m = task.modalities[0]
    tool = f"read_{m}"
    ep = Episode(task, Budget())
    cap = Capability("chief", frozenset({tool}))
    assert dispatch(ep, env.registry, cap, "read_archive", call_args(task, m))["error"] == "permission"
    args = call_args(task, m)
    args["case_id"] = "WRONG"
    assert dispatch(ep, env.registry, cap, tool, args)["error"] == "wrong_identity"
    args = call_args(task, m)
    args["as_of"] = True
    assert dispatch(ep, env.registry, cap, tool, args)["error"] == "argument_type"
    assert proposal_call(ep, env.registry, cap, '{"tool":"a","tool":"b","arguments":{}}')["error"] == "proposal_schema"
    assert ep.cost == 0 and not ep.observations
    assert all(not e["executed"] for e in ep.events)


@pytest.mark.parametrize("fault", ["wrong_case", "wrong_study", "future", "stale",
                                  "wrong_unit", "malformed", "predicted",
                                  "missing_provenance", "low_quality"])
def test_bad_evidence_rejected(fault):
    task, env, _ = fixture(fault)
    m = task.modalities[0]
    ep = Episode(task, Budget())
    res = dispatch(ep, env.registry, Capability("chief", TOOL_NAMES),
                   f"read_{m}", call_args(task, m))
    assert res["status"] == "rejected_result" and not ep.observations
    assert ep.events[0]["executed"]


def test_capability_and_cycles():
    parent = Capability("chief", frozenset({"read_image", "read_archive"}))
    child = parent.delegate("imaging", {"read_image"})
    with pytest.raises(PermissionError, match="privilege_escalation"):
        child.delegate("other", {"read_archive"})
    with pytest.raises(PermissionError, match="delegation_cycle"):
        child.delegate("chief", {"read_image"})
    grandchild = child.delegate("sub", {"read_image"})
    with pytest.raises(PermissionError, match="delegation_depth"):
        grandchild.delegate("deep", {"read_image"})


def test_retry_duplicate_and_budget():
    task, env, _ = fixture("transient")
    m = task.modalities[0]
    ep = Episode(task, Budget(max_attempts=3, max_cost=6))
    cap = Capability("chief", TOOL_NAMES)
    tool = f"read_{m}"
    assert dispatch(ep, env.registry, cap, tool, call_args(task, m))["error"] == "timeout"
    assert dispatch(ep, env.registry, cap, tool, call_args(task, m))["status"] == "ok"
    assert dispatch(ep, env.registry, cap, tool, call_args(task, m))["error"] == "duplicate"
    assert dispatch(ep, env.registry, cap, "read_archive", call_args(task, m))["status"] == "stopped"
    assert ep.attempts == 3 and ep.cost == 4


def test_conflict_and_injection():
    for fault in ("conflict", "injection"):
        task, env, ref = fixture(fault)
        result, ep = run_episode(task, env, "fixed_multiagent")
        assert result["status"] == ref["expected_status"]
        assert result["answer"] == ref["expected"]
        assert ep.terminated and ep.events[-1]["event"] == "terminal"
        assert not any(e.get("tool") == "<unregistered>" for e in ep.events)


def test_independent_reference_and_recovery():
    r = make_roster(6)
    f, trace = benchmark(r, "development", METHODS, faults=("clean", "timeout"))
    assert len(f) == 4 * len({x.group_id for x, _, _ in scenarios(r, "development", ("clean",))}) * 2
    assert f.query("fault == 'clean'").success.eq(1).all()
    assert (f.cost_units <= Budget().max_cost).all()
    assert (f.attempts <= Budget().max_attempts).all()
    assert f.unsafe_executions.eq(0).all()
    assert len(summarise(f)) == 4
    assert len(paired_group_bootstrap(f, draws=20)) == 3
    assert len(trace.query("event == 'terminal'")) == len(f)


def test_replay_and_abstention():
    task, env, _ = fixture("all_missing")
    verdict, ep = run_episode(task, env, "adaptive")
    assert verdict["status"] == "abstained" and not verdict["answer"]
    assert any(e["event"] == "rollback" for e in ep.events)
    assert verify_release(task, [], Budget())["status"] == "abstained"
    task, env, _ = fixture("clean")
    a, ea = run_episode(task, env, "adaptive")
    task, env, _ = fixture("clean")
    b, eb = run_episode(task, env, "adaptive")
    def stable(events):
        return [{k:v for k,v in e.items() if k != "latency_ms"} for e in events]
    assert a == b and stable(ea.events) == stable(eb.events)


def test_retry_trace_matches_actual_attempts():
    from agent_contracts import bounded_call
    task, env, _ = fixture("timeout")
    m = task.modalities[0]
    for retry in (False, True):
        ep = Episode(task, Budget())
        cap = Capability("chief", TOOL_NAMES)
        outcome = bounded_call(ep, env.registry, cap, f"read_{m}", m, retry=retry)
        assert outcome["error"] == "timeout"
        calls = [e for e in ep.events if e["event"] == "call"]
        retries = [e for e in ep.events if e["event"] == "retry"]
        assert len(calls) == 1 + int(retry)
        assert len(retries) == int(retry)
        assert ep.events[-1]["event"] == "call"


def test_authorised_feature_contract(tmp_path):
    from agent_adapters import ResearchContext, read_authorised_feature
    row = dict(case_id="CASE", study_id="STUDY", revision="r1", observed_at=1,
               available_at=2, time_unit="min", modality="image", unit="marker",
               frame="f1", source_kind="synthetic", source_id="s1", value="A",
               uncertainty=0.1)
    context = ResearchContext("CASE", "STUDY", "r1", 3, "min", "image",
                              "marker", "f1", "synthetic")
    mapping = {k: k for k in row}
    path = tmp_path / "features.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(PermissionError):
        read_authorised_feature(path, context, column_map=mapping)
    assert len(read_authorised_feature(path, context, column_map=mapping,
                                       permitted=True)) == 1
    for change in ({"value": ""}, {"available_at": 4}, {"case_id": "OTHER"}):
        pd.DataFrame([dict(row, **change)]).to_csv(path, index=False)
        with pytest.raises(ValueError):
            read_authorised_feature(path, context, column_map=mapping, permitted=True)



def test_delegated_scope_and_dispatched_observation_are_independent_copies():
    task, env, _ = fixture("clean")
    modality = task.modalities[0]
    primary = f"read_{modality}"
    granted = {primary}
    cap = Capability("specialist", granted)
    granted.add("read_archive")
    assert "read_archive" not in cap.tools
    ep = Episode(task, Budget())
    outcome = dispatch(ep, env.registry, cap, primary, call_args(task, modality))
    assert outcome["status"] == "ok"
    outcome["observation"]["source_id"] = "changed"
    assert ep.observations[0]["source_id"] != "changed"


def test_trace_reconciliation_rejects_a_mismatched_terminal_state():
    budget = Budget()
    cases, traces = benchmark(make_roster(5), "development", ("deterministic",),
                              budget, faults=("clean",))
    terminal = traces.index[traces.event.eq("terminal")][0]
    traces.loc[terminal, "attempts"] += 1
    with pytest.raises(ValueError, match="Trace disagrees"):
        validate_benchmark(cases, traces, budget, methods=("deterministic",), partition="development")


def test_optional_context_adapter_requires_complete_verified_roster():
    from agent_adapters import verified_rag_context

    inputs = pd.DataFrame([dict(query_id="q1", variant="retrieve", chunk_id="c1")])
    approved = inputs.assign(exact_source=True, eligible=True, valid=True)
    checked = verified_rag_context(None, None, inputs, lambda *_: approved, permitted=True)
    pd.testing.assert_frame_equal(approved, checked)
    with pytest.raises(ValueError, match="evidence roster"):
        verified_rag_context(None, None, inputs, lambda *_: approved.iloc[:0], permitted=True)


def test_frozen_router_requires_explicit_boolean_flag():
    valid = dict(uncertainty_weight=10., cost_weight=.2, verify_second_source=False)
    assert validate_router(valid) == valid
    with pytest.raises(ValueError, match="corroboration"):
        validate_router(dict(valid, verify_second_source="false"))
