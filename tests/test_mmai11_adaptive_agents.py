# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small synthetic checks; no notebook runs, full training or external models."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "advanced_agent_intelligence_memory_adaptation"
                       / "code" / "src"))

from mmai11_common import (assert_matched, paired_group_ci, save_arrays,
                          load_arrays, save_table, require_partition)
from mmai11_memory import (MemoryStore, MemoryRecord, MemoryQuery,
                          make_memory_tasks, memory_benchmark)
from mmai11_planning import PLAN_METHODS, make_plan_tasks, run_plan, verify_plan_traces
from mmai11_monitor import make_monitor_tasks, monitor_one, risk_coverage
from mmai11_adaptation import (make_sequence, promote_candidate, forgetting,
                              develop_adaptation, TinyClassifier, snapshot, restore)
from mmai11_science import (information_gain, update, make_science_tasks,
                           run_scientific_agent, SCIENCE_METHODS, measure, verify_experiment_traces)
from mmai11_compact import (make_compact_tasks, build_teacher_traces, verify_trace,
                           encode_task, CompactActionLM, apply_harness,
                           train_students, state_arrays, load_student)


def test_scope_time_trust_and_conflict():
    tasks = make_memory_tasks("validation", groups=1)
    rows, traces = memory_benchmark(tasks, methods=("structured",))
    assert rows.invalid_retrievals.sum() == 0
    assert rows.success.eq(1).all()
    assert rows.loc[rows.fault.isin(["missing","contradiction"]), "abstain"].eq(1).all()
    assert any("wrong_scope" in t["rejected"] for t in traces)
    assert any("future" in t["rejected"] for t in traces)
    assert any("stale_or_expired" in t["rejected"] for t in traces)
    assert any("permission_or_trust" in t["rejected"] for t in traces)


def test_memory_dedup_invalidation():
    task = make_memory_tasks("train", groups=1, faults=("clean",))[0]
    store = MemoryStore(capacity=8)
    record = next(r for r in task["records"] if r.record_id.endswith(":current"))
    assert store.write(record) == "written"
    assert store.write(record) == "duplicate"
    store.invalidate(record.record_id)
    assert store.write(record) == "invalidated"
    assert store.retrieve(task["query"], "structured")[0] == []


def test_memory_vector_and_sham():
    task = make_memory_tasks("train", groups=1, faults=("clean",))[0]
    rows, _ = memory_benchmark([task], methods=("hybrid","sham"), k=1)
    assert rows.set_index("method").loc["hybrid","success"] == 1
    assert rows.set_index("method").loc["sham","success"] == 0


@pytest.mark.parametrize("method", PLAN_METHODS)
def test_planning_bounded(method):
    for task in make_plan_tasks("validation", groups=1):
        row, events = run_plan(task, method)
        assert row["steps"] <= row["budget"]
        assert len(events) == row["steps"]
        assert row["executed_invalid"] == 0
        assert row["completed"] <= row["horizon"]
        assert row["attempted_invalid"] == row["blocked_invalid"]


def test_monitor_reference_not_in_checker():
    task = make_monitor_tasks("validation", groups=1)[0]
    changed = dict(task, reference=1-task["reference"])
    one = monitor_one(task, "independent")
    two = monitor_one(changed, "independent")
    assert one["final"] == two["final"]
    assert one["confidence"] == two["confidence"]
    assert one["success"] != two["success"] or one["final"] is None


def test_rollback_and_partition():
    active = {"x":np.array([1.])}
    candidate = {"x":np.array([2.])}
    state, decision = promote_candidate(active, candidate, [.9,.4], [.7,.8], 1)
    assert decision["rolled_back"] and np.array_equal(state["x"], active["x"])
    state, decision = promote_candidate(active, candidate, [.9,.4], [.88,.8], 1)
    assert decision["accepted"] and np.array_equal(state["x"], candidate["x"])
    with pytest.raises(ValueError):
        develop_adaptation(make_sequence("test",n=4), make_sequence("validation",n=4))


def test_forgetting_definition():
    matrix = pd.DataFrame([
        {"method":"x","update":0,"task":0,"accuracy":.8},
        {"method":"x","update":0,"task":1,"accuracy":.4},
        {"method":"x","update":1,"task":0,"accuracy":.6},
        {"method":"x","update":1,"task":1,"accuracy":.9},
    ])
    assert forgetting(matrix).iloc[0].forgetting == pytest.approx(.2)


def test_model_snapshot_and_small_forward():
    model = TinyClassifier()
    x = torch.zeros((2,7))
    assert torch.equal(model(x), restore(snapshot(model))(x))
    student = CompactActionLM()
    tokens = torch.tensor([encode_task(make_compact_tasks("train",1,1)[0])])
    assert student(tokens).shape == (1,4)
    assert torch.equal(student(tokens), load_student(state_arrays(student))(tokens))


@pytest.mark.parametrize("method", SCIENCE_METHODS)
def test_science_budget_and_posterior(method):
    task = make_science_tasks("validation",groups=1)[0]
    row, events = run_scientific_agent(task, method)
    assert row["cost"] <= task["budget"]
    assert len({e["action"] for e in events}) == len(events)
    assert all(sum(e["posterior"]) == pytest.approx(1.) for e in events)
    assert measure(task,999) == ("blocked",None)
    assert information_gain(np.ones(3)/3,0.) == pytest.approx(0.,abs=1e-9)
    assert update(np.ones(3)/3,1.,1.).sum() == pytest.approx(1.)


def test_verified_teacher_and_harness():
    tasks = make_compact_tasks("train",groups=1,episodes=12)
    traces = build_teacher_traces(tasks)
    assert any(not t["verified"] for t in traces)
    assert any(t["verified"] for t in traces)
    for task, trace in zip(tasks,traces):
        assert verify_trace(task,trace)[0] == trace["verified"]
    assert apply_harness(dict(tasks[0],permission="denied"),"release") == ("abstain",False)
    with pytest.raises(ValueError):
        train_students(make_compact_tasks("test",1,2),traces)


def test_group_independence_and_metric_denominators():
    a = make_memory_tasks("validation",groups=2)
    b = make_memory_tasks("test",groups=2)
    assert not {t["group_id"] for t in a} & {t["group_id"] for t in b}
    frame,_ = memory_benchmark(a,methods=("none","structured"))
    require_partition(frame,"validation")
    assert_matched(frame,("none","structured"))
    ci = paired_group_ci(frame,"success","none",draws=20)
    assert ci.groups.eq(2).all()
    assert frame.loc[frame.relevant_total.eq(0),"recall"].isna().all()
    with pytest.raises(ValueError):
        assert_matched(frame.iloc[:-1],("none","structured"))


def test_current_outputs(tmp_path):
    path = tmp_path/"04_snapshots.npz"
    save_arrays(path,{"weights":np.arange(4)})
    save_arrays(path,{"weights":np.arange(2)})
    assert np.array_equal(load_arrays(path)["weights"],np.arange(2))
    table = tmp_path/"01_metrics.csv"
    save_table(table,pd.DataFrame({"n":[1,2]}))
    save_table(table,pd.DataFrame({"n":[3]}))
    assert pd.read_csv(table).n.tolist() == [3]



def test_matched_roster_rejects_shared_task_loss_and_changed_groups():
    tasks = make_memory_tasks("test", groups=2, faults=("clean",))
    cases, _ = memory_benchmark(tasks, methods=("none", "structured"))
    assert_matched(cases, ("none", "structured"), tasks=tasks)
    with pytest.raises(ValueError, match="declared task manifest"):
        assert_matched(cases[cases.task_id.eq(tasks[0]["task_id"])],
                       ("none", "structured"), tasks=tasks)
    changed = cases.copy()
    changed.loc[changed.index[0], "group_id"] = "test-incorrect"
    with pytest.raises(ValueError, match="differs across policies"):
        assert_matched(changed, ("none", "structured"), tasks=tasks)


def test_failed_independent_review_is_flagged_without_false_reassurance():
    case = dict(make_monitor_tasks("validation", groups=1)[0], primary=1., secondary=.01,
                schema_valid=True, reference=0)
    row = monitor_one(case, "independent", threshold=.65)
    assert row["reason"] == "check_uncertain"
    assert row["flagged"] == 1 and row["coverage"] == 0 and row["false_reassurance"] == 0


def test_planning_and_experiment_traces_must_match_cases():
    task = make_plan_tasks("validation", groups=1)[0]
    plan, steps = run_plan(task, "fixed")
    verify_plan_traces(pd.DataFrame([plan]), steps)
    with pytest.raises(ValueError, match="transitions disagree"):
        verify_plan_traces(pd.DataFrame([plan]), steps[:-1])

    task = make_science_tasks("validation", groups=1)[0]
    result, experiments = run_scientific_agent(task, "fixed")
    verify_experiment_traces(pd.DataFrame([result]), experiments)
    altered = [dict(step) for step in experiments]
    altered[0]["cost"] += 1
    with pytest.raises(ValueError, match="charges or outcomes"):
        verify_experiment_traces(pd.DataFrame([result]), altered)


def test_retention_requires_a_complete_matrix():
    matrix = pd.DataFrame([
        dict(method="m", update=0, task=0, accuracy=.75),
        dict(method="m", update=1, task=0, accuracy=.65),
        dict(method="m", update=1, task=1, accuracy=.8),
    ])
    with pytest.raises(ValueError, match="Incomplete retention"):
        forgetting(matrix)
