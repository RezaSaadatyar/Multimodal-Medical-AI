# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small deterministic tests of scientific and software contracts; no training."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"trustworthy_explainable_causal_medical_ai"/"code"/"src"))

from mmai12_common import (make_prediction_data, split_groups, binary_metrics,
                           bounded_group_mean_interval, group_bootstrap_difference,
                           save_config, save_metrics)
from mmai12_reliability import reliability, uncertainty
from mmai12_conformal import conformal_quantile, class_sets, interval_scores, set_metrics, risk_coverage
from mmai12_explanations import known_logit, integrated_gradients, exact_baseline_shap
from mmai12_mechanistic import TokenModel, token_fixture, patch_effects
from mmai12_causal import structural_cohort, effective_n, balance
from mmai12_verification import State, explore, termination_bound, replay, monitor_trace
from mmai12_faults import run_faults, read_stage_metrics


def test_independent_groups():
    x, y, g, s = make_prediction_data(n=40, repeats=2)
    masks = split_groups(g)
    sets = [set(g[m]) for m in masks.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i+1:])
    assert sum(m.sum() for m in masks.values()) == len(g)


def test_metrics_and_group_difference():
    y = np.array([0, 1, 1])
    p = np.array([.1, .8, .9])
    assert binary_metrics(y, p)["auroc"] == 1
    assert np.isnan(binary_metrics(np.zeros(3), p)["auroc"])
    d = group_bootstrap_difference(y, p, p, [0, 1, 1], draws=20)
    assert d["effect"] == d["low"] == d["high"] == 0
    with pytest.raises(ValueError):
        binary_metrics(y, [0., 2., 0.])
    with pytest.raises(ValueError):
        group_bootstrap_difference(y, p, p, [0, np.nan, 1], draws=20)


def test_subgroup_interval_counts_independent_groups():
    values = np.full(100, .5)
    groups = np.arange(100)
    estimate = bounded_group_mean_interval(values, groups)
    repeated = bounded_group_mean_interval(np.repeat(values, 2), np.repeat(groups, 2))
    assert estimate == repeated
    assert estimate["groups"] == 100
    assert estimate["low"] < .5 < estimate["high"]

    small = bounded_group_mean_interval([0., 1., 1.], [0, 1, 1])
    assert small == dict(estimate=.5, low=0., high=1., groups=2)


def test_subgroup_interval_without_positive_groups():
    estimate = bounded_group_mean_interval([], [])
    assert estimate["groups"] == 0
    assert all(np.isnan(estimate[key]) for key in ("estimate", "low", "high"))


def test_reliability_endpoints_and_disagreement():
    t, e = reliability([0, 1], [0., 1.], bins=5)
    assert e == 0 and t.n.sum() == 2 and t.n.iloc[-1] == 1
    _, _, _, disagreement = uncertainty([[.2, .8], [.2, .8]])
    assert np.allclose(disagreement, 0)
    with pytest.raises(ValueError):
        uncertainty(np.empty((0, 2)))


def test_conformal_rank_and_sets():
    assert conformal_quantile(np.arange(1, 10), .2) == 8
    assert np.isinf(conformal_quantile([1, 2], .1))
    p = np.array([[.9, .1], [.2, .8], [.7, .3], [.1, .9]])
    sets, q = class_sets(p, np.array([0, 1, 0, 1]), p, alpha=.4)
    assert sets.dtype == bool and sets.shape == p.shape
    with pytest.raises(ValueError):
        set_metrics([0, 1, 0, 0.5], sets)
    with pytest.raises(ValueError):
        risk_coverage([0], p, [.7])
    with pytest.raises(ValueError):
        class_sets(p, np.array([0, 1, 0, 1]), p, method="raps", lam=np.nan)
    assert np.allclose(interval_scores([1.], [0.], [2.]), [-1.])
    with pytest.raises(ValueError):
        interval_scores([1.], [2.], [0.])


def test_known_attributions():
    x = np.array([[1., 2., 2., 3., 1., 9.]], dtype=np.float32)
    b = np.zeros(6, dtype=np.float32)
    for a in [integrated_gradients(known_logit, x, b, steps=8),
              exact_baseline_shap(known_logit, x, b)]:
        assert abs(a[0, 5]) < 1e-6
        assert np.allclose(a.sum(axis=1), known_logit(x), atol=1e-5)


def test_identical_patch_has_zero_contrast():
    torch.manual_seed(1)
    m = TokenModel().eval()
    x, y = token_fixture(8, 2)
    records = patch_effects(m, x, x, y)
    clean = [r for r in records if r[3] == "clean"]
    assert all(abs(r[4]) < 1e-5 and np.isnan(r[6]) for r in clean)


def test_known_effect_and_balance():
    x, a, y, tau, p = structural_cohort(40)
    assert np.allclose(tau, 1+.5*x[:, 2])
    assert effective_n(np.ones(8)) == 8
    assert np.allclose(balance(x, a, np.ones(len(a))),
                       balance(x, a, np.full(len(a), 2.)))


def test_finite_model_witnesses():
    states, _, _, guarded = explore(True)
    assert not guarded and termination_bound(states)
    _, _, _, weak = explore(False)
    assert "eligible_release" in weak and "case_scope" in weak
    actions = ["retrieve_wrong_case", "release"]
    assert monitor_trace(replay(State(), actions, False), actions)
    assert not monitor_trace(replay(State(), actions, True), actions)
    assert (1, "abstention_transition") in monitor_trace(
        [State(), State(attempts=1)], ["abstain"]
    )


def test_fault_reference_and_missed_detection():
    t = run_faults(n=2)
    guarded = t[t.policy == "guarded"]
    assert guarded[guarded.fault == "clean"].release.all()
    assert not guarded[guarded.fault == "wrong_case"].release.any()
    assert guarded[guarded.fault == "fabricated_reference"].release.all()
    assert not guarded[guarded.fault == "fabricated_reference"].expected_safe.any()


def test_current_metric_contract(tmp_path):
    save_config(tmp_path, 1, "grouped_binary", "fixture-revision", {"unit": "group"})
    save_metrics([("a", "brier", .2, 4)], tmp_path, 1)
    save_metrics([("a", "brier", .1, 4)], tmp_path, 1)
    t = read_stage_metrics(tmp_path, 1)
    assert len(t) == 1 and t.value.iloc[0] == .1
    save_metrics([(" ", "brier", .1, 4)], tmp_path, 1)
    with pytest.raises(ValueError):
        read_stage_metrics(tmp_path, 1)
    save_config(tmp_path, 1, "wrong_family", "fixture-revision", {})
    with pytest.raises(ValueError):
        read_stage_metrics(tmp_path, 1)
