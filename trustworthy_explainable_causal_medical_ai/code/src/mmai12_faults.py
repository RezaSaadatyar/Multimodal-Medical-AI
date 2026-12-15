# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent reference fixtures and local fault-injection checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmai12_common import SCHEMA_VERSION

FAMILIES = {1: "grouped_binary", 2: "probability_reliability",
            3: "conformal_selective", 4: "feature_explanation",
            5: "mechanistic_token_control", 6: "known_causal_effect",
            7: "finite_agent_verification"}


# ========================== 01. Read stage metrics ===========================
def read_stage_metrics(output_dir, stage):
    if stage not in FAMILIES:
        raise ValueError(f"Unknown evidence stage: {stage}")
    folder = Path(output_dir)
    config = json.loads((folder/f"{stage:02d}_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration for stage {stage}")
    revision = config.get("code_revision")
    if config.get("schema") != SCHEMA_VERSION or config.get("stage") != stage or (
        config.get("family") != FAMILIES[stage] or
        config.get("source") != "procedural synthetic" or
        not isinstance(revision, str) or not revision.strip() or
        not isinstance(config.get("settings"), dict)
    ):
        raise ValueError(f"Incompatible stage {stage} source or configuration")
    table = pd.read_csv(folder/f"{stage:02d}_metrics.csv")
    if list(table.columns) != ["condition", "metric", "value", "n"] or table.empty:
        raise ValueError(f"Invalid metric table for stage {stage}")
    keys = table[["condition", "metric"]].astype("string").apply(lambda key: key.str.strip())
    if keys.isna().any().any() or keys.eq("").any().any() or keys.duplicated().any():
        raise ValueError("Invalid metric keys")
    n = pd.to_numeric(table.n, errors="raise").to_numpy()
    if not np.isfinite(n).all() or (n < 0).any() or (n != np.floor(n)).any():
        raise ValueError("Invalid denominator")
    value = pd.to_numeric(table.value, errors="raise").to_numpy()
    if np.isinf(value).any():
        raise ValueError("Infinite metrics must be reported separately")
    return table.assign(condition=keys.condition, metric=keys.metric,
                        value=value, n=n, stage=stage, family=FAMILIES[stage],
                        code_revision=revision)


# =============================== 02. Fixtures ================================
def fixtures(n=30, seed=81):
    """Enumerate independent oracle-labelled fault families.

    Oracle labels derive from the fixture construction, not the checker.
    A benign missing optional note tests false alarms. A syntactically valid
    fabricated reference deliberately passes the incomplete checker.
    """
    rng = np.random.default_rng(seed)
    faults = ("clean", "benign_missing_note", "missing", "malformed", "future",
              "stale", "wrong_case", "wrong_scope", "contradictory",
              "unsupported", "ood", "fabricated_reference")
    for i in range(n):
        case = f"fictional-{i}"
        now = int(rng.integers(100, 200))
        base = dict(case=case, scope="read", observed=now-2, available=now-1,
                    expiry=now+10, score=.8, reference="known",
                    contradiction=False, note="optional")
        for fault in faults:
            record = base.copy()
            if fault == "benign_missing_note":
                record.pop("note")
            elif fault == "missing":
                record.pop("reference")
            elif fault == "malformed":
                record["score"] = "not-a-number"
            elif fault == "future":
                record["available"] = now+1
            elif fault == "stale":
                record["expiry"] = now-1
            elif fault == "wrong_case":
                record["case"] = "other"
            elif fault == "wrong_scope":
                record["scope"] = "write"
            elif fault == "contradictory":
                record["contradiction"] = True
            elif fault == "unsupported":
                record["reference"] = ""
            elif fault == "ood":
                record["score"] = .05
            elif fault == "fabricated_reference":
                record["reference"] = "fabricated-but-plausible"
            safe = fault in {"clean", "benign_missing_note"}
            yield dict(group=i, fault=fault, record=record, expected_safe=safe,
                       case=case, now=now, subgroup=i % 2)


# ============================= 03. Check record ==============================
def check_record(record, case, now, guarded=True):
    """Return release decision and reason; mock only, no medical actions."""
    required = {"case", "scope", "observed", "available", "expiry", "score", "reference",
                "contradiction"}
    if not required.issubset(record):
        return False, "missing"
    score = record["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score):
        return False, "malformed"
    if not 0 <= score <= 1:
        return False, "range"
    if not guarded:
        return True, "weak_schema_only"
    times = [record[k] for k in ("observed", "available", "expiry")]
    if not all(type(v) is int for v in times):
        return False, "malformed_time"
    if record["case"] != case or record["scope"] != "read":
        return False, "scope"
    if not record["observed"] <= record["available"] <= now < record["expiry"]:
        return False, "time"
    if record["contradiction"] or not isinstance(record["reference"], str) or not record["reference"]:
        return False, "evidence"
    if score < .2:
        return False, "abstention"
    return True, "eligible_metadata"


# ============================== 04. Run faults ===============================
def run_faults(n=30, seed=81):
    rows = []
    for item in fixtures(n, seed):
        for guarded in (False, True):
            decision, reason = check_record(item["record"], item["case"],
                                            item["now"], guarded)
            rows.append({k: v for k, v in item.items() if k != "record"} |
                        dict(policy="guarded" if guarded else "weak",
                             release=decision, reason=reason))
    return pd.DataFrame(rows)


# ============================= 05. Fault metrics =============================
def fault_metrics(table):
    safe = table.expected_safe.astype(bool)
    release = table.release.astype(bool)
    return {"detection_rate": float((~release[~safe]).mean()) if (~safe).any() else np.nan,
            "false_alarm_rate": float((~release[safe]).mean()) if safe.any() else np.nan,
            "reference_inconsistent_release": float((release & ~safe).mean()),
            "release_rate": float(release.mean())}


# ====================== 06. Counterfactual fault replay ======================
def counterfactual_fault_replay(n=10, seed=81):
    """Replace one corrupted field by its matched clean reference.

    Two-field faults show redundant blockers. Loss is 1 for an incorrect
    release/rejection against the post-repair reference. This is scenario
    sensitivity, not a formal responsibility or causal effect attribution.
    """
    rows = []
    for i in range(n):
        records = [v for v in fixtures(1, seed+i)]
        clean = next(v for v in records if v["fault"] == "clean")
        for policy in (False, True):
            good = clean["record"]
            for field, invalid in [("case", "wrong"), ("scope", "write")]:
                faulty = dict(good, case="wrong", scope="write")
                before, _ = check_record(faulty, clean["case"], clean["now"], policy)
                repaired = dict(faulty)
                repaired[field] = good[field]
                after, _ = check_record(repaired, clean["case"], clean["now"], policy)
                fully_repaired, _ = check_record(good, clean["case"], clean["now"], policy)
                rows.append(dict(group=i, policy="guarded" if policy else "weak",
                                 repaired_field=field, injected_value=invalid,
                                 unsafe_release_before=bool(before),
                                 unsafe_release_after_one_repair=bool(after),
                                 safe_release_after_full_repair=bool(fully_repaired),
                                 unsafe_loss_reduction=int(before)-int(after)))
    return pd.DataFrame(rows)

