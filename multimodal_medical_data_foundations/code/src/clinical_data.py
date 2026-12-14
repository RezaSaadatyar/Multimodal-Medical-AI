# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Fictional relational clinical records and auditable SQL transformations."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

NAMESPACE = "mma01_fictional_v1"
RELEASE = "1.0"
OUTCOME_HORIZON_H = 24.0
KEY = ["namespace", "patient_id", "encounter_id"]
EVENT_KEY = ["namespace", "event_id"]
MODALITIES = ("ehr", "text", "image", "ecg")


# ========================== 01. Generate Relational ==========================
def generate_relational(seed=42, n_patients=48):
    """Generate repeated encounters and candidate events on a common hour axis.

    All identities, times, measurements and outcomes are simulated. Outcomes
    are deliberately not a disease model. Candidate defects are intentional.
    """
    if n_patients < 6:
        raise ValueError("Use at least six simulated patients.")
    rng = np.random.default_rng(seed)
    patients, encounters, events = [], [], []
    diagnoses, notes, labs = [], [], []
    for i in range(n_patients):
        patient = f"P{i:04d}"
        patients.append((NAMESPACE, patient, f"S{i % 3}"))
        for j in range(2):
            eid = f"E{i:04d}_{j}"
            encounter_key = (NAMESPACE, patient, eid)
            index = float(i * 100 + j * 30 + 10)
            outcome = np.nan if (i + j) % 13 == 0 else int(rng.random() < 0.3)
            encounters.append(
                (
                    *encounter_key,
                    index,
                    index + OUTCOME_HORIZON_H,
                    outcome,
                    "censored" if np.isnan(outcome) else "observed",
                )
            )
            diagnoses.append(
                (
                    *encounter_key,
                    f"D_{eid}",
                    "SIM_DX",
                    "SIM_CODE",
                    RELEASE,
                    index + 2,
                    index + 3,
                )
            )
            labs.append(
                (
                    *encounter_key,
                    f"LAB_{eid}",
                    "SIM_LAB",
                    "SIM_CODE",
                    RELEASE,
                    index - 3,
                    index + 2,
                    float(rng.normal(5, 0.5)),
                    "mmol/L",
                )
            )
            for m, modality in enumerate(MODALITIES):
                if (i + j + m) % 7 == 0:
                    continue
                value = (
                    float(rng.normal(80, 10)) if modality == "ehr" else np.nan
                )
                unit = "beats/min" if modality == "ehr" else "not_applicable"
                available = index - 1 if (i + j + m) % 5 else index + 1
                event = f"A_{eid}_{modality}"
                events.append(
                    (
                        *encounter_key,
                        event,
                        modality,
                        index - 2,
                        available,
                        value,
                        unit,
                    )
                )
                if modality == "text":
                    notes.append(
                        (
                            *encounter_key,
                            event,
                            index - 2,
                            available,
                            "SIMULATED: no chest pain.",
                        )
                    )
    # Independent reference cases for Notebook 05, on the first encounter.
    ns, patient, eid, t = encounters[0][:4]
    encounter_key = (ns, patient, eid)
    reference_events = [
        (encounter_key, "EDGE_A", "image", t - 1, t),
        (encounter_key, "EDGE_B", "image", t - 1, t),
        (encounter_key, "EDGE_FUTURE", "ecg", t - 1, t + 1),
        (encounter_key, "EDGE_UNKNOWN", "text", t - 1, np.nan),
        ((ns, "WRONG", eid), "EDGE_WRONG", "image", t - 1, t),
        (("other_source", patient, eid), "EDGE_SOURCE", "image", t - 1, t),
        ((ns, patient, "ORPHAN"), "EDGE_ORPHAN", "image", t - 1, t),
        (encounter_key, "EDGE_LOOKBACK", "ecg", t - 6, t - 6),
        (encounter_key, "EDGE_OUTSIDE", "ecg", t - 7, t - 6),
        (encounter_key, "EDGE_REVERSED", "ecg", t - 1, t - 2),
        (encounter_key, "EDGE_EVENT_FUTURE", "ecg", t + 1, t + 2),
        (encounter_key, "EDGE_NULL_EVENT", "ecg", np.nan, t),
    ]
    events.extend(
        (
            *identity,
            event,
            modality,
            acquisition,
            available,
            np.nan,
            "not_applicable",
        )
        for identity, event, modality, acquisition, available in reference_events
    )

    tables = {
        "patients": pd.DataFrame(
            patients, columns=["namespace", "patient_id", "site_id"]
        ),
        "encounters": pd.DataFrame(
            encounters,
            columns=KEY
            + ["index_h", "horizon_h", "outcome", "outcome_status"],
        ),
        "events": pd.DataFrame(
            events,
            columns=KEY
            + [
                "event_id",
                "modality",
                "event_h",
                "available_h",
                "value",
                "unit",
            ],
        ),
        "diagnoses": pd.DataFrame(
            diagnoses,
            columns=KEY
            + [
                "diagnosis_id",
                "code",
                "code_system",
                "code_version",
                "event_h",
                "available_h",
            ],
        ),
        "notes": pd.DataFrame(
            notes, columns=KEY + ["event_id", "event_h", "available_h", "text"]
        ),
        "labs": pd.DataFrame(
            labs,
            columns=KEY
            + [
                "lab_id",
                "code",
                "code_system",
                "code_version",
                "event_h",
                "available_h",
                "value",
                "unit",
            ],
        ),
    }
    for table in tables.values():
        table["release"] = RELEASE
        table["data_status"] = "synthetic"
    return tables


# =========================== 02. Relational Audit ============================
def relational_audit(tables):
    """Report source-key uniqueness, orphan candidates and join fan-out."""
    p, e, a = (tables[k] for k in ("patients", "encounters", "events"))
    for frame in (e, a):
        if frame[KEY].isna().any().any():
            raise ValueError("Missing source key.")
    if p[["namespace", "patient_id"]].isna().any().any():
        raise ValueError("Missing patient key.")
    if (
        p.duplicated(["namespace", "patient_id"]).any()
        or e.duplicated(KEY).any()
    ):
        raise ValueError("Ambiguous patient or encounter identity.")
    if a.duplicated(EVENT_KEY).any() or a[EVENT_KEY].isna().any().any():
        raise ValueError("Missing or duplicate event identity.")
    if (
        e.merge(
            p,
            on=["namespace", "patient_id"],
            how="left",
            indicator=True,
            validate="many_to_one",
        )["_merge"]
        != "both"
    ).any():
        raise ValueError("Encounter without a registered patient.")
    for name, identity in (
        ("diagnoses", "diagnosis_id"),
        ("labs", "lab_id"),
        ("notes", "event_id"),
    ):
        child = tables[name]
        if child.duplicated(["namespace", identity]).any():
            raise ValueError(f"Duplicate {name} identifier.")
        if child[KEY + [identity]].isna().any().any():
            raise ValueError(f"Missing {name} identity.")
        parent = child.merge(
            e[KEY], on=KEY, how="left", indicator=True, validate="many_to_one"
        )
        if not parent._merge.eq("both").all():
            raise ValueError(f"Orphan {name} record.")
    text_events = a.loc[a.modality.eq("text"), KEY + ["event_id"]]
    note_match = tables["notes"].merge(
        text_events,
        on=KEY + ["event_id"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    if not note_match._merge.eq("both").all():
        raise ValueError("Note/event identity mismatch.")
    matched = a.merge(
        e[KEY], on=KEY, how="left", indicator=True, validate="many_to_one"
    )
    return pd.DataFrame(
        {
            "measure": [
                "patients",
                "encounters",
                "candidate_events",
                "orphan_or_wrong_identity",
                "missing_availability",
                "missing_outcome",
            ],
            "value": [
                len(p),
                len(e),
                len(a),
                int((matched._merge != "both").sum()),
                int(a.available_h.isna().sum()),
                int(e.outcome.isna().sum()),
            ],
        }
    )


# ============================== 03. SQL Cohort ===============================
def sql_cohort(tables):
    """SQL left join and independent pandas agreement; preserve candidate defects."""
    relational_audit(tables)
    with closing(sqlite3.connect(":memory:")) as db:
        for name in (
            "patients",
            "encounters",
            "events",
            "diagnoses",
            "notes",
            "labs",
        ):
            tables[name].to_sql(name, db, index=False)
        db.execute(
            "CREATE UNIQUE INDEX patient_pk ON patients(namespace,patient_id)"
        )
        db.execute(
            "CREATE UNIQUE INDEX encounter_pk ON encounters(namespace,patient_id,encounter_id)"
        )
        db.execute(
            "CREATE UNIQUE INDEX event_pk ON events(namespace,event_id)"
        )
        query = """
        WITH counts AS (
          SELECT namespace, patient_id, encounter_id, COUNT(*) AS candidate_count
          FROM events GROUP BY namespace, patient_id, encounter_id
        )
        SELECT e.*, p.site_id, COALESCE(c.candidate_count,0) AS candidate_count
        FROM encounters e JOIN patients p USING(namespace,patient_id)
        LEFT JOIN counts c USING(namespace,patient_id,encounter_id)
        WHERE e.horizon_h > e.index_h AND e.data_status = ?
        ORDER BY e.namespace,e.patient_id,e.encounter_id
        """
        result = pd.read_sql_query(query, db, params=("synthetic",))
        fanout = pd.read_sql_query(
            """
          SELECT e.namespace,e.patient_id,e.encounter_id,COUNT(a.event_id) AS n
          FROM encounters e LEFT JOIN events a USING(namespace,patient_id,encounter_id)
          GROUP BY e.namespace,e.patient_id,e.encounter_id HAVING COUNT(a.event_id)>1
          ORDER BY n DESC
        """,
            db,
        )
        ranked = pd.read_sql_query(
            """
          SELECT namespace,event_id,modality,
          ROW_NUMBER() OVER(PARTITION BY namespace,patient_id,encounter_id,modality
                            ORDER BY event_h DESC,event_id) AS acquisition_rank
          FROM events
        """,
            db,
        )
    counts = (
        tables["events"]
        .groupby(KEY)
        .size()
        .rename("candidate_count")
        .reset_index()
    )
    encounters = tables["encounters"]
    in_scope = encounters.horizon_h.gt(
        encounters.index_h
    ) & encounters.data_status.eq("synthetic")
    independent = (
        encounters.loc[in_scope]
        .merge(
            tables["patients"][["namespace", "patient_id", "site_id"]],
            on=["namespace", "patient_id"],
            validate="many_to_one",
        )
        .merge(counts, on=KEY, how="left", validate="one_to_one")
    )
    independent["candidate_count"] = independent.candidate_count.fillna(
        0
    ).astype(int)
    independent = independent.sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        result[KEY + ["candidate_count"]],
        independent[KEY + ["candidate_count"]],
    )
    return result, fanout, ranked
