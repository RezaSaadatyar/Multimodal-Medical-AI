# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent numerical and synthetic data-contract tests; no full notebook run."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import signal

SOURCE = (Path(__file__).resolve().parents[1]
          / "multimodal_medical_data_foundations" / "code" / "src")
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from foundations import bayes_probability, central_gradient, mean_inference
from modality_schema import synthetic_metadata, validate_modality
from clinical_data import KEY, generate_relational, relational_audit, sql_cohort
from preparation import (filter_signal, downsample_integer, prepare_channels,
                         physical_resample, normalise_counts, validate_mip_features)
from linkage import link_candidates, availability_table, simulated_dropout
from cohort import (grouped_split, validate_split, fit_training_transform,
                    reconcile_stage_inputs,
                    save_manifest, load_manifest)


def test_numerical_reference_and_autograd():
    a = np.array([3., -1.])
    ref = np.array([4., -6.])
    np.testing.assert_allclose(central_gradient(lambda w: ((w-[1,2])**2).sum(), a), ref)
    x = torch.tensor(a, requires_grad=True)
    ((x-torch.tensor([1.,2.]))**2).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), ref)
    assert bayes_probability(.1,.9,.2) == pytest.approx(1/3)
    with pytest.raises(ValueError):
        bayes_probability(.5,0,0)
    result = mean_inference([1,2,3,4], seed=1)
    assert result["mean"] == 2.5
    assert result["sd"]**2 == pytest.approx(5/3)
    assert result["t_low"] < result["mean"] < result["t_high"]


def test_modality_schema_and_missing_channel():
    a = np.array([[1.,0.],[np.nan,np.nan]])
    padded, mask = prepare_channels(a,["L1","L2"],np.array([True,False]))
    meta = synthetic_metadata("ecg",padded,["channel","time"],"mV","sim",
                              sampling_hz=100,time_unit="s",channels=["L1","L2"])
    assert validate_modality(meta,padded,mask)["valid_elements"] == 2
    assert mask[0,1] and padded[0,1] == 0
    assert not mask[1].any()
    for bad in [dict(meta,units="kg"),dict(meta,sampling_hz=0),
                dict(meta,channels=["L1","L1"]),dict(meta,value_status="observed"),
                dict(meta,shape=[1,2])]:
        with pytest.raises(ValueError):
            validate_modality(bad,padded,mask)
    with pytest.raises(ValueError):
        validate_modality(meta,padded,np.ones((2,2),dtype=int))


def test_filter_reference_causality_and_resampling():
    fs = 250
    t = np.arange(1000)/fs
    x = np.sin(2*np.pi*10*t) + np.sin(2*np.pi*60*t)
    causal, sos = filter_signal(x,fs,(1,35),causal=True)
    altered = x.copy()
    altered[500:] += 10
    second,_ = filter_signal(altered,fs,(1,35),causal=True)
    np.testing.assert_allclose(causal[:500],second[:500])
    _, response = signal.sosfreqz(sos,worN=[10,60],fs=fs)
    assert abs(response[0]) > .9 and abs(response[1]) < .2
    assert downsample_integer(x,2).shape == (500,)
    with pytest.raises(ValueError):
        filter_signal(x,fs,(1,130))
    a = np.arange(12).reshape(3,4)
    b, spacing = physical_resample(a,[2,1],[1,.5])
    assert b.shape == (6,8)
    np.testing.assert_allclose(np.array(b.shape)*spacing,[6,4])


def test_expression_scale_and_zero_library():
    a = [[0,2,3],[0,0,0],[1,1,2]]
    result, valid, total = normalise_counts(a)
    np.testing.assert_array_equal(total,[5,0,4])
    np.testing.assert_array_equal(valid,[True,False,True])
    np.testing.assert_allclose(np.expm1(result.toarray())[valid].sum(axis=1),10000)
    with pytest.raises(ValueError):
        normalise_counts([[-1,2]])
    with pytest.raises(ValueError):
        normalise_counts([[1.5,2]])


def test_mip_interface_rejects_incompatible_geometry_and_time():
    metadata = dict(interface_version="1.0",source="synthetic",release="1.0",
        namespace="sim",patient_id="P",study_id="S",acquisition_h=1.,available_h=2.,
        modality="image",frame="mm",affine=np.eye(4).tolist(),units="arbitrary",
        feature_names=["mean","sd"],model_version="none",processing_version="v1",
        quality_flags=["synthetic"],uncertainty=None,value_status="simulated",
        data_status="synthetic")
    np.testing.assert_allclose(validate_mip_features(metadata,[1.,2.]),[1.,2.])
    for bad in [dict(metadata,available_h=0),dict(metadata,affine=np.zeros((4,4)).tolist()),
                dict(metadata,feature_names=["mean","mean"]),dict(metadata,uncertainty=[-1.,0.])]:
        with pytest.raises(ValueError):
            validate_mip_features(bad,[1.,2.])


@pytest.fixture
def synthetic_tables():
    return generate_relational(seed=42,n_patients=12)


def test_relational_join_independent_reference(synthetic_tables):
    c, fanout, ranks = sql_cohort(synthetic_tables)
    audit = relational_audit(synthetic_tables).set_index("measure").value
    assert audit["orphan_or_wrong_identity"] == 3
    assert len(c) == len(synthetic_tables["encounters"])
    assert fanout.n.gt(1).all() and ranks.acquisition_rank.ge(1).all()
    assert not c.duplicated(KEY).any()
    events = synthetic_tables["events"]
    first = c.iloc[0]
    reference = sum(all(row[k] == first[k] for k in KEY)
                    for _,row in events.iterrows())
    assert first.candidate_count == reference
    broken = {**synthetic_tables,"events":pd.concat([events,events.iloc[[0]]])}
    with pytest.raises(ValueError):
        relational_audit(broken)
    assert synthetic_tables["labs"].available_h.gt(synthetic_tables["labs"].event_h).all()

    encounters = synthetic_tables["encounters"].copy()
    encounters.loc[0, "horizon_h"] = encounters.loc[0, "index_h"]
    filtered, _, _ = sql_cohort({**synthetic_tables, "encounters": encounters})
    assert len(filtered) == len(c) - 1
    assert encounters.loc[0, "encounter_id"] not in set(filtered.encounter_id)


def test_time_boundary_and_deterministic_ties(synthetic_tables):
    c,*_ = sql_cohort(synthetic_tables)
    pairs,audit = link_candidates(c,synthetic_tables["events"])
    expected = {"EDGE_A":"selected","EDGE_B":"eligible_not_selected",
        "EDGE_FUTURE":"post_index","EDGE_UNKNOWN":"unknown_time",
        "EDGE_WRONG":"identity_unmatched","EDGE_SOURCE":"identity_unmatched",
        "EDGE_ORPHAN":"identity_unmatched","EDGE_LOOKBACK":"eligible_not_selected",
        "EDGE_OUTSIDE":"outside_lookback","EDGE_REVERSED":"availability_before_event",
        "EDGE_EVENT_FUTURE":"post_index","EDGE_NULL_EVENT":"unknown_time"}
    assert audit.set_index("event_id").reason.to_dict().items() >= expected.items()
    assert (pairs.available_h <= pairs.index_h).all()
    assert (pairs.event_h >= pairs.index_h-6).all()
    shuffled,_ = link_candidates(c,synthetic_tables["events"].sample(frac=1,random_state=9))
    assert set(pairs.event_id) == set(shuffled.event_id)
    masks = availability_table(c,pairs,audit)
    present = masks.filter(regex="_present$").to_numpy(dtype=bool)
    remaining, removed = simulated_dropout(present,.5)
    assert np.array_equal(present,remaining|removed)
    assert not (remaining & removed).any()


def test_reconcile_checks_unlabelled_encounter_presence(synthetic_tables):
    cohort, _, _ = sql_cohort(synthetic_tables)
    events = synthetic_tables["events"]
    pairs, audit = link_candidates(cohort, events)
    masks = availability_table(cohort, pairs, audit)

    reconciled = reconcile_stage_inputs(cohort, pairs, masks)
    assert len(reconciled) == len(cohort)
    assert reconciled.ehr_event_id.notna().eq(reconciled.ehr_present).all()

    bad_masks = masks.copy()
    unlabelled = cohort.loc[cohort.outcome.isna(), "encounter_id"].iloc[0]
    row = bad_masks.encounter_id.eq(unlabelled)
    bad_masks.loc[row, "image_present"] = ~bad_masks.loc[row, "image_present"]
    with pytest.raises(ValueError, match="Pair/presence mismatch for image"):
        reconcile_stage_inputs(cohort, pairs, bad_masks)

    bad_events = events.copy()
    bad_events.loc[bad_events.index[0], "event_id"] = None
    with pytest.raises(ValueError, match="Missing event identity"):
        link_candidates(cohort, bad_events)


def test_grouped_partition_and_train_only_fit(synthetic_tables):
    c,*_ = sql_cohort(synthetic_tables)
    c = c[c.outcome.notna()].copy()
    c["pulse"] = np.arange(len(c),dtype=float)
    c.loc[c.index[0],"pulse"] = np.nan
    split = grouped_split(c)
    validate_split(split)
    pd.testing.assert_frame_equal(split,grouped_split(c))
    features, settings = fit_training_transform(c,["pulse"],split)
    tr = c.merge(split,on=KEY).query("split == 'train'").pulse
    assert settings["median"][0] == pytest.approx(tr.median())
    assert settings["mean"][0] == pytest.approx(tr.fillna(tr.median()).mean())
    shifted = c.merge(split,on=KEY)
    shifted.loc[shifted.split.ne("train"),"pulse"] += 1000
    _, alternate = fit_training_transform(shifted.drop(columns="split"),["pulse"],split)
    assert alternate == settings
    assert features.pulse_missing.sum() == 1
    donors = pd.DataFrame({"donor":np.repeat(list("ABCDEF"),2),"spot":range(12)})
    ds = grouped_split(donors,group_cols=("donor",),key_cols=("spot",))
    validate_split(ds,group_cols=("donor",),key_cols=("spot",))
    sites = grouped_split(c,group_cols=("site_id",))
    validate_split(sites,group_cols=("site_id",))
    bad = split.copy()
    repeated = bad[bad.patient_id.duplicated(keep=False)].iloc[0]
    idx = bad.index[bad.patient_id.eq(repeated.patient_id)][0]
    bad.loc[idx,"split"] = "test" if bad.loc[idx,"split"] != "test" else "train"
    with pytest.raises(ValueError):
        validate_split(bad)


def test_manifest_current_file_roundtrip_and_rejection(synthetic_tables,tmp_path):
    c,*_ = sql_cohort(synthetic_tables)
    c = c[c.outcome.notna()].copy()
    c["pulse"] = np.arange(len(c),dtype=float)
    split = grouped_split(c)
    features, settings = fit_training_transform(c,["pulse"],split)
    files = {"cohort":"06_cohort.csv","split":"06_split.csv","features":"06_features.csv"}
    for role, frame in [("cohort",c),("split",split),("features",features)]:
        frame.to_csv(tmp_path/files[role],index=False)
    p = tmp_path/"06_data_manifest.json"
    save_manifest(p,files=files,settings=settings)
    manifest, tables = load_manifest(p)
    assert manifest["data_status"] == "synthetic"
    assert len(tables["features"]) == len(c)
    features.iloc[:-1].to_csv(tmp_path/files["features"],index=False)
    with pytest.raises(ValueError):
        load_manifest(p)
    manifest["schema_version"] = "0"
    p.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_manifest(p)
