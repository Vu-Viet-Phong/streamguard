"""Unit tests for StreamGuard core drift detectors, regression, embeddings, and Model Race."""
from __future__ import annotations

import numpy as np
import pytest

from backend.app.engine.datasets import compute_eda_summary, list_datasets, load_dataset
from backend.app.engine.detectors import (
    MultivariatePCADrift,
    compute_categorical_drift,
    compute_univariate_drift,
)
from backend.app.engine.embeddings import EMBEDDING_PRESETS, compute_embedding_drift
from backend.app.engine.race import run_model_race


def test_ks_decision_uses_alpha_not_statistic() -> None:
    """Ensure KS drift decision compares p_value < alpha (fixing 2024 p < statistic bug)."""
    rng = np.random.default_rng(123)
    ref = rng.normal(0.0, 1.0, size=500)
    cur_same = rng.normal(0.0, 1.0, size=500)
    res_same = compute_univariate_drift(ref, cur_same, "feat_same", alpha=0.05)
    assert res_same["drift_detected"] is False
    assert res_same["severity"] == "none"
    assert res_same["d_max"]["d_stat"] == pytest.approx(res_same["ks_statistic"], abs=1e-4)

    cur_shifted = rng.normal(1.2, 1.0, size=500)
    res_shift = compute_univariate_drift(ref, cur_shifted, "feat_shift", alpha=0.05)
    assert res_shift["drift_detected"] is True
    assert res_shift["p_value"] < 0.05
    assert res_shift["ks_statistic"] > 0.4


def test_categorical_chi2_and_tvd_drift() -> None:
    ref = np.array(["A"] * 160 + ["B"] * 30 + ["C"] * 10)
    cur = np.array(["A"] * 40 + ["B"] * 80 + ["C"] * 80)
    res = compute_categorical_drift(ref, cur, "tier", alpha=0.05)
    assert res["drift_detected"] is True
    assert res["p_value"] < 0.05
    assert res["tvd"] > 0.5


def test_elec2_detects_phase1_constant_columns() -> None:
    datasets = {d["id"]: d for d in list_datasets()}
    assert {"elec2", "fintech_credit", "iot_sensor", "elec2_regression"}.issubset(datasets.keys())

    eda = compute_eda_summary("elec2")
    flagged = {(a["phase_id"], a["feature"]) for a in eda["quality_alerts"]}
    assert ("phase_1", "vicprice") in flagged
    assert ("phase_1", "vicdemand") in flagged


def test_multivariate_pca_drift_flags_correlation_shift() -> None:
    df, info = load_dataset("fintech_credit")
    pca = MultivariatePCADrift().fit(df.iloc[:4000], info.feature_cols)
    res_ref = pca.score_chunk(df.iloc[4000:4500])
    res_late = pca.score_chunk(df.iloc[18000:19000])
    assert res_late["reconstruction_mse"] > res_ref["reconstruction_mse"]


def test_model_race_with_champion_challenger_and_root_cause() -> None:
    result = run_model_race("fintech_credit", chunk_size=1000, ref_chunks=4, safe_champion_challenger=True)
    summary = result["summary"]
    assert summary["total_chunks"] == 20
    assert summary["drift_alerts"] >= 1
    assert summary["adaptive_accuracy"] > summary["static_accuracy"]
    assert summary["online_accuracy"] > summary["static_accuracy"]
    assert len(result["root_cause"]) == len(result["feature_cols"])
    assert len(result["challenger_events"]) >= 1


def test_regression_model_race_on_elec2_price() -> None:
    result = run_model_race("elec2_regression", chunk_size=2500, ref_chunks=4, safe_champion_challenger=True)
    summary = result["summary"]
    assert summary["task_type"] == "regression"
    assert summary["static_rmse"] > 0
    assert summary["adaptive_rmse"] > 0
    assert summary["online_rmse"] > 0


def test_embedding_mmd_and_cosine_drift() -> None:
    preset = EMBEDDING_PRESETS["support_outage"]
    res = compute_embedding_drift(preset["reference_texts"], preset["current_texts"], alpha=0.05)
    assert res["drift_detected"] is True
    assert res["p_value"] < 0.05
    assert res["cosine_distance"] > 0.2
    assert len(res["ref_points"]) == len(preset["reference_texts"])
    assert len(res["emerging_terms"]) > 0
