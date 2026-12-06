"""Unit tests for StreamGuard core drift detectors, dataset quality auditing, and Model Race."""
from __future__ import annotations

import numpy as np
import pytest

from backend.app.engine.datasets import compute_eda_summary, list_datasets, load_dataset
from backend.app.engine.detectors import MultivariatePCADrift, compute_univariate_drift
from backend.app.engine.race import run_model_race


def test_ks_decision_uses_alpha_not_statistic() -> None:
    """Ensure KS drift decision compares p_value < alpha (fixing 2024 p < statistic bug)."""
    rng = np.random.default_rng(123)
    # Identical distribution -> p-value should be high, KS statistic small -> no drift
    ref = rng.normal(0.0, 1.0, size=500)
    cur_same = rng.normal(0.0, 1.0, size=500)
    res_same = compute_univariate_drift(ref, cur_same, "feat_same", alpha=0.05)
    assert res_same["drift_detected"] is False
    assert res_same["severity"] == "none"
    assert res_same["d_max"]["d_stat"] == pytest.approx(res_same["ks_statistic"], abs=1e-4)

    # Shifted distribution -> p-value < 0.05 -> drift detected
    cur_shifted = rng.normal(1.2, 1.0, size=500)
    res_shift = compute_univariate_drift(ref, cur_shifted, "feat_shift", alpha=0.05)
    assert res_shift["drift_detected"] is True
    assert res_shift["p_value"] < 0.05
    assert res_shift["ks_statistic"] > 0.4
    assert len(res_shift["ecdf_points"]) > 10
    assert len(res_shift["kde_points"]) == 80


def test_elec2_detects_phase1_constant_columns() -> None:
    """Verify ELEC2 EDA catches the zero-variance imputed vicprice/vicdemand columns in Phase 1."""
    datasets = {d["id"]: d for d in list_datasets()}
    assert {"elec2", "fintech_credit", "iot_sensor"}.issubset(datasets.keys())

    eda = compute_eda_summary("elec2")
    alerts = eda["quality_alerts"]
    flagged = {(a["phase_id"], a["feature"]) for a in alerts}
    assert ("phase_1", "vicprice") in flagged
    assert ("phase_1", "vicdemand") in flagged


def test_multivariate_pca_drift_flags_correlation_shift() -> None:
    df, info = load_dataset("fintech_credit")
    ref_df = df.iloc[:4000]
    late_df = df.iloc[18000:19000]
    pca = MultivariatePCADrift().fit(ref_df, info.feature_cols)
    res_ref = pca.score_chunk(df.iloc[4000:4500])
    res_late = pca.score_chunk(late_df)
    assert res_late["reconstruction_mse"] > res_ref["reconstruction_mse"]


def test_model_race_adaptive_beats_static_on_fintech_drift() -> None:
    """Chronological race on FinTech drift stream must show adaptive recovery over static baseline."""
    result = run_model_race("fintech_credit", chunk_size=1000, ref_chunks=4)
    summary = result["summary"]
    assert summary["total_chunks"] == 20
    assert summary["drift_alerts"] >= 1
    assert summary["retrains"] >= 1
    assert summary["adaptive_accuracy"] > summary["static_accuracy"]
    assert summary["online_accuracy"] > summary["static_accuracy"]
