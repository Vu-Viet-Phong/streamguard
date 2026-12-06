"""Chronological Model Race engine: Static RF vs. Drift-Triggered Adaptive RF vs. Online HAT."""
from __future__ import annotations

from collections import deque
from typing import Any, Iterator

import numpy as np
import pandas as pd
from river.drift import ADWIN
from river.tree import HoeffdingAdaptiveTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

from .datasets import DatasetInfo, load_dataset
from .detectors import MultivariatePCADrift, compute_batch_feature_drift


def _safe_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute Accuracy, F1, and clipped Log-Loss safely even if a chunk has 1 class."""
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    try:
        loss = float(log_loss(y_true, clipped, labels=[0, 1]))
    except ValueError:
        loss = 0.0
    return {
        "accuracy": round(acc, 4),
        "f1": round(f1, 4),
        "log_loss": round(loss, 4),
    }


def _estimate_confidence_accuracy(y_prob_pos: np.ndarray, calibration_offset: float) -> float:
    """Estimate chunk accuracy without ground-truth labels via calibrated model confidence."""
    conf = np.maximum(y_prob_pos, 1.0 - y_prob_pos)
    est = float(np.mean(conf)) + calibration_offset
    return round(float(np.clip(est, 0.0, 1.0)), 4)


def _train_rf(df_train: pd.DataFrame, feature_cols: list[str], n_estimators: int = 40, seed: int = 42) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(df_train[feature_cols].to_numpy(dtype=float), df_train["_target"].to_numpy(dtype=int))
    return clf


def _predict_rf(clf: RandomForestClassifier, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = clf.predict_proba(X)
    if probs.shape[1] == 1:
        only_cls = int(clf.classes_[0])
        p_pos = np.ones(len(X)) if only_cls == 1 else np.zeros(len(X))
    else:
        pos_idx = int(np.where(clf.classes_ == 1)[0][0])
        p_pos = probs[:, pos_idx]
    preds = (p_pos >= 0.5).astype(int)
    return preds, p_pos


def stream_model_race(
    dataset_id: str,
    chunk_size: int | None = None,
    ref_chunks: int | None = None,
    alpha: float = 0.05,
    ks_trigger_threshold: float = 0.18,
    retrain_window_chunks: int = 4,
    adwin_delta: float = 0.002,
) -> Iterator[dict[str, Any]]:
    """Yield live chunk-by-chunk drift diagnostics and 3-way model race results."""
    df, info = load_dataset(dataset_id)
    c_size = chunk_size or info.default_chunk_size
    r_chunks = ref_chunks or info.default_ref_chunks

    ref_end = min(len(df) // 2, r_chunks * c_size)
    if ref_end < 100:
        ref_end = max(100, len(df) // 4)

    ref_df = df.iloc[:ref_end].copy()
    stream_df = df.iloc[ref_end:].copy()

    # Split remaining stream chronologically into chunks
    n_stream_chunks = max(1, int(np.ceil(len(stream_df) / c_size)))
    chunks = [
        stream_df.iloc[i * c_size : (i + 1) * c_size]
        for i in range(n_stream_chunks)
        if len(stream_df.iloc[i * c_size : (i + 1) * c_size]) >= 20
    ]

    # 1. Fit Static RF & Adaptive RF on Reference Window
    static_rf = _train_rf(ref_df, info.feature_cols, seed=42)
    adaptive_rf = _train_rf(ref_df, info.feature_cols, seed=42)

    # Calibrate confidence offset on tail of reference window for delayed-label estimation
    cal_split = max(50, int(len(ref_df) * 0.7))
    cal_rf = _train_rf(ref_df.iloc[:cal_split], info.feature_cols, n_estimators=25, seed=7)
    cal_X = ref_df.iloc[cal_split:][info.feature_cols].to_numpy(dtype=float)
    cal_y = ref_df.iloc[cal_split:]["_target"].to_numpy(dtype=int)
    cal_preds, cal_probs = _predict_rf(cal_rf, cal_X)
    cal_acc = float(accuracy_score(cal_y, cal_preds))
    cal_conf = float(np.mean(np.maximum(cal_probs, 1.0 - cal_probs)))
    confidence_offset = cal_acc - cal_conf

    # 2. Warm-up Online Hoeffding Adaptive Tree (HAT) on Reference Window
    online_hat = HoeffdingAdaptiveTreeClassifier(seed=42)
    ref_records = ref_df[info.feature_cols].to_dict(orient="records")
    ref_targets = ref_df["_target"].tolist()
    for x_dict, y_val in zip(ref_records, ref_targets):
        online_hat.learn_one(x_dict, int(y_val))

    # 3. Fit Multivariate PCA Drift & ADWIN Error Monitor
    pca_drift = MultivariatePCADrift().fit(ref_df, info.feature_cols)
    adwin = ADWIN(delta=adwin_delta)
    drift_baseline_df = ref_df

    # Sliding history buffer for drift-triggered retraining
    recent_buffer: deque[pd.DataFrame] = deque(maxlen=max(2, retrain_window_chunks))
    recent_buffer.append(ref_df.iloc[-c_size:])

    cum_static_correct = 0
    cum_adaptive_correct = 0
    cum_online_correct = 0
    cum_samples = 0
    retrain_cooldown = 0
    post_drift_refine = 0
    total_retrains = 0
    total_drift_alerts = 0

    for chunk_idx, chunk_df in enumerate(chunks):
        start_row = int(chunk_df.index[0])
        end_row = int(chunk_df.index[-1])
        X_chunk = chunk_df[info.feature_cols].to_numpy(dtype=float)
        y_chunk = chunk_df["_target"].to_numpy(dtype=int)

        # Predict with Static RF & Adaptive RF
        static_preds, static_probs = _predict_rf(static_rf, X_chunk)
        adaptive_preds, adaptive_probs = _predict_rf(adaptive_rf, X_chunk)

        static_metrics = _safe_binary_metrics(y_chunk, static_preds, static_probs)
        adaptive_metrics = _safe_binary_metrics(y_chunk, adaptive_preds, adaptive_probs)
        est_static_acc = _estimate_confidence_accuracy(static_probs, confidence_offset)

        # Online HAT: prequential predict-then-learn on every row in chunk
        online_preds = np.zeros(len(chunk_df), dtype=int)
        online_probs = np.zeros(len(chunk_df), dtype=float)
        chunk_records = chunk_df[info.feature_cols].to_dict(orient="records")
        for i, (x_dict, y_val) in enumerate(zip(chunk_records, y_chunk)):
            proba_dict = online_hat.predict_proba_one(x_dict)
            p1 = float(proba_dict.get(1, proba_dict.get(True, 0.5)))
            pred = 1 if p1 >= 0.5 else 0
            online_preds[i] = pred
            online_probs[i] = p1
            online_hat.learn_one(x_dict, int(y_val))

        online_metrics = _safe_binary_metrics(y_chunk, online_preds, online_probs)

        # Global univariate feature drift vs original Reference window (for observability charts)
        feat_drift = compute_batch_feature_drift(
            ref_df, chunk_df, info.feature_cols, alpha=alpha, include_curves=False
        )
        # Incremental covariate drift vs active model's training baseline (avoids permanent triggers)
        active_drift = (
            feat_drift
            if drift_baseline_df is ref_df
            else compute_batch_feature_drift(
                drift_baseline_df, chunk_df, info.feature_cols, alpha=alpha, include_curves=False
            )
        )
        pca_res = pca_drift.score_chunk(chunk_df)

        # ADWIN Concept Drift monitoring on Adaptive RF prediction error stream (0=correct, 1=error)
        adwin_triggered = False
        for err in (adaptive_preds != y_chunk).astype(int):
            adwin.update(int(err))
            if adwin.drift_detected:
                adwin_triggered = True

        # Check Feature Covariate Drift trigger against current model baseline
        high_ks_features = [
            f["feature"]
            for f in active_drift["features"]
            if f["drift_detected"] and f["ks_statistic"] >= ks_trigger_threshold and f["quality_flag"] is None
        ]
        covariate_triggered = len(high_ks_features) >= max(1, len(info.feature_cols) // 2)

        retrained_here = False
        alert_reason = None
        if adwin_triggered:
            total_drift_alerts += 1
            # Purge stale pre-drift chunks so adaptive model learns purely from post-drift regime
            recent_buffer.clear()
            recent_buffer.append(chunk_df)
            adaptive_rf = _train_rf(chunk_df, info.feature_cols, seed=42 + chunk_idx)
            drift_baseline_df = chunk_df
            adwin = ADWIN(delta=adwin_delta)
            retrained_here = True
            total_retrains += 1
            post_drift_refine = 2
            retrain_cooldown = 2
            alert_reason = "ADWIN Concept Drift (Error Spike)"
        elif post_drift_refine > 0:
            # Accumulate clean post-drift chunks to stabilize the newly retrained model
            recent_buffer.append(chunk_df)
            retrain_df = pd.concat(list(recent_buffer), ignore_index=True)
            adaptive_rf = _train_rf(retrain_df, info.feature_cols, seed=42 + chunk_idx)
            drift_baseline_df = retrain_df
            post_drift_refine -= 1
            retrained_here = True
        elif covariate_triggered and retrain_cooldown == 0:
            total_drift_alerts += 1
            recent_buffer.append(chunk_df)
            retrain_df = pd.concat(list(recent_buffer), ignore_index=True)
            adaptive_rf = _train_rf(retrain_df, info.feature_cols, seed=42 + chunk_idx)
            drift_baseline_df = retrain_df
            adwin = ADWIN(delta=adwin_delta)
            retrained_here = True
            total_retrains += 1
            retrain_cooldown = 2
            alert_reason = f"Covariate Shift ({', '.join(high_ks_features[:3])})"
        else:
            recent_buffer.append(chunk_df)
            if retrain_cooldown > 0:
                retrain_cooldown -= 1

        # Cumulative accuracies
        n_c = len(y_chunk)
        cum_samples += n_c
        cum_static_correct += int(np.sum(static_preds == y_chunk))
        cum_adaptive_correct += int(np.sum(adaptive_preds == y_chunk))
        cum_online_correct += int(np.sum(online_preds == y_chunk))

        yield {
            "chunk_idx": chunk_idx,
            "total_chunks": len(chunks),
            "start_row": start_row,
            "end_row": end_row,
            "chunk_size": n_c,
            "static": {
                **static_metrics,
                "estimated_accuracy": est_static_acc,
                "cumulative_accuracy": round(cum_static_correct / cum_samples, 4),
            },
            "adaptive": {
                **adaptive_metrics,
                "cumulative_accuracy": round(cum_adaptive_correct / cum_samples, 4),
            },
            "online": {
                **online_metrics,
                "cumulative_accuracy": round(cum_online_correct / cum_samples, 4),
            },
            "drift": {
                "mean_ks": feat_drift["mean_ks"],
                "mean_js": feat_drift["mean_js"],
                "drifted_features_count": feat_drift["drifted_features"],
                "feature_ks": {f["feature"]: f["ks_statistic"] for f in feat_drift["features"]},
                "feature_pvalues": {f["feature"]: f["p_value"] for f in feat_drift["features"]},
                "quality_flags": {
                    f["feature"]: f["quality_flag"]
                    for f in feat_drift["features"]
                    if f["quality_flag"] is not None
                },
                "pca": pca_res,
                "adwin_triggered": adwin_triggered,
                "covariate_triggered": covariate_triggered,
                "retrained": retrained_here,
                "alert_reason": alert_reason,
            },
            "totals": {
                "samples_processed": cum_samples,
                "drift_alerts": total_drift_alerts,
                "retrains": total_retrains,
            },
        }


def run_model_race(
    dataset_id: str,
    chunk_size: int | None = None,
    ref_chunks: int | None = None,
    alpha: float = 0.05,
    ks_trigger_threshold: float = 0.18,
    retrain_window_chunks: int = 4,
    adwin_delta: float = 0.002,
) -> dict[str, Any]:
    """Execute full chronological Model Race and collect summary KPIs + timeline."""
    _, info = load_dataset(dataset_id)
    chunks = list(
        stream_model_race(
            dataset_id=dataset_id,
            chunk_size=chunk_size,
            ref_chunks=ref_chunks,
            alpha=alpha,
            ks_trigger_threshold=ks_trigger_threshold,
            retrain_window_chunks=retrain_window_chunks,
            adwin_delta=adwin_delta,
        )
    )
    if not chunks:
        raise ValueError(f"Dataset '{dataset_id}' produced zero stream chunks")

    last = chunks[-1]
    static_cum = last["static"]["cumulative_accuracy"]
    adaptive_cum = last["adaptive"]["cumulative_accuracy"]
    online_cum = last["online"]["cumulative_accuracy"]

    drift_events = [
        {
            "chunk_idx": c["chunk_idx"],
            "start_row": c["start_row"],
            "end_row": c["end_row"],
            "reason": c["drift"]["alert_reason"],
            "retrained": c["drift"]["retrained"],
            "mean_ks": c["drift"]["mean_ks"],
            "static_acc": c["static"]["accuracy"],
            "adaptive_acc": c["adaptive"]["accuracy"],
        }
        for c in chunks
        if c["drift"]["alert_reason"] is not None
    ]

    return {
        "dataset_id": dataset_id,
        "dataset_name": info.name,
        "feature_cols": info.feature_cols,
        "drift_annotations": info.drift_annotations,
        "config": {
            "chunk_size": chunk_size or info.default_chunk_size,
            "ref_chunks": ref_chunks or info.default_ref_chunks,
            "alpha": alpha,
            "ks_trigger_threshold": ks_trigger_threshold,
            "retrain_window_chunks": retrain_window_chunks,
            "adwin_delta": adwin_delta,
        },
        "summary": {
            "total_chunks": len(chunks),
            "samples_evaluated": last["totals"]["samples_processed"],
            "static_accuracy": static_cum,
            "adaptive_accuracy": adaptive_cum,
            "online_accuracy": online_cum,
            "accuracy_gain_adaptive": round(adaptive_cum - static_cum, 4),
            "accuracy_gain_online": round(online_cum - static_cum, 4),
            "drift_alerts": last["totals"]["drift_alerts"],
            "retrains": last["totals"]["retrains"],
        },
        "drift_events": drift_events,
        "chunks": chunks,
    }
