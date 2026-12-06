"""Chronological Model Race engine: Classification & Regression, Safe Champion-Challenger, and Online HAT."""
from __future__ import annotations

from collections import deque
from typing import Any, Iterator

import numpy as np
import pandas as pd
from river.drift import ADWIN
from river.tree import HoeffdingAdaptiveTreeClassifier, HoeffdingAdaptiveTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from .datasets import load_dataset
from .detectors import (
    MultivariatePCADrift,
    compute_batch_feature_drift,
    compute_root_cause_attribution,
)


def _safe_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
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


def _safe_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if np.std(y_true) > 1e-9 else 0.0
    return {
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 4),
    }


def _estimate_confidence_accuracy(y_prob_pos: np.ndarray, calibration_offset: float) -> float:
    conf = np.maximum(y_prob_pos, 1.0 - y_prob_pos)
    est = float(np.mean(conf)) + calibration_offset
    return round(float(np.clip(est, 0.0, 1.0)), 4)


def _train_model(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    task_type: str,
    n_estimators: int = 40,
    seed: int = 42,
) -> Any:
    X = df_train[feature_cols].to_numpy(dtype=float)
    if task_type == "regression":
        y = df_train["_target"].to_numpy(dtype=float)
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        )
    else:
        y = df_train["_target"].to_numpy(dtype=int)
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        )
    model.fit(X, y)
    return model


def _predict_model(model: Any, X: np.ndarray, task_type: str) -> tuple[np.ndarray, np.ndarray]:
    if task_type == "regression":
        preds = model.predict(X).astype(float)
        return preds, preds
    probs = model.predict_proba(X)
    if probs.shape[1] == 1:
        only_cls = int(model.classes_[0])
        p_pos = np.ones(len(X)) if only_cls == 1 else np.zeros(len(X))
    else:
        pos_idx = int(np.where(model.classes_ == 1)[0][0])
        p_pos = probs[:, pos_idx]
    preds = (p_pos >= 0.5).astype(int)
    return preds, p_pos


def _extract_importances(model: Any, feature_cols: list[str]) -> dict[str, float]:
    raw = getattr(model, "feature_importances_", None)
    if raw is None or len(raw) != len(feature_cols):
        return {}
    return {col: round(float(val), 4) for col, val in zip(feature_cols, raw)}


def stream_model_race(
    dataset_id: str,
    chunk_size: int | None = None,
    ref_chunks: int | None = None,
    alpha: float = 0.05,
    ks_trigger_threshold: float = 0.18,
    retrain_window_chunks: int = 4,
    adwin_delta: float = 0.002,
    safe_champion_challenger: bool = True,
) -> Iterator[dict[str, Any]]:
    """Yield live chunk-by-chunk drift diagnostics, Champion-Challenger checks, and 3-way race metrics."""
    df, info = load_dataset(dataset_id)
    task_type = info.task_type
    c_size = chunk_size or info.default_chunk_size
    r_chunks = ref_chunks or info.default_ref_chunks

    ref_end = min(len(df) // 2, r_chunks * c_size)
    if ref_end < 100:
        ref_end = max(100, len(df) // 4)

    ref_df = df.iloc[:ref_end].copy()
    stream_df = df.iloc[ref_end:].copy()

    n_stream_chunks = max(1, int(np.ceil(len(stream_df) / c_size)))
    chunks = [
        stream_df.iloc[i * c_size : (i + 1) * c_size]
        for i in range(n_stream_chunks)
        if len(stream_df.iloc[i * c_size : (i + 1) * c_size]) >= 20
    ]

    # 1. Train Static Baseline & Initial Adaptive Champion
    static_model = _train_model(ref_df, info.feature_cols, task_type, seed=42)
    adaptive_champion = _train_model(ref_df, info.feature_cols, task_type, seed=42)
    ref_importances = _extract_importances(static_model, info.feature_cols)

    # Calibrate confidence offset for classification delayed-label estimation
    confidence_offset = 0.0
    ref_target_var = max(float(np.var(ref_df["_target"].to_numpy(dtype=float))), 1e-4)
    if task_type == "classification":
        cal_split = max(50, int(len(ref_df) * 0.7))
        cal_rf = _train_model(ref_df.iloc[:cal_split], info.feature_cols, task_type, n_estimators=25, seed=7)
        cal_X = ref_df.iloc[cal_split:][info.feature_cols].to_numpy(dtype=float)
        cal_y = ref_df.iloc[cal_split:]["_target"].to_numpy(dtype=int)
        cal_preds, cal_probs = _predict_model(cal_rf, cal_X, task_type)
        cal_acc = float(accuracy_score(cal_y, cal_preds))
        cal_conf = float(np.mean(np.maximum(cal_probs, 1.0 - cal_probs)))
        confidence_offset = cal_acc - cal_conf

    # 2. Warm-up Online Hoeffding Adaptive Tree (Classifier or Regressor)
    online_hat: Any = (
        HoeffdingAdaptiveTreeRegressor(seed=42)
        if task_type == "regression"
        else HoeffdingAdaptiveTreeClassifier(seed=42)
    )
    ref_records = ref_df[info.feature_cols].to_dict(orient="records")
    ref_targets = ref_df["_target"].tolist()
    for x_dict, y_val in zip(ref_records, ref_targets):
        online_hat.learn_one(x_dict, float(y_val) if task_type == "regression" else int(y_val))

    # 3. Multivariate PCA Drift & ADWIN Monitor
    pca_drift = MultivariatePCADrift().fit(ref_df, info.feature_cols)
    adwin = ADWIN(delta=adwin_delta)
    drift_baseline_df = ref_df

    recent_buffer: deque[pd.DataFrame] = deque(maxlen=max(2, retrain_window_chunks))
    recent_buffer.append(ref_df.iloc[-c_size:])

    # Shadow Challenger state
    pending_challenger: dict[str, Any] | None = None
    active_version = 1

    # Cumulative trackers
    cum_samples = 0
    cum_static_correct = 0
    cum_adaptive_correct = 0
    cum_online_correct = 0
    cum_static_sq_err = 0.0
    cum_adaptive_sq_err = 0.0
    cum_online_sq_err = 0.0
    cum_static_abs_err = 0.0
    cum_adaptive_abs_err = 0.0
    cum_online_abs_err = 0.0

    retrain_cooldown = 0
    post_drift_refine = 0
    total_retrains = 0
    total_drift_alerts = 0
    challengers_promoted = 0
    challengers_rejected = 0

    for chunk_idx, chunk_df in enumerate(chunks):
        start_row = int(chunk_df.index[0])
        end_row = int(chunk_df.index[-1])
        X_chunk = chunk_df[info.feature_cols].to_numpy(dtype=float)
        y_chunk = (
            chunk_df["_target"].to_numpy(dtype=float)
            if task_type == "regression"
            else chunk_df["_target"].to_numpy(dtype=int)
        )

        # Static & Adaptive predictions
        static_preds, static_probs = _predict_model(static_model, X_chunk, task_type)
        adaptive_preds, adaptive_probs = _predict_model(adaptive_champion, X_chunk, task_type)

        # Online HAT prequential evaluation
        online_preds = np.zeros(len(chunk_df), dtype=float if task_type == "regression" else int)
        online_probs = np.zeros(len(chunk_df), dtype=float)
        chunk_records = chunk_df[info.feature_cols].to_dict(orient="records")
        for i, (x_dict, y_val) in enumerate(zip(chunk_records, y_chunk)):
            if task_type == "regression":
                pred_val = float(online_hat.predict_one(x_dict) or 0.0)
                online_preds[i] = pred_val
                online_probs[i] = pred_val
                online_hat.learn_one(x_dict, float(y_val))
            else:
                proba_dict = online_hat.predict_proba_one(x_dict)
                p1 = float(proba_dict.get(1, proba_dict.get(True, 0.5)))
                pred_cls = 1 if p1 >= 0.5 else 0
                online_preds[i] = pred_cls
                online_probs[i] = p1
                online_hat.learn_one(x_dict, int(y_val))

        # Champion-Challenger Shadow Evaluation on incoming chunk
        challenger_event: dict[str, Any] | None = None
        if pending_challenger is not None:
            chal_model = pending_challenger["model"]
            chal_preds, _ = _predict_model(chal_model, X_chunk, task_type)
            if task_type == "regression":
                champ_score = -float(np.sqrt(mean_squared_error(y_chunk, adaptive_preds)))
                chal_score = -float(np.sqrt(mean_squared_error(y_chunk, chal_preds)))
                champ_display = round(-champ_score, 5)
                chal_display = round(-chal_score, 5)
                metric_label = "RMSE"
            else:
                champ_score = float(accuracy_score(y_chunk, adaptive_preds))
                chal_score = float(accuracy_score(y_chunk, chal_preds))
                champ_display = round(champ_score, 4)
                chal_display = round(chal_score, 4)
                metric_label = "Accuracy"

            promoted = bool(chal_score > champ_score)
            if promoted:
                adaptive_champion = chal_model
                adaptive_preds = chal_preds
                if task_type == "classification":
                    _, adaptive_probs = _predict_model(adaptive_champion, X_chunk, task_type)
                drift_baseline_df = pending_challenger["train_df"]
                recent_buffer.clear()
                recent_buffer.append(pending_challenger["train_df"])
                recent_buffer.append(chunk_df)
                active_version += 1
                total_retrains += 1
                challengers_promoted += 1
                post_drift_refine = 1
                adwin = ADWIN(delta=adwin_delta)
            else:
                challengers_rejected += 1
                recent_buffer.append(chunk_df)

            challenger_event = {
                "chunk_idx": chunk_idx,
                "decision": "promoted" if promoted else "rejected",
                "version": f"v{active_version}" if promoted else f"v{active_version} (retained)",
                "metric": metric_label,
                "champion_score": champ_display,
                "challenger_score": chal_display,
                "trigger_reason": pending_challenger["reason"],
                "importances": _extract_importances(adaptive_champion, info.feature_cols),
            }
            pending_challenger = None

        # Compute chunk metrics
        n_c = len(y_chunk)
        cum_samples += n_c
        if task_type == "regression":
            static_m = _safe_regression_metrics(y_chunk, static_preds)
            adaptive_m = _safe_regression_metrics(y_chunk, adaptive_preds)
            online_m = _safe_regression_metrics(y_chunk, online_preds)

            cum_static_sq_err += float(np.sum((y_chunk - static_preds) ** 2))
            cum_adaptive_sq_err += float(np.sum((y_chunk - adaptive_preds) ** 2))
            cum_online_sq_err += float(np.sum((y_chunk - online_preds) ** 2))
            cum_static_abs_err += float(np.sum(np.abs(y_chunk - static_preds)))
            cum_adaptive_abs_err += float(np.sum(np.abs(y_chunk - adaptive_preds)))
            cum_online_abs_err += float(np.sum(np.abs(y_chunk - online_preds)))

            static_payload = {
                **static_m,
                "cumulative_rmse": round(float(np.sqrt(cum_static_sq_err / cum_samples)), 5),
                "cumulative_mae": round(cum_static_abs_err / cum_samples, 5),
            }
            adaptive_payload = {
                **adaptive_m,
                "cumulative_rmse": round(float(np.sqrt(cum_adaptive_sq_err / cum_samples)), 5),
                "cumulative_mae": round(cum_adaptive_abs_err / cum_samples, 5),
            }
            online_payload = {
                **online_m,
                "cumulative_rmse": round(float(np.sqrt(cum_online_sq_err / cum_samples)), 5),
                "cumulative_mae": round(cum_online_abs_err / cum_samples, 5),
            }
        else:
            static_m = _safe_binary_metrics(y_chunk, static_preds, static_probs)
            adaptive_m = _safe_binary_metrics(y_chunk, adaptive_preds, adaptive_probs)
            online_m = _safe_binary_metrics(y_chunk, online_preds, online_probs)

            cum_static_correct += int(np.sum(static_preds == y_chunk))
            cum_adaptive_correct += int(np.sum(adaptive_preds == y_chunk))
            cum_online_correct += int(np.sum(online_preds == y_chunk))

            static_payload = {
                **static_m,
                "estimated_accuracy": _estimate_confidence_accuracy(static_probs, confidence_offset),
                "cumulative_accuracy": round(cum_static_correct / cum_samples, 4),
            }
            adaptive_payload = {
                **adaptive_m,
                "cumulative_accuracy": round(cum_adaptive_correct / cum_samples, 4),
            }
            online_payload = {
                **online_m,
                "cumulative_accuracy": round(cum_online_correct / cum_samples, 4),
            }

        # Univariate + Categorical + Multivariate PCA Drift
        feat_drift = compute_batch_feature_drift(
            ref_df,
            chunk_df,
            info.feature_cols,
            alpha=alpha,
            include_curves=False,
            categorical_cols=info.categorical_cols,
        )
        active_drift = (
            feat_drift
            if drift_baseline_df is ref_df
            else compute_batch_feature_drift(
                drift_baseline_df, chunk_df, info.feature_cols, alpha=alpha, include_curves=False
            )
        )
        pca_res = pca_drift.score_chunk(chunk_df)

        # ADWIN Concept Drift detection
        adwin_triggered = False
        if task_type == "regression":
            errs = np.clip(((adaptive_preds - y_chunk) ** 2) / ref_target_var, 0.0, 10.0)
            for err in errs:
                adwin.update(float(err))
                if adwin.drift_detected:
                    adwin_triggered = True
        else:
            for err in (adaptive_preds != y_chunk).astype(int):
                adwin.update(int(err))
                if adwin.drift_detected:
                    adwin_triggered = True

        high_ks_features = [
            f["feature"]
            for f in active_drift["features"]
            if f["drift_detected"] and f["ks_statistic"] >= ks_trigger_threshold and f["quality_flag"] is None
        ]
        covariate_triggered = len(high_ks_features) >= max(1, len(info.feature_cols) // 2)

        retrained_here = False
        alert_reason = None

        if challenger_event and challenger_event["decision"] == "promoted":
            retrained_here = True
            alert_reason = f"Challenger Promoted ({challenger_event['version']})"

        if adwin_triggered and retrain_cooldown == 0:
            total_drift_alerts += 1
            reason = "ADWIN Concept Drift (Error Spike)"
            if safe_champion_challenger and chunk_idx < len(chunks) - 1:
                chal_model = _train_model(chunk_df, info.feature_cols, task_type, seed=42 + chunk_idx)
                pending_challenger = {"model": chal_model, "train_df": chunk_df, "reason": reason}
                retrain_cooldown = 2
                alert_reason = alert_reason or f"{reason} -> Shadow Challenger Trained"
            else:
                recent_buffer.clear()
                recent_buffer.append(chunk_df)
                adaptive_champion = _train_model(chunk_df, info.feature_cols, task_type, seed=42 + chunk_idx)
                drift_baseline_df = chunk_df
                adwin = ADWIN(delta=adwin_delta)
                active_version += 1
                retrained_here = True
                total_retrains += 1
                post_drift_refine = 2
                retrain_cooldown = 2
                alert_reason = reason
        elif post_drift_refine > 0:
            recent_buffer.append(chunk_df)
            retrain_df = pd.concat(list(recent_buffer), ignore_index=True)
            adaptive_champion = _train_model(retrain_df, info.feature_cols, task_type, seed=42 + chunk_idx)
            drift_baseline_df = retrain_df
            post_drift_refine -= 1
            retrained_here = True
        elif covariate_triggered and retrain_cooldown == 0:
            total_drift_alerts += 1
            reason = f"Covariate Shift ({', '.join(high_ks_features[:3])})"
            recent_buffer.append(chunk_df)
            retrain_df = pd.concat(list(recent_buffer), ignore_index=True)
            if safe_champion_challenger and chunk_idx < len(chunks) - 1:
                chal_model = _train_model(retrain_df, info.feature_cols, task_type, seed=42 + chunk_idx)
                pending_challenger = {"model": chal_model, "train_df": retrain_df, "reason": reason}
                retrain_cooldown = 2
                alert_reason = alert_reason or f"{reason} -> Shadow Challenger Trained"
            else:
                adaptive_champion = _train_model(retrain_df, info.feature_cols, task_type, seed=42 + chunk_idx)
                drift_baseline_df = retrain_df
                adwin = ADWIN(delta=adwin_delta)
                active_version += 1
                retrained_here = True
                total_retrains += 1
                retrain_cooldown = 2
                alert_reason = reason
        else:
            recent_buffer.append(chunk_df)
            if retrain_cooldown > 0:
                retrain_cooldown -= 1

        yield {
            "chunk_idx": chunk_idx,
            "total_chunks": len(chunks),
            "start_row": start_row,
            "end_row": end_row,
            "chunk_size": n_c,
            "task_type": task_type,
            "static": static_payload,
            "adaptive": adaptive_payload,
            "online": online_payload,
            "drift": {
                "mean_ks": feat_drift["mean_ks"],
                "mean_js": feat_drift["mean_js"],
                "drifted_features_count": feat_drift["drifted_features"],
                "feature_ks": {f["feature"]: f["ks_statistic"] for f in feat_drift["features"]},
                "feature_pvalues": {f["feature"]: f["p_value"] for f in feat_drift["features"]},
                "categorical_tvd": {
                    cf["feature"]: cf["tvd"] for cf in feat_drift.get("categorical_features", [])
                },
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
                "challenger_event": challenger_event,
            },
            "totals": {
                "samples_processed": cum_samples,
                "drift_alerts": total_drift_alerts,
                "retrains": total_retrains,
                "active_version": f"v{active_version}",
                "challengers_promoted": challengers_promoted,
                "challengers_rejected": challengers_rejected,
            },
            "importances": {
                "reference": ref_importances,
                "active": _extract_importances(adaptive_champion, info.feature_cols),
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
    safe_champion_challenger: bool = True,
) -> dict[str, Any]:
    """Execute full chronological Model Race, Champion-Challenger audit, and Root-Cause ranking."""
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
            safe_champion_challenger=safe_champion_challenger,
        )
    )
    if not chunks:
        raise ValueError(f"Dataset '{dataset_id}' produced zero stream chunks")

    last = chunks[-1]
    task_type = info.task_type

    if task_type == "regression":
        static_val = last["static"]["cumulative_rmse"]
        adaptive_val = last["adaptive"]["cumulative_rmse"]
        online_val = last["online"]["cumulative_rmse"]
        summary: dict[str, Any] = {
            "task_type": "regression",
            "total_chunks": len(chunks),
            "samples_evaluated": last["totals"]["samples_processed"],
            "static_rmse": static_val,
            "adaptive_rmse": adaptive_val,
            "online_rmse": online_val,
            "rmse_reduction_adaptive": round(static_val - adaptive_val, 5),
            "rmse_reduction_online": round(static_val - online_val, 5),
            # Compatibility aliases for unified UI cards
            "static_accuracy": static_val,
            "adaptive_accuracy": adaptive_val,
            "online_accuracy": online_val,
            "accuracy_gain_adaptive": round(static_val - adaptive_val, 5),
            "accuracy_gain_online": round(static_val - online_val, 5),
            "drift_alerts": last["totals"]["drift_alerts"],
            "retrains": last["totals"]["retrains"],
            "active_version": last["totals"]["active_version"],
            "challengers_promoted": last["totals"]["challengers_promoted"],
            "challengers_rejected": last["totals"]["challengers_rejected"],
        }
    else:
        static_cum = last["static"]["cumulative_accuracy"]
        adaptive_cum = last["adaptive"]["cumulative_accuracy"]
        online_cum = last["online"]["cumulative_accuracy"]
        summary = {
            "task_type": "classification",
            "total_chunks": len(chunks),
            "samples_evaluated": last["totals"]["samples_processed"],
            "static_accuracy": static_cum,
            "adaptive_accuracy": adaptive_cum,
            "online_accuracy": online_cum,
            "accuracy_gain_adaptive": round(adaptive_cum - static_cum, 4),
            "accuracy_gain_online": round(online_cum - static_cum, 4),
            "drift_alerts": last["totals"]["drift_alerts"],
            "retrains": last["totals"]["retrains"],
            "active_version": last["totals"]["active_version"],
            "challengers_promoted": last["totals"]["challengers_promoted"],
            "challengers_rejected": last["totals"]["challengers_rejected"],
        }

    drift_events = [
        {
            "chunk_idx": c["chunk_idx"],
            "start_row": c["start_row"],
            "end_row": c["end_row"],
            "reason": c["drift"]["alert_reason"],
            "retrained": c["drift"]["retrained"],
            "mean_ks": c["drift"]["mean_ks"],
            "static_acc": c["static"].get("accuracy", c["static"].get("rmse")),
            "adaptive_acc": c["adaptive"].get("accuracy", c["adaptive"].get("rmse")),
        }
        for c in chunks
        if c["drift"]["alert_reason"] is not None
    ]

    challenger_events = [
        c["drift"]["challenger_event"]
        for c in chunks
        if c["drift"].get("challenger_event") is not None
    ]

    root_cause = compute_root_cause_attribution(chunks, info.feature_cols, task_type=task_type)

    return {
        "dataset_id": dataset_id,
        "dataset_name": info.name,
        "task_type": task_type,
        "feature_cols": info.feature_cols,
        "categorical_cols": info.categorical_cols,
        "drift_annotations": info.drift_annotations,
        "config": {
            "chunk_size": chunk_size or info.default_chunk_size,
            "ref_chunks": ref_chunks or info.default_ref_chunks,
            "alpha": alpha,
            "ks_trigger_threshold": ks_trigger_threshold,
            "retrain_window_chunks": retrain_window_chunks,
            "adwin_delta": adwin_delta,
            "safe_champion_challenger": safe_champion_challenger,
        },
        "summary": summary,
        "drift_events": drift_events,
        "challenger_events": challenger_events,
        "root_cause": root_cause,
        "importances": last["importances"],
        "chunks": chunks,
    }
