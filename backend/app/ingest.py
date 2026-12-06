"""Real-time micro-batch ingestion gateway for live external records."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from river.drift import ADWIN

from .alerts import dispatch_drift_alert
from .engine.datasets import load_dataset
from .engine.detectors import compute_batch_feature_drift
from .engine.race import _predict_model, _train_model


@dataclass
class LiveIngestSession:
    """In-memory live scoring + micro-batch drift detector for an active dataset stream."""

    dataset_id: str
    feature_cols: list[str]
    task_type: str
    ref_df: pd.DataFrame
    model: Any
    adwin: ADWIN = field(default_factory=lambda: ADWIN(delta=0.002))
    buffer: list[dict[str, Any]] = field(default_factory=list)
    micro_batch_size: int = 25
    total_ingested: int = 0
    total_labeled: int = 0
    correct_count: int = 0
    batches_evaluated: int = 0
    drift_alerts: int = 0
    recent_events: list[dict[str, Any]] = field(default_factory=list)

    def ingest_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        predictions = []
        for rec in records:
            row_feats = [float(rec.get(c, 0.0)) for c in self.feature_cols]
            X = np.array([row_feats], dtype=float)
            pred, prob = _predict_model(self.model, X, self.task_type)
            pred_val = float(pred[0]) if self.task_type == "regression" else int(pred[0])

            y_true = rec.get("target")
            if y_true is not None:
                self.total_labeled += 1
                if self.task_type == "classification":
                    is_ok = int(int(y_true) == int(pred_val))
                    self.correct_count += is_ok
                    self.adwin.update(1 - is_ok)
                else:
                    err = abs(float(y_true) - float(pred_val))
                    self.adwin.update(min(err, 5.0))

            self.total_ingested += 1
            stored = {c: float(rec.get(c, 0.0)) for c in self.feature_cols}
            if y_true is not None:
                stored["_target"] = float(y_true) if self.task_type == "regression" else int(y_true)
            self.buffer.append(stored)

            predictions.append(
                {
                    "prediction": pred_val,
                    "confidence": round(float(max(prob[0], 1.0 - prob[0])), 4)
                    if self.task_type == "classification"
                    else None,
                }
            )

        batch_alert = None
        if len(self.buffer) >= self.micro_batch_size:
            batch_df = pd.DataFrame(self.buffer)
            self.buffer.clear()
            self.batches_evaluated += 1
            drift = compute_batch_feature_drift(
                self.ref_df,
                batch_df,
                self.feature_cols,
                alpha=0.05,
                include_curves=False,
            )
            adwin_hit = bool(self.adwin.drift_detected)
            high_ks = [f["feature"] for f in drift["features"] if f["drift_detected"] and f["ks_statistic"] >= 0.25]
            if adwin_hit or len(high_ks) >= max(1, len(self.feature_cols) // 2):
                self.drift_alerts += 1
                reason = (
                    "ADWIN Concept Drift on Live Ingest"
                    if adwin_hit
                    else f"Live Covariate Shift ({', '.join(high_ks[:3])})"
                )
                batch_alert = {
                    "batch_idx": self.batches_evaluated,
                    "reason": reason,
                    "mean_ks": drift["mean_ks"],
                    "drifted_features": drift["drifted_features"],
                }
                self.recent_events.insert(0, batch_alert)
                self.recent_events = self.recent_events[:20]
                dispatch_drift_alert(
                    dataset_id=self.dataset_id,
                    title=f"Live Drift Alert on {self.dataset_id}",
                    message=f"{reason} | Mean KS: {drift['mean_ks']:.4f} | Samples: {self.total_ingested}",
                )

        return {
            "dataset_id": self.dataset_id,
            "ingested": len(records),
            "predictions": predictions,
            "batch_alert": batch_alert,
            "status": self.get_status(),
        }

    def get_status(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "task_type": self.task_type,
            "feature_cols": self.feature_cols,
            "total_ingested": self.total_ingested,
            "buffer_size": len(self.buffer),
            "micro_batch_size": self.micro_batch_size,
            "batches_evaluated": self.batches_evaluated,
            "drift_alerts": self.drift_alerts,
            "live_accuracy": round(self.correct_count / self.total_labeled, 4)
            if self.total_labeled > 0 and self.task_type == "classification"
            else None,
            "recent_events": self.recent_events,
        }


_SESSIONS: dict[str, LiveIngestSession] = {}


def get_or_create_ingest_session(dataset_id: str) -> LiveIngestSession:
    if dataset_id in _SESSIONS:
        return _SESSIONS[dataset_id]
    df, info = load_dataset(dataset_id)
    ref_end = min(len(df) // 2, info.default_ref_chunks * info.default_chunk_size)
    ref_df = df.iloc[: max(100, ref_end)].copy()
    model = _train_model(ref_df, info.feature_cols, info.task_type, n_estimators=30, seed=42)
    sess = LiveIngestSession(
        dataset_id=dataset_id,
        feature_cols=info.feature_cols,
        task_type=info.task_type,
        ref_df=ref_df,
        model=model,
    )
    _SESSIONS[dataset_id] = sess
    return sess


def reset_ingest_session(dataset_id: str) -> dict[str, Any]:
    _SESSIONS.pop(dataset_id, None)
    return get_or_create_ingest_session(dataset_id).get_status()
