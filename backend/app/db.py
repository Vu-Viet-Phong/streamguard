"""SQLite persistence for StreamGuard runs, Model Registry versions, and Webhook alerts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import declarative_base, sessionmaker

DB_PATH = Path(__file__).resolve().parents[1] / "streamguard.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class ExperimentRun(Base):
    """Persisted Model Race & drift audit execution."""

    __tablename__ = "experiment_runs"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(String(128), index=True, nullable=False)
    dataset_name = Column(String(256), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)
    config_json = Column(Text, nullable=False)
    summary_json = Column(Text, nullable=False)
    payload_json = Column(Text, nullable=False)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "created_at": self.created_at.isoformat(),
            "config": json.loads(self.config_json),
            "summary": json.loads(self.summary_json),
        }

    def to_full_dict(self) -> dict[str, Any]:
        data = json.loads(self.payload_json)
        data["id"] = self.id
        data["created_at"] = self.created_at.isoformat()
        return data


class ModelVersion(Base):
    """Model Registry tracking Champion, Promoted Challenger, and Rejected versions."""

    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, index=True, nullable=True)
    dataset_id = Column(String(128), index=True, nullable=False)
    version_tag = Column(String(64), nullable=False)
    status = Column(String(32), nullable=False)  # champion | promoted | rejected | archived
    chunk_idx = Column(Integer, nullable=False, default=0)
    metric_name = Column(String(32), nullable=False)
    champion_score = Column(Float, nullable=False)
    challenger_score = Column(Float, nullable=True)
    trigger_reason = Column(String(256), nullable=False)
    importances_json = Column(Text, nullable=False, default="{}")
    is_active = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "version_tag": self.version_tag,
            "status": self.status,
            "chunk_idx": self.chunk_idx,
            "metric_name": self.metric_name,
            "champion_score": self.champion_score,
            "challenger_score": self.challenger_score,
            "trigger_reason": self.trigger_reason,
            "importances": json.loads(self.importances_json),
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat(),
        }


class AlertConfig(Base):
    """Webhook configuration for automated drift alerts."""

    __tablename__ = "alert_configs"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(128), nullable=False)
    channel = Column(String(32), nullable=False)  # discord | slack | generic
    webhook_url = Column(String(512), nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "channel": self.channel,
            "webhook_url": self.webhook_url,
            "enabled": self.enabled,
            "created_at": self.created_at.isoformat(),
        }


class AlertDeliveryLog(Base):
    """Audit trail of webhook notifications."""

    __tablename__ = "alert_delivery_logs"

    id = Column(Integer, primary_key=True, index=True)
    config_name = Column(String(128), nullable=False)
    channel = Column(String(32), nullable=False)
    dataset_id = Column(String(128), nullable=False)
    title = Column(String(256), nullable=False)
    message = Column(Text, nullable=False)
    status = Column(String(32), nullable=False)  # sent | failed | simulated
    http_code = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "config_name": self.config_name,
            "channel": self.channel,
            "dataset_id": self.dataset_id,
            "title": self.title,
            "message": self.message,
            "status": self.status,
            "http_code": self.http_code,
            "created_at": self.created_at.isoformat(),
        }


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def save_experiment_run(result: dict[str, Any]) -> dict[str, Any]:
    init_db()
    with SessionLocal() as db:
        row = ExperimentRun(
            dataset_id=result["dataset_id"],
            dataset_name=result["dataset_name"],
            config_json=json.dumps(result["config"]),
            summary_json=json.dumps(result["summary"]),
            payload_json=json.dumps(result),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        full = row.to_full_dict()

        # Sync Champion & Challenger events to Model Registry
        _sync_model_versions_from_run(db, full)
        return full


def _sync_model_versions_from_run(db: Any, run: dict[str, Any]) -> None:
    ds_id = run["dataset_id"]
    run_id = run["id"]
    task_type = run.get("task_type", "classification")
    metric_name = "RMSE" if task_type == "regression" else "Accuracy"

    # Deactivate previous versions for this dataset
    db.query(ModelVersion).filter(ModelVersion.dataset_id == ds_id).update({"is_active": False})

    chunks = run.get("chunks", [])
    first_chunk = chunks[0] if chunks else {}
    init_score = (
        first_chunk.get("adaptive", {}).get("rmse" if task_type == "regression" else "accuracy", 0.0)
        if first_chunk
        else 0.0
    )
    ref_imp = run.get("importances", {}).get("reference", {})

    v1 = ModelVersion(
        run_id=run_id,
        dataset_id=ds_id,
        version_tag="v1",
        status="champion",
        chunk_idx=0,
        metric_name=metric_name,
        champion_score=float(init_score),
        challenger_score=None,
        trigger_reason="Initial Reference Training",
        importances_json=json.dumps(ref_imp),
        is_active=len(run.get("challenger_events", [])) == 0,
    )
    db.add(v1)

    active_candidate = v1
    for ce in run.get("challenger_events", []):
        is_prom = ce["decision"] == "promoted"
        mv = ModelVersion(
            run_id=run_id,
            dataset_id=ds_id,
            version_tag=ce["version"],
            status="promoted" if is_prom else "rejected",
            chunk_idx=ce["chunk_idx"],
            metric_name=ce["metric"],
            champion_score=float(ce["champion_score"]),
            challenger_score=float(ce["challenger_score"]),
            trigger_reason=ce["trigger_reason"],
            importances_json=json.dumps(ce.get("importances", {})),
            is_active=False,
        )
        db.add(mv)
        if is_prom:
            active_candidate = mv

    active_candidate.is_active = True
    db.commit()


def list_experiment_runs(limit: int = 30) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        rows = db.query(ExperimentRun).order_by(desc(ExperimentRun.id)).limit(limit).all()
        return [r.to_summary_dict() for r in rows]


def get_experiment_run(run_id: int) -> Optional[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        row = db.query(ExperimentRun).filter(ExperimentRun.id == run_id).first()
        return row.to_full_dict() if row else None


def delete_experiment_run(run_id: int) -> bool:
    init_db()
    with SessionLocal() as db:
        row = db.query(ExperimentRun).filter(ExperimentRun.id == run_id).first()
        if not row:
            return False
        db.query(ModelVersion).filter(ModelVersion.run_id == run_id).delete()
        db.delete(row)
        db.commit()
        return True


def list_model_versions(dataset_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        q = db.query(ModelVersion)
        if dataset_id:
            q = q.filter(ModelVersion.dataset_id == dataset_id)
        rows = q.order_by(desc(ModelVersion.id)).limit(limit).all()
        return [r.to_dict() for r in rows]


def rollback_model_version(version_id: int) -> Optional[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        target = db.query(ModelVersion).filter(ModelVersion.id == version_id).first()
        if not target:
            return None
        db.query(ModelVersion).filter(ModelVersion.dataset_id == target.dataset_id).update(
            {"is_active": False}
        )
        target.is_active = True
        if target.status == "rejected":
            target.status = "promoted"
        db.commit()
        db.refresh(target)
        return target.to_dict()


def list_alert_configs() -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        rows = db.query(AlertConfig).order_by(desc(AlertConfig.id)).all()
        return [r.to_dict() for r in rows]


def create_alert_config(name: str, channel: str, webhook_url: str, enabled: bool = True) -> dict[str, Any]:
    init_db()
    with SessionLocal() as db:
        row = AlertConfig(name=name, channel=channel, webhook_url=webhook_url, enabled=enabled)
        db.add(row)
        db.commit()
        db.refresh(row)
        return row.to_dict()


def delete_alert_config(config_id: int) -> bool:
    init_db()
    with SessionLocal() as db:
        row = db.query(AlertConfig).filter(AlertConfig.id == config_id).first()
        if not row:
            return False
        db.delete(row)
        db.commit()
        return True


def record_alert_delivery(
    config_name: str,
    channel: str,
    dataset_id: str,
    title: str,
    message: str,
    status: str,
    http_code: Optional[int] = None,
) -> dict[str, Any]:
    init_db()
    with SessionLocal() as db:
        row = AlertDeliveryLog(
            config_name=config_name,
            channel=channel,
            dataset_id=dataset_id,
            title=title,
            message=message,
            status=status,
            http_code=http_code,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return row.to_dict()


def list_alert_logs(limit: int = 30) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        rows = db.query(AlertDeliveryLog).order_by(desc(AlertDeliveryLog.id)).limit(limit).all()
        return [r.to_dict() for r in rows]
