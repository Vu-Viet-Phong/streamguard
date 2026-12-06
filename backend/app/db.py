"""SQLite persistence for StreamGuard experiment runs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import Session, declarative_base, sessionmaker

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
        return row.to_full_dict()


def list_experiment_runs(limit: int = 30) -> list[dict[str, Any]]:
    init_db()
    with SessionLocal() as db:
        rows = db.query(ExperimentRun).order_by(desc(ExperimentRun.id)).limit(limit).all()
        return [r.to_summary_dict() for r in rows]


def get_experiment_run(run_id: int) -> dict[str, Any] | None:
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
        db.delete(row)
        db.commit()
        return True
