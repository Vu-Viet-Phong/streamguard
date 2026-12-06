"""Pydantic request schemas for StreamGuard REST endpoints."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class FeatureDriftRequest(BaseModel):
    dataset_id: str
    ref_phase: Optional[str] = None
    cur_phase: Optional[str] = None
    ref_start: Optional[int] = None
    ref_end: Optional[int] = None
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None
    alpha: float = Field(default=0.05, gt=0.0001, lt=0.5)


class ModelRaceRequest(BaseModel):
    dataset_id: str
    chunk_size: Optional[int] = Field(default=None, ge=50, le=5000)
    ref_chunks: Optional[int] = Field(default=None, ge=2, le=50)
    alpha: float = Field(default=0.05, gt=0.0001, lt=0.5)
    ks_trigger_threshold: float = Field(default=0.18, ge=0.05, le=0.9)
    retrain_window_chunks: int = Field(default=4, ge=1, le=20)
    adwin_delta: float = Field(default=0.002, gt=0.00001, lt=0.2)
