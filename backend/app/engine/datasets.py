"""Dataset registry, loading, phase segmentation, and Data Quality / EDA auditing."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"


@dataclass
class PhaseSpec:
    """Named chronological phase within a dataset."""

    id: str
    label: str
    start_idx: int
    end_idx: int
    note: str = ""


@dataclass
class DatasetInfo:
    """Metadata describing a registered streaming dataset."""

    id: str
    name: str
    domain: str
    description: str
    file_path: str
    target_col: str
    positive_label: str
    feature_cols: list[str]
    categorical_cols: list[str] = field(default_factory=list)
    task_type: str = "classification"
    order_col: str | None = None
    default_chunk_size: int = 500
    default_ref_chunks: int = 6
    drift_annotations: list[dict[str, Any]] = field(default_factory=list)
    is_custom: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BUILTIN_DATASETS: dict[str, DatasetInfo] = {
    "elec2": DatasetInfo(
        id="elec2",
        name="Australian Electricity Market (ELEC2)",
        domain="Energy & Smart Grid",
        description=(
            "Real-world half-hourly electricity market stream (NSW & Victoria, 1996–1998). "
            "Includes seasonal market dynamics and a known Phase-1 imputed constant-value artifact in Victoria columns."
        ),
        file_path=str(DATA_DIR / "electricity-normalized.csv"),
        target_col="class",
        positive_label="UP",
        feature_cols=[
            "period",
            "nswprice",
            "nswdemand",
            "vicprice",
            "vicdemand",
            "transfer",
        ],
        categorical_cols=["day"],
        task_type="classification",
        order_col="date",
        default_chunk_size=600,
        default_ref_chunks=8,
        drift_annotations=[
            {
                "row_idx": 11472,
                "type": "data_quality_transition",
                "label": "Phase 2 Start (Victoria sensors online)",
            },
            {
                "row_idx": 29040,
                "type": "covariate_shift",
                "label": "Phase 3 Start (Late 1998 regime)",
            },
        ],
    ),
    "fintech_credit": DatasetInfo(
        id="fintech_credit",
        name="FinTech Credit Risk Stream",
        domain="Finance & Credit Scoring",
        description=(
            "Loan-approval stream across 3 macroeconomic policy regimes featuring an abrupt "
            "sudden concept drift (row 8,000), a gradual policy shift (row 16,000), and loan-size inflation."
        ),
        file_path=str(DATA_DIR / "fintech_credit_drift.csv"),
        target_col="approved",
        positive_label="1",
        feature_cols=[
            "salary",
            "commission",
            "age",
            "elevel",
            "hvalue",
            "hyears",
            "loan",
        ],
        categorical_cols=["elevel"],
        task_type="classification",
        order_col="step",
        default_chunk_size=500,
        default_ref_chunks=6,
        drift_annotations=[
            {
                "row_idx": 8000,
                "type": "sudden_concept_drift",
                "label": "Sudden Policy Regime Shift",
            },
            {
                "row_idx": 16000,
                "type": "gradual_concept_drift",
                "label": "Gradual Drift + Loan Inflation",
            },
        ],
    ),
    "iot_sensor": DatasetInfo(
        id="iot_sensor",
        name="Industrial IoT Predictive Maintenance",
        domain="Manufacturing & IoT",
        description=(
            "Continuous sensor telemetry stream (vibration, temperature, pressure, RPM, voltage, acoustics) "
            "combining incremental RBF concept drift with sudden sensor calibration shifts."
        ),
        file_path=str(DATA_DIR / "iot_sensor_drift.csv"),
        target_col="fault",
        positive_label="1",
        feature_cols=[
            "vibration",
            "temperature",
            "pressure",
            "rpm_norm",
            "voltage",
            "acoustic_db",
        ],
        order_col="step",
        default_chunk_size=400,
        default_ref_chunks=6,
        drift_annotations=[
            {
                "row_idx": 9000,
                "type": "calibration_shift",
                "label": "Vibration Calibration Offset",
            },
            {
                "row_idx": 12000,
                "type": "covariate_shift",
                "label": "Thermal Drift (+25% Temp Scale)",
            },
        ],
    ),
    "elec2_regression": DatasetInfo(
        id="elec2_regression",
        name="Electricity Price Forecast (Regression)",
        domain="Energy Forecasting",
        description=(
            "Continuous regression benchmark forecasting NSW electricity spot price (nswprice) "
            "from demand, transfer, period, and day-of-week categorical shifts."
        ),
        file_path=str(DATA_DIR / "electricity-normalized.csv"),
        target_col="nswprice",
        positive_label="continuous",
        feature_cols=[
            "period",
            "nswdemand",
            "vicprice",
            "vicdemand",
            "transfer",
        ],
        categorical_cols=["day"],
        task_type="regression",
        order_col="date",
        default_chunk_size=600,
        default_ref_chunks=8,
        drift_annotations=[
            {
                "row_idx": 11472,
                "type": "data_quality_transition",
                "label": "Phase 2 Start (Victoria sensors online)",
            },
            {
                "row_idx": 29040,
                "type": "covariate_shift",
                "label": "Phase 3 Start (Late 1998 price regime)",
            },
        ],
    ),
}


def _load_custom_registry() -> dict[str, DatasetInfo]:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    reg_file = UPLOADS_DIR / "registry.json"
    if not reg_file.exists():
        return {}
    raw = json.loads(reg_file.read_text(encoding="utf-8"))
    out: dict[str, DatasetInfo] = {}
    for item in raw:
        info = DatasetInfo(**item)
        if Path(info.file_path).exists():
            out[info.id] = info
    return out


def _save_custom_registry(custom: dict[str, DatasetInfo]) -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    reg_file = UPLOADS_DIR / "registry.json"
    reg_file.write_text(
        json.dumps([info.to_dict() for info in custom.values()], indent=2),
        encoding="utf-8",
    )


def list_datasets() -> list[dict[str, Any]]:
    """Return metadata for all built-in and uploaded custom datasets."""
    all_ds = {**BUILTIN_DATASETS, **_load_custom_registry()}
    results = []
    for ds in all_ds.values():
        path = Path(ds.file_path)
        row_count = 0
        if path.exists():
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                row_count = max(0, sum(1 for _ in f) - 1)
        item = ds.to_dict()
        item["row_count"] = row_count
        item["phases"] = [asdict(p) for p in get_phase_specs(ds.id, row_count=row_count)]
        results.append(item)
    return results


def get_dataset_info(dataset_id: str) -> DatasetInfo:
    """Look up dataset metadata by id or raise KeyError."""
    all_ds = {**BUILTIN_DATASETS, **_load_custom_registry()}
    if dataset_id not in all_ds:
        raise KeyError(f"Unknown dataset '{dataset_id}'")
    return all_ds[dataset_id]


def register_uploaded_csv(
    name: str,
    csv_bytes: bytes,
    target_col: str,
    feature_cols: list[str],
    positive_label: str = "1",
    order_col: str | None = None,
    chunk_size: int = 300,
) -> DatasetInfo:
    """Validate and persist an uploaded CSV into the custom dataset registry."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "custom_stream"
    ds_id = f"custom_{slug}"
    custom = _load_custom_registry()
    suffix = 1
    while ds_id in custom or ds_id in BUILTIN_DATASETS:
        suffix += 1
        ds_id = f"custom_{slug}_{suffix}"

    dest = UPLOADS_DIR / f"{ds_id}.csv"
    dest.write_bytes(csv_bytes)

    df = pd.read_csv(dest)
    if target_col not in df.columns:
        dest.unlink(missing_ok=True)
        raise ValueError(f"Target column '{target_col}' not found in CSV")
    missing_feats = [c for c in feature_cols if c not in df.columns]
    if missing_feats:
        dest.unlink(missing_ok=True)
        raise ValueError(f"Feature columns not found: {missing_feats}")
    if len(df) < 100:
        dest.unlink(missing_ok=True)
        raise ValueError("Uploaded CSV must contain at least 100 rows for stream analysis")

    info = DatasetInfo(
        id=ds_id,
        name=name.strip() or ds_id,
        domain="Custom Upload",
        description=f"User-uploaded dataset ({len(df):,} rows, {len(feature_cols)} features).",
        file_path=str(dest),
        target_col=target_col,
        positive_label=str(positive_label),
        feature_cols=feature_cols,
        order_col=order_col if order_col and order_col in df.columns else None,
        default_chunk_size=max(50, min(chunk_size, max(50, len(df) // 10))),
        default_ref_chunks=4,
        drift_annotations=[],
        is_custom=True,
    )
    custom[ds_id] = info
    _save_custom_registry(custom)
    return info


def load_dataset(dataset_id: str) -> tuple[pd.DataFrame, DatasetInfo]:
    """Load dataset, coerce numeric features, and normalize binary target to 0/1 int."""
    info = get_dataset_info(dataset_id)
    df = pd.read_csv(info.file_path)

    if info.order_col and info.order_col in df.columns:
        df = df.sort_values(info.order_col, kind="mergesort").reset_index(drop=True)

    # Convert target by task type
    if info.task_type == "regression":
        df["_target"] = pd.to_numeric(df[info.target_col], errors="coerce").fillna(0.0).astype(float)
    else:
        raw_target = df[info.target_col].astype(str).str.strip()
        pos = str(info.positive_label).strip()
        df["_target"] = (raw_target == pos).astype(int)

    # Keep numeric features cleanly coerced and imputed if tiny missingness exists
    for col in info.feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(0.0 if pd.isna(median_val) else float(median_val))

    return df, info


def get_phase_specs(dataset_id: str, row_count: int | None = None) -> list[PhaseSpec]:
    """Return canonical phase intervals for inspecting drift across periods."""
    if dataset_id in ("elec2", "elec2_regression"):
        return [
            PhaseSpec(
                id="phase_1",
                label="Phase 1 (date < 0.4)",
                start_idx=0,
                end_idx=11472,
                note="Early 1996 period; Victoria price/demand imputed as global constants.",
            ),
            PhaseSpec(
                id="phase_2",
                label="Phase 2 (0.4 ≤ date ≤ 0.8)",
                start_idx=11472,
                end_idx=29040,
                note="Mid-series period; Victoria market features active.",
            ),
            PhaseSpec(
                id="phase_3",
                label="Phase 3 (date > 0.8)",
                start_idx=29040,
                end_idx=row_count or 45312,
                note="Late 1998 market regime.",
            ),
        ]
    if dataset_id == "fintech_credit":
        return [
            PhaseSpec("phase_1", "Regime 1: Baseline Policy", 0, 8000, "Initial credit scoring rules."),
            PhaseSpec("phase_2", "Regime 2: Sudden Policy Shift", 8000, 16000, "Sudden concept drift at row 8,000."),
            PhaseSpec("phase_3", "Regime 3: Gradual + Inflation", 16000, row_count or 24000, "Gradual drift + loan inflation."),
        ]
    if dataset_id == "iot_sensor":
        return [
            PhaseSpec("phase_1", "Phase 1: Nominal Operation", 0, 6000, "Initial turbine calibration."),
            PhaseSpec("phase_2", "Phase 2: Gradual Drift + Offset", 6000, 12000, "RBF drift + vibration offset at 9,000."),
            PhaseSpec("phase_3", "Phase 3: Thermal Shift", 12000, row_count or 18000, "25% temperature scale shift."),
        ]

    total = row_count or 300
    t1 = total // 3
    t2 = (2 * total) // 3
    return [
        PhaseSpec("phase_1", "Phase 1 (Early 1/3)", 0, t1, "Reference slice."),
        PhaseSpec("phase_2", "Phase 2 (Middle 1/3)", t1, t2, "Mid-stream slice."),
        PhaseSpec("phase_3", "Phase 3 (Late 1/3)", t2, total, "Late-stream slice."),
    ]


def compute_eda_summary(dataset_id: str) -> dict[str, Any]:
    """Compute EDA statistics, phase breakdown, and Data Quality warnings."""
    df, info = load_dataset(dataset_id)
    phases = get_phase_specs(dataset_id, row_count=len(df))

    feature_stats = []
    for col in info.feature_cols:
        s = df[col]
        feature_stats.append(
            {
                "feature": col,
                "mean": round(float(s.mean()), 5),
                "std": round(float(s.std()), 5),
                "min": round(float(s.min()), 5),
                "max": round(float(s.max()), 5),
                "median": round(float(s.median()), 5),
                "nunique": int(s.nunique()),
            }
        )

    # Data quality audit per phase (catches zero-variance / imputed blocks)
    quality_alerts: list[dict[str, Any]] = []
    phase_summaries = []
    for p in phases:
        sub = df.iloc[p.start_idx : p.end_idx]
        zero_var_cols = [c for c in info.feature_cols if sub[c].nunique() <= 1]
        for c in zero_var_cols:
            const_val = float(sub[c].iloc[0]) if len(sub) > 0 else 0.0
            quality_alerts.append(
                {
                    "severity": "warning",
                    "phase_id": p.id,
                    "phase_label": p.label,
                    "feature": c,
                    "issue": "zero_variance",
                    "message": (
                        f"Column '{c}' has constant value ({const_val:.6g}) across {len(sub):,} rows "
                        f"in {p.label}. Likely imputed/unrecorded sensor data."
                    ),
                }
            )
        phase_summaries.append(
            {
                **asdict(p),
                "row_count": int(len(sub)),
                "positive_rate": round(float(sub["_target"].mean()), 4) if len(sub) else 0.0,
                "zero_variance_features": zero_var_cols,
            }
        )

    # Downsampled target rate curve across 24 bins for overview sparkline
    bins = np.array_split(df.index.to_numpy(), min(24, max(1, len(df) // 50)))
    target_timeline = [
        {
            "bin": idx,
            "start_row": int(b[0]),
            "end_row": int(b[-1]),
            "positive_rate": round(float(df.loc[b, "_target"].mean()), 4),
        }
        for idx, b in enumerate(bins)
        if len(b) > 0
    ]

    preview_cols = ([info.order_col] if info.order_col else []) + info.feature_cols + [info.target_col]
    preview_rows = df[preview_cols].head(8).to_dict(orient="records")

    return {
        "dataset": {**info.to_dict(), "row_count": int(len(df))},
        "class_balance": {
            "task_type": info.task_type,
            "positive_label": info.positive_label,
            "positive_count": int(df["_target"].sum()) if info.task_type == "classification" else int(len(df)),
            "negative_count": int((1 - df["_target"]).sum()) if info.task_type == "classification" else 0,
            "positive_rate": round(float(df["_target"].mean()), 4),
            "target_std": round(float(df["_target"].std()), 4),
        },
        "feature_stats": feature_stats,
        "phases": phase_summaries,
        "quality_alerts": quality_alerts,
        "target_timeline": target_timeline,
        "preview": preview_rows,
    }
