"""Core ML, Concept Drift Detection, and Stream Simulation Engine."""
from .datasets import (
    DatasetInfo,
    compute_eda_summary,
    get_dataset_info,
    list_datasets,
    load_dataset,
    register_uploaded_csv,
)
from .detectors import (
    MultivariatePCADrift,
    compute_batch_feature_drift,
    compute_univariate_drift,
)
from .race import run_model_race, stream_model_race

__all__ = [
    "DatasetInfo",
    "MultivariatePCADrift",
    "compute_batch_feature_drift",
    "compute_eda_summary",
    "compute_univariate_drift",
    "get_dataset_info",
    "list_datasets",
    "load_dataset",
    "register_uploaded_csv",
    "run_model_race",
    "stream_model_race",
]
