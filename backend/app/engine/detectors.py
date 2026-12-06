"""Statistical drift detectors: KS-test (with ECDF D-max), JS distance, Wasserstein, PSI, and PCA."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, gaussian_kde, ks_2samp, pearsonr, spearmanr, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Calculate Population Stability Index using reference quantile bin edges."""
    if np.std(ref) == 0 and np.std(cur) == 0:
        return 0.0 if np.allclose(ref[0], cur[0]) else 10.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 2:
        edges = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()) + 1e-9, bins + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(1, len(ref)), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(1, len(cur)), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _compute_js_distance(ref: np.ndarray, cur: np.ndarray, bins: int = 24) -> float:
    """Compute symmetric Jensen-Shannon distance in [0, 1] (base 2)."""
    lo = float(min(ref.min(), cur.min()))
    hi = float(max(ref.max(), cur.max()))
    if np.isclose(lo, hi):
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    p, _ = np.histogram(ref, bins=edges)
    q, _ = np.histogram(cur, bins=edges)
    p = p.astype(float) + 1e-9
    q = q.astype(float) + 1e-9
    p /= p.sum()
    q /= q.sum()
    dist = float(jensenshannon(p, q, base=2.0))
    return 0.0 if np.isnan(dist) else dist


def _compute_ecdf_with_dmax(
    ref: np.ndarray,
    cur: np.ndarray,
    n_points: int = 80,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Compute aligned ECDF curves and exact KS D-max location for visualization."""
    ref_s = np.sort(ref)
    cur_s = np.sort(cur)
    all_x = np.unique(np.concatenate([ref_s, cur_s]))

    ref_cdf_all = np.searchsorted(ref_s, all_x, side="right") / len(ref_s)
    cur_cdf_all = np.searchsorted(cur_s, all_x, side="right") / len(cur_s)
    diffs = np.abs(ref_cdf_all - cur_cdf_all)
    max_idx = int(np.argmax(diffs))

    d_max_info = {
        "x": round(float(all_x[max_idx]), 6),
        "ref_cdf": round(float(ref_cdf_all[max_idx]), 5),
        "cur_cdf": round(float(cur_cdf_all[max_idx]), 5),
        "d_stat": round(float(diffs[max_idx]), 5),
    }

    if len(all_x) > n_points:
        sample_idx = np.unique(np.linspace(0, len(all_x) - 1, n_points, dtype=int))
        # Always include exact max_idx so the D-max gap aligns cleanly with the plotted curve
        sample_idx = np.unique(np.append(sample_idx, max_idx))
    else:
        sample_idx = np.arange(len(all_x))

    ecdf_points = [
        {
            "x": round(float(all_x[i]), 6),
            "ref_cdf": round(float(ref_cdf_all[i]), 5),
            "cur_cdf": round(float(cur_cdf_all[i]), 5),
        }
        for i in sample_idx
    ]
    return ecdf_points, d_max_info


def _safe_kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate KDE safely, falling back to a sharp impulse if variance is zero."""
    if len(values) < 2 or np.std(values) < 1e-12:
        center = float(values[0]) if len(values) else 0.0
        nearest = int(np.argmin(np.abs(grid - center)))
        out = np.zeros_like(grid, dtype=float)
        out[nearest] = 1.0
        return out
    try:
        kde = gaussian_kde(values)
        return np.maximum(0.0, kde(grid))
    except Exception:
        hist, edges = np.histogram(values, bins=len(grid), range=(grid[0], grid[-1]), density=True)
        return hist


def _compute_kde_overlay(ref: np.ndarray, cur: np.ndarray, n_points: int = 80) -> list[dict[str, float]]:
    """Build smooth density comparison curves for Reference vs. Current."""
    lo = float(min(ref.min(), cur.min()))
    hi = float(max(ref.max(), cur.max()))
    if np.isclose(lo, hi):
        lo -= 0.5
        hi += 0.5
    pad = (hi - lo) * 0.05
    grid = np.linspace(lo - pad, hi + pad, n_points)
    ref_d = _safe_kde(ref, grid)
    cur_d = _safe_kde(cur, grid)
    return [
        {
            "x": round(float(x), 6),
            "ref_density": round(float(rd), 5),
            "cur_density": round(float(cd), 5),
        }
        for x, rd, cd in zip(grid, ref_d, cur_d)
    ]


def _classify_severity(ks_stat: float, p_value: float, alpha: float) -> str:
    if p_value >= alpha:
        return "none"
    if ks_stat >= 0.30:
        return "high"
    if ks_stat >= 0.15:
        return "moderate"
    return "low"


def compute_univariate_drift(
    ref_series: pd.Series | np.ndarray,
    cur_series: pd.Series | np.ndarray,
    feature_name: str,
    alpha: float = 0.05,
    include_curves: bool = True,
) -> dict[str, Any]:
    """Run corrected 2-sample KS test (p_value < alpha) plus JS, Wasserstein, PSI, and Data Quality checks."""
    ref = np.asarray(ref_series, dtype=float)
    cur = np.asarray(cur_series, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    ref_std = float(np.std(ref))
    cur_std = float(np.std(cur))
    ref_const = ref_std < 1e-12
    cur_const = cur_std < 1e-12

    ks_res = ks_2samp(ref, cur)
    ks_stat = float(ks_res.statistic)
    p_value = float(ks_res.pvalue)
    drift_detected = bool(p_value < alpha)

    js_dist = _compute_js_distance(ref, cur)
    w_raw = float(wasserstein_distance(ref, cur))
    scale = max(ref_std, cur_std, 1e-9)
    w_norm = float(w_raw / scale)
    psi = _compute_psi(ref, cur)

    quality_flag = None
    if ref_const and cur_const:
        quality_flag = "both_constant"
    elif ref_const:
        quality_flag = "constant_reference"
    elif cur_const:
        quality_flag = "constant_current"

    payload: dict[str, Any] = {
        "feature": feature_name,
        "drift_detected": drift_detected,
        "severity": _classify_severity(ks_stat, p_value, alpha),
        "ks_statistic": round(ks_stat, 5),
        "p_value": float(f"{p_value:.3e}") if p_value > 0 else 0.0,
        "alpha": alpha,
        "js_distance": round(js_dist, 5),
        "wasserstein_norm": round(w_norm, 5),
        "psi": round(psi, 5),
        "quality_flag": quality_flag,
        "ref_stats": {
            "count": int(len(ref)),
            "mean": round(float(np.mean(ref)), 5),
            "std": round(ref_std, 5),
            "median": round(float(np.median(ref)), 5),
        },
        "cur_stats": {
            "count": int(len(cur)),
            "mean": round(float(np.mean(cur)), 5),
            "std": round(cur_std, 5),
            "median": round(float(np.median(cur)), 5),
        },
    }

    if include_curves:
        ecdf_points, d_max = _compute_ecdf_with_dmax(ref, cur)
        payload["kde_points"] = _compute_kde_overlay(ref, cur)
        payload["ecdf_points"] = ecdf_points
        payload["d_max"] = d_max

    return payload


def compute_categorical_drift(
    ref_series: pd.Series | np.ndarray,
    cur_series: pd.Series | np.ndarray,
    feature_name: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run Chi-Square contingency test and Total Variation Distance (TVD) on categorical features."""
    ref_s = pd.Series(ref_series).dropna().astype(str)
    cur_s = pd.Series(cur_series).dropna().astype(str)
    categories = sorted(set(ref_s.unique()).union(set(cur_s.unique())))

    ref_counts = ref_s.value_counts()
    cur_counts = cur_s.value_counts()
    ref_vec = np.array([int(ref_counts.get(cat, 0)) for cat in categories], dtype=float)
    cur_vec = np.array([int(cur_counts.get(cat, 0)) for cat in categories], dtype=float)

    ref_pct = ref_vec / max(1.0, ref_vec.sum())
    cur_pct = cur_vec / max(1.0, cur_vec.sum())
    tvd = float(0.5 * np.sum(np.abs(ref_pct - cur_pct)))

    if len(categories) < 2 or np.all(ref_vec == 0) or np.all(cur_vec == 0):
        chi2_stat, p_val = 0.0, 1.0
    else:
        table = np.vstack([ref_vec, cur_vec])
        # Remove columns that are zero in both to satisfy chi2_contingency
        nonzero = np.sum(table, axis=0) > 0
        table = table[:, nonzero]
        if table.shape[1] < 2:
            chi2_stat, p_val = 0.0, 1.0
        else:
            chi2_stat, p_val, _, _ = chi2_contingency(table)

    return {
        "feature": feature_name,
        "drift_detected": bool(p_val < alpha),
        "chi2_statistic": round(float(chi2_stat), 4),
        "p_value": float(f"{p_val:.3e}") if p_val > 0 else 0.0,
        "tvd": round(tvd, 5),
        "alpha": alpha,
        "categories": [
            {
                "category": str(cat),
                "ref_pct": round(float(rp), 4),
                "cur_pct": round(float(cp), 4),
            }
            for cat, rp, cp in zip(categories, ref_pct, cur_pct)
        ],
    }


def compute_batch_feature_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    feature_cols: list[str],
    alpha: float = 0.05,
    include_curves: bool = True,
    categorical_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Compare numeric (and optional categorical) features between two windows."""
    results = [
        compute_univariate_drift(
            ref_df[col],
            cur_df[col],
            feature_name=col,
            alpha=alpha,
            include_curves=include_curves,
        )
        for col in feature_cols
    ]
    results.sort(key=lambda r: r["ks_statistic"], reverse=True)
    drifted_count = sum(1 for r in results if r["drift_detected"])

    cat_results = [
        compute_categorical_drift(ref_df[col], cur_df[col], feature_name=col, alpha=alpha)
        for col in (categorical_cols or [])
        if col in ref_df.columns and col in cur_df.columns
    ]

    return {
        "alpha": alpha,
        "total_features": len(feature_cols),
        "drifted_features": drifted_count,
        "mean_ks": round(float(np.mean([r["ks_statistic"] for r in results])), 5) if results else 0.0,
        "mean_js": round(float(np.mean([r["js_distance"] for r in results])), 5) if results else 0.0,
        "features": results,
        "categorical_features": cat_results,
    }


def compute_root_cause_attribution(
    chunks: list[dict[str, Any]],
    feature_cols: list[str],
    task_type: str = "classification",
) -> list[dict[str, Any]]:
    """Rank features by how strongly their KS drift correlates with static model degradation."""
    if len(chunks) < 3:
        return []

    if task_type == "regression":
        error_series = np.array([c["static"].get("rmse", 0.0) for c in chunks], dtype=float)
    else:
        error_series = np.array([1.0 - c["static"].get("accuracy", 0.0) for c in chunks], dtype=float)

    attributions = []
    for feat in feature_cols:
        ks_series = np.array([c["drift"]["feature_ks"].get(feat, 0.0) for c in chunks], dtype=float)
        if np.std(ks_series) < 1e-9 or np.std(error_series) < 1e-9:
            pearson_r, spearman_r = 0.0, 0.0
        else:
            pr, _ = pearsonr(ks_series, error_series)
            sr, _ = spearmanr(ks_series, error_series)
            pearson_r = 0.0 if np.isnan(pr) else float(pr)
            spearman_r = 0.0 if np.isnan(sr) else float(sr)

        mean_ks = float(np.mean(ks_series))
        max_ks = float(np.max(ks_series))
        # Combined attribution score prioritizes positive correlation with error * drift magnitude
        impact_score = max(0.0, pearson_r) * (0.5 + max_ks)
        attributions.append(
            {
                "feature": feat,
                "pearson_r": round(pearson_r, 4),
                "spearman_r": round(spearman_r, 4),
                "mean_ks": round(mean_ks, 4),
                "max_ks": round(max_ks, 4),
                "impact_score": round(impact_score, 4),
            }
        )

    attributions.sort(key=lambda x: x["impact_score"], reverse=True)
    return attributions


class MultivariatePCADrift:
    """Detect multivariate correlation shifts via PCA reconstruction error (MSE)."""

    def __init__(self, explained_variance: float = 0.90) -> None:
        self.explained_variance = explained_variance
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.baseline_mean: float = 0.0
        self.baseline_std: float = 1e-6
        self.threshold: float = 0.0
        self.active_cols: list[str] = []

    def fit(self, ref_df: pd.DataFrame, feature_cols: list[str]) -> "MultivariatePCADrift":
        # Exclude zero-variance columns in reference so PCA stays well-conditioned
        self.active_cols = [c for c in feature_cols if float(ref_df[c].std()) > 1e-9]
        if len(self.active_cols) < 2:
            self.active_cols = list(feature_cols)

        x_scaled = self.scaler.fit_transform(ref_df[self.active_cols].to_numpy(dtype=float))
        n_features = x_scaled.shape[1]
        if n_features <= 1:
            self.pca = PCA(n_components=1)
        else:
            probe = PCA(n_components=self.explained_variance, svd_solver="full").fit(x_scaled)
            n_comp = max(1, min(probe.n_components_, n_features - 1))
            self.pca = PCA(n_components=n_comp)

        self.pca.fit(x_scaled)
        ref_errors = self._reconstruction_errors(x_scaled)
        self.baseline_mean = float(np.mean(ref_errors))
        self.baseline_std = max(1e-6, float(np.std(ref_errors)))
        self.threshold = self.baseline_mean + 3.0 * (self.baseline_std / np.sqrt(max(1, min(500, len(ref_errors)))))
        return self

    def _reconstruction_errors(self, x_scaled: np.ndarray) -> np.ndarray:
        assert self.pca is not None
        z = self.pca.transform(x_scaled)
        x_hat = self.pca.inverse_transform(z)
        return np.mean((x_scaled - x_hat) ** 2, axis=1)

    def score_chunk(self, chunk_df: pd.DataFrame) -> dict[str, Any]:
        """Score reconstruction MSE on an analysis chunk against the reference threshold."""
        if self.pca is None:
            raise RuntimeError("MultivariatePCADrift must be fitted before scoring")
        x_scaled = self.scaler.transform(chunk_df[self.active_cols].to_numpy(dtype=float))
        errors = self._reconstruction_errors(x_scaled)
        chunk_mse = float(np.mean(errors))
        # Clip extreme spikes caused by newly-varying constant cols while flagging drift clearly
        ratio = chunk_mse / max(self.baseline_mean, 1e-6)
        return {
            "reconstruction_mse": round(chunk_mse, 5),
            "baseline_mse": round(self.baseline_mean, 5),
            "threshold": round(self.threshold, 5),
            "drift_ratio": round(ratio, 3),
            "drift_detected": bool(chunk_mse > self.threshold),
        }
