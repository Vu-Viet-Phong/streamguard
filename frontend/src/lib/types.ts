export interface PhaseSpec {
  id: string;
  label: string;
  start_idx: number;
  end_idx: number;
  note: string;
  row_count?: number;
  positive_rate?: number;
  zero_variance_features?: string[];
}

export interface DriftAnnotation {
  row_idx: number;
  type: string;
  label: string;
}

export interface DatasetMeta {
  id: string;
  name: string;
  domain: string;
  description: string;
  target_col: string;
  positive_label: string;
  feature_cols: string[];
  order_col: string | null;
  default_chunk_size: number;
  default_ref_chunks: number;
  drift_annotations: DriftAnnotation[];
  is_custom: boolean;
  row_count: number;
  phases: PhaseSpec[];
}

export interface QualityAlert {
  severity: string;
  phase_id: string;
  phase_label: string;
  feature: string;
  issue: string;
  message: string;
}

export interface EdaSummary {
  dataset: DatasetMeta;
  class_balance: {
    positive_label: string;
    positive_count: number;
    negative_count: number;
    positive_rate: number;
  };
  feature_stats: Array<{
    feature: string;
    mean: number;
    std: number;
    min: number;
    max: number;
    median: number;
    nunique: number;
  }>;
  phases: PhaseSpec[];
  quality_alerts: QualityAlert[];
  target_timeline: Array<{
    bin: number;
    start_row: number;
    end_row: number;
    positive_rate: number;
  }>;
  preview: Array<Record<string, string | number>>;
}

export interface FeatureDriftDetail {
  feature: string;
  drift_detected: boolean;
  severity: "none" | "low" | "moderate" | "high";
  ks_statistic: number;
  p_value: number;
  alpha: number;
  js_distance: number;
  wasserstein_norm: number;
  psi: number;
  quality_flag: string | null;
  ref_stats: { count: number; mean: number; std: number; median: number };
  cur_stats: { count: number; mean: number; std: number; median: number };
  kde_points?: Array<{ x: number; ref_density: number; cur_density: number }>;
  ecdf_points?: Array<{ x: number; ref_cdf: number; cur_cdf: number }>;
  d_max?: { x: number; ref_cdf: number; cur_cdf: number; d_stat: number };
}

export interface FeatureDriftResponse {
  dataset_id: string;
  dataset_name: string;
  reference: { label: string; start_idx: number; end_idx: number; rows: number };
  current: { label: string; start_idx: number; end_idx: number; rows: number };
  multivariate_pca: {
    reconstruction_mse: number;
    baseline_mse: number;
    threshold: number;
    drift_ratio: number;
    drift_detected: boolean;
  };
  alpha: number;
  total_features: number;
  drifted_features: number;
  mean_ks: number;
  mean_js: number;
  features: FeatureDriftDetail[];
}

export interface StreamChunk {
  chunk_idx: number;
  total_chunks: number;
  start_row: number;
  end_row: number;
  chunk_size: number;
  static: {
    accuracy: number;
    f1: number;
    log_loss: number;
    estimated_accuracy: number;
    cumulative_accuracy: number;
  };
  adaptive: {
    accuracy: number;
    f1: number;
    log_loss: number;
    cumulative_accuracy: number;
  };
  online: {
    accuracy: number;
    f1: number;
    log_loss: number;
    cumulative_accuracy: number;
  };
  drift: {
    mean_ks: number;
    mean_js: number;
    drifted_features_count: number;
    feature_ks: Record<string, number>;
    feature_pvalues: Record<string, number>;
    quality_flags: Record<string, string>;
    pca: {
      reconstruction_mse: number;
      baseline_mse: number;
      threshold: number;
      drift_ratio: number;
      drift_detected: boolean;
    };
    adwin_triggered: boolean;
    covariate_triggered: boolean;
    retrained: boolean;
    alert_reason: string | null;
  };
  totals: {
    samples_processed: number;
    drift_alerts: number;
    retrains: number;
  };
}

export interface RaceSummary {
  total_chunks: number;
  samples_evaluated: number;
  static_accuracy: number;
  adaptive_accuracy: number;
  online_accuracy: number;
  accuracy_gain_adaptive: number;
  accuracy_gain_online: number;
  drift_alerts: number;
  retrains: number;
}

export interface DriftEvent {
  chunk_idx: number;
  start_row: number;
  end_row: number;
  reason: string;
  retrained: boolean;
  mean_ks: number;
  static_acc: number;
  adaptive_acc: number;
}

export interface ExperimentRunSummary {
  id: number;
  dataset_id: string;
  dataset_name: string;
  created_at: string;
  config: Record<string, number>;
  summary: RaceSummary;
}

export interface ExperimentRunFull extends ExperimentRunSummary {
  feature_cols: string[];
  drift_annotations: DriftAnnotation[];
  drift_events: DriftEvent[];
  chunks: StreamChunk[];
}
