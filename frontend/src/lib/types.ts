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
  categorical_cols?: string[];
  task_type?: "classification" | "regression";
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
    task_type?: string;
    positive_label: string;
    positive_count: number;
    negative_count: number;
    positive_rate: number;
    target_std?: number;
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

export interface CategoricalDriftDetail {
  feature: string;
  drift_detected: boolean;
  chi2_statistic: number;
  p_value: number;
  tvd: number;
  alpha: number;
  categories: Array<{ category: string; ref_pct: number; cur_pct: number }>;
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
  categorical_features?: CategoricalDriftDetail[];
}

export interface ChallengerEvent {
  chunk_idx: number;
  decision: "promoted" | "rejected";
  version: string;
  metric: string;
  champion_score: number;
  challenger_score: number;
  trigger_reason: string;
  importances?: Record<string, number>;
}

export interface RootCauseItem {
  feature: string;
  pearson_r: number;
  spearman_r: number;
  mean_ks: number;
  max_ks: number;
  impact_score: number;
}

export interface StreamChunk {
  chunk_idx: number;
  total_chunks: number;
  start_row: number;
  end_row: number;
  chunk_size: number;
  task_type?: "classification" | "regression";
  static: {
    accuracy?: number;
    f1?: number;
    log_loss?: number;
    estimated_accuracy?: number;
    cumulative_accuracy?: number;
    rmse?: number;
    mae?: number;
    r2?: number;
    cumulative_rmse?: number;
    cumulative_mae?: number;
  };
  adaptive: {
    accuracy?: number;
    f1?: number;
    log_loss?: number;
    cumulative_accuracy?: number;
    rmse?: number;
    mae?: number;
    r2?: number;
    cumulative_rmse?: number;
    cumulative_mae?: number;
  };
  online: {
    accuracy?: number;
    f1?: number;
    log_loss?: number;
    cumulative_accuracy?: number;
    rmse?: number;
    mae?: number;
    r2?: number;
    cumulative_rmse?: number;
    cumulative_mae?: number;
  };
  drift: {
    mean_ks: number;
    mean_js: number;
    drifted_features_count: number;
    feature_ks: Record<string, number>;
    feature_pvalues: Record<string, number>;
    categorical_tvd?: Record<string, number>;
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
    challenger_event?: ChallengerEvent | null;
  };
  totals: {
    samples_processed: number;
    drift_alerts: number;
    retrains: number;
    active_version?: string;
    challengers_promoted?: number;
    challengers_rejected?: number;
  };
  importances?: {
    reference: Record<string, number>;
    active: Record<string, number>;
  };
}

export interface RaceSummary {
  task_type?: "classification" | "regression";
  total_chunks: number;
  samples_evaluated: number;
  static_accuracy: number;
  adaptive_accuracy: number;
  online_accuracy: number;
  accuracy_gain_adaptive: number;
  accuracy_gain_online: number;
  static_rmse?: number;
  adaptive_rmse?: number;
  online_rmse?: number;
  rmse_reduction_adaptive?: number;
  rmse_reduction_online?: number;
  drift_alerts: number;
  retrains: number;
  active_version?: string;
  challengers_promoted?: number;
  challengers_rejected?: number;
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
  config: Record<string, number | boolean>;
  summary: RaceSummary;
}

export interface ExperimentRunFull extends ExperimentRunSummary {
  task_type?: "classification" | "regression";
  feature_cols: string[];
  categorical_cols?: string[];
  drift_annotations: DriftAnnotation[];
  drift_events: DriftEvent[];
  challenger_events?: ChallengerEvent[];
  root_cause?: RootCauseItem[];
  importances?: {
    reference: Record<string, number>;
    active: Record<string, number>;
  };
  chunks: StreamChunk[];
}

export interface EmbeddingPreset {
  id: string;
  name: string;
  description: string;
  reference_texts: string[];
  current_texts: string[];
}

export interface EmbeddingDriftResult {
  drift_detected: boolean;
  alpha: number;
  mmd_squared: number;
  p_value: number;
  cosine_distance: number;
  cosine_similarity: number;
  ref_count: number;
  cur_count: number;
  embedding_dim: number;
  ref_points: Array<{ x: number; y: number; text: string }>;
  cur_points: Array<{ x: number; y: number; text: string }>;
  emerging_terms: Array<{ term: string; delta: number }>;
  declining_terms: Array<{ term: string; delta: number }>;
}

export interface ModelVersionItem {
  id: number;
  run_id: number | null;
  dataset_id: string;
  version_tag: string;
  status: string;
  chunk_idx: number;
  metric_name: string;
  champion_score: number;
  challenger_score: number | null;
  trigger_reason: string;
  importances: Record<string, number>;
  is_active: boolean;
  created_at: string;
}

export interface AlertConfigItem {
  id: number;
  name: string;
  channel: string;
  webhook_url: string;
  enabled: boolean;
  created_at: string;
}

export interface AlertDeliveryItem {
  id: number;
  config_name: string;
  channel: string;
  dataset_id: string;
  title: string;
  message: string;
  status: string;
  http_code: number | null;
  created_at: string;
}

export interface IngestStatus {
  dataset_id: string;
  task_type: string;
  feature_cols: string[];
  total_ingested: number;
  buffer_size: number;
  micro_batch_size: number;
  batches_evaluated: number;
  drift_alerts: number;
  live_accuracy: number | null;
  recent_events: Array<{
    batch_idx: number;
    reason: string;
    mean_ks: number;
    drifted_features: number;
  }>;
}
