import type {
  AlertConfigItem,
  AlertDeliveryItem,
  DatasetMeta,
  EdaSummary,
  EmbeddingDriftResult,
  EmbeddingPreset,
  ExperimentRunFull,
  ExperimentRunSummary,
  FeatureDriftResponse,
  IngestStatus,
  ModelVersionItem,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export const WS_BASE =
  process.env.NEXT_PUBLIC_WS_URL || API_BASE.replace(/^http/, "ws");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchDatasets(): Promise<DatasetMeta[]> {
  const data = await request<{ datasets: DatasetMeta[] }>("/api/datasets");
  return data.datasets;
}

export async function fetchEda(datasetId: string): Promise<EdaSummary> {
  return request<EdaSummary>(`/api/datasets/${datasetId}/eda`);
}

export async function fetchFeatureDrift(body: {
  dataset_id: string;
  ref_phase?: string;
  cur_phase?: string;
  alpha: number;
}): Promise<FeatureDriftResponse> {
  return request<FeatureDriftResponse>("/api/analysis/feature-drift", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function runBatchRace(body: {
  dataset_id: string;
  chunk_size?: number;
  ref_chunks?: number;
  alpha?: number;
  ks_trigger_threshold?: number;
  safe_champion_challenger?: boolean;
}): Promise<ExperimentRunFull> {
  return request<ExperimentRunFull>("/api/analysis/race", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function fetchRuns(): Promise<ExperimentRunSummary[]> {
  const data = await request<{ runs: ExperimentRunSummary[] }>("/api/runs");
  return data.runs;
}

export async function fetchRunById(runId: number): Promise<ExperimentRunFull> {
  return request<ExperimentRunFull>(`/api/runs/${runId}`);
}

export async function deleteRunById(runId: number): Promise<void> {
  await request<{ deleted: boolean }>(`/api/runs/${runId}`, {
    method: "DELETE",
  });
}

export async function fetchEmbeddingPresets(): Promise<EmbeddingPreset[]> {
  const data = await request<{ presets: EmbeddingPreset[] }>("/api/embeddings/presets");
  return data.presets;
}

export async function analyzeEmbeddingDrift(body: {
  reference_texts: string[];
  current_texts: string[];
  alpha: number;
}): Promise<EmbeddingDriftResult> {
  return request<EmbeddingDriftResult>("/api/embeddings/drift", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function fetchModelVersions(datasetId?: string): Promise<ModelVersionItem[]> {
  const qs = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : "";
  const data = await request<{ versions: ModelVersionItem[] }>(`/api/models${qs}`);
  return data.versions;
}

export async function rollbackModelVersion(versionId: number): Promise<ModelVersionItem> {
  const data = await request<{ version: ModelVersionItem }>(
    `/api/models/${versionId}/rollback`,
    { method: "POST" }
  );
  return data.version;
}

export async function fetchAlerts(): Promise<{
  configs: AlertConfigItem[];
  logs: AlertDeliveryItem[];
}> {
  return request("/api/alerts/configs");
}

export async function createAlert(body: {
  name: string;
  channel: string;
  webhook_url: string;
}): Promise<{ config: AlertConfigItem }> {
  return request("/api/alerts/configs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function deleteAlert(configId: number): Promise<void> {
  await request(`/api/alerts/configs/${configId}`, { method: "DELETE" });
}

export async function sendTestAlert(datasetId: string): Promise<void> {
  await request("/api/alerts/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_id: datasetId }),
  });
}

export async function fetchIngestStatus(datasetId: string): Promise<IngestStatus> {
  return request(`/api/ingest/${datasetId}/status`);
}

export async function sendIngestBatch(
  datasetId: string,
  records: Array<Record<string, number>>
): Promise<{
  ingested: number;
  batch_alert: { batch_idx: number; reason: string; mean_ks: number } | null;
  status: IngestStatus;
}> {
  return request(`/api/ingest/${datasetId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ records }),
  });
}

export async function resetIngest(datasetId: string): Promise<IngestStatus> {
  return request(`/api/ingest/${datasetId}/reset`, { method: "POST" });
}

export async function inspectCsvFile(file: File): Promise<{
  filename: string;
  row_count: number;
  columns: Array<{
    name: string;
    is_numeric: boolean;
    nunique: number;
    sample_values: string[];
  }>;
}> {
  const form = new FormData();
  form.append("file", file);
  return request("/api/datasets/inspect-csv", {
    method: "POST",
    body: form,
  });
}

export async function uploadCsvDataset(params: {
  file: File;
  name: string;
  target_col: string;
  positive_label: string;
  feature_cols: string[];
  order_col?: string;
  chunk_size?: number;
}): Promise<{ dataset: DatasetMeta }> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("name", params.name);
  form.append("target_col", params.target_col);
  form.append("positive_label", params.positive_label);
  form.append("feature_cols", JSON.stringify(params.feature_cols));
  form.append("order_col", params.order_col || "");
  form.append("chunk_size", String(params.chunk_size || 300));
  return request("/api/datasets/upload", {
    method: "POST",
    body: form,
  });
}
