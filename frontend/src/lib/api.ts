import type {
  DatasetMeta,
  EdaSummary,
  ExperimentRunFull,
  ExperimentRunSummary,
  FeatureDriftResponse,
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
