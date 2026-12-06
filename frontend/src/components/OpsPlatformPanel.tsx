"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Bell,
  CheckCircle2,
  GitBranch,
  Plus,
  RotateCcw,
  Send,
  ShieldAlert,
  Trash2,
  Zap,
} from "lucide-react";
import {
  createAlert,
  deleteAlert,
  fetchAlerts,
  fetchIngestStatus,
  fetchModelVersions,
  resetIngest,
  rollbackModelVersion,
  sendIngestBatch,
  sendTestAlert,
} from "@/lib/api";
import type {
  AlertConfigItem,
  AlertDeliveryItem,
  DatasetMeta,
  IngestStatus,
  ModelVersionItem,
} from "@/lib/types";

interface OpsPlatformPanelProps {
  dataset: DatasetMeta;
}

export function OpsPlatformPanel({ dataset }: OpsPlatformPanelProps) {
  const [versions, setVersions] = useState<ModelVersionItem[]>([]);
  const [alerts, setAlerts] = useState<AlertConfigItem[]>([]);
  const [logs, setLogs] = useState<AlertDeliveryItem[]>([]);
  const [ingest, setIngest] = useState<IngestStatus | null>(null);

  const [newName, setNewName] = useState("Ops Discord Channel");
  const [newChannel, setNewChannel] = useState("discord");
  const [newUrl, setNewUrl] = useState("dry-run://local");
  const [busy, setBusy] = useState(false);

  const loadAll = useCallback(async () => {
    const [m, a, i] = await Promise.all([
      fetchModelVersions(dataset.id),
      fetchAlerts(),
      fetchIngestStatus(dataset.id),
    ]);
    setVersions(m);
    setAlerts(a.configs);
    setLogs(a.logs);
    setIngest(i);
  }, [dataset.id]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleRollback = async (id: number) => {
    setBusy(true);
    try {
      await rollbackModelVersion(id);
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const handleAddWebhook = async () => {
    if (!newName.trim() || !newUrl.trim()) return;
    setBusy(true);
    try {
      await createAlert({
        name: newName,
        channel: newChannel,
        webhook_url: newUrl,
      });
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const handleTestAlert = async () => {
    setBusy(true);
    try {
      await sendTestAlert(dataset.id);
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const handleSimulateIngest = async (drifted: boolean) => {
    if (!ingest) return;
    setBusy(true);
    try {
      const records = Array.from({ length: 25 }, (_, idx) => {
        const rec: Record<string, number> = {};
        for (const col of ingest.feature_cols) {
          rec[col] = drifted
            ? 3.5 + Math.sin(idx + col.length) * 1.2
            : 0.25 + (idx % 5) * 0.05;
        }
        rec.target = drifted ? 1 : idx % 2;
        return rec;
      });
      const res = await sendIngestBatch(dataset.id, records);
      setIngest(res.status);
      const a = await fetchAlerts();
      setLogs(a.logs);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Model Registry & Rollback */}
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-[#34D399]" />
              Champion–Challenger Model Registry ({dataset.name})
            </h2>
            <p className="text-xs text-slate-200/80">
              Tracks every trained Champion, Promoted Challenger, and Rejected
              candidate. Supports 1-click Rollback.
            </p>
          </div>
          <button
            onClick={loadAll}
            className="btn-pill-secondary px-4 py-1.5 text-xs cursor-pointer"
          >
            Refresh
          </button>
        </div>

        {versions.length === 0 ? (
          <div className="chart-well p-6 text-center text-xs text-slate-200">
            No registered model versions for this dataset yet. Run a Live Stream
            or Instant Full Race first.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="glass-table w-full text-left text-xs rounded-xl overflow-hidden">
              <thead>
                <tr className="uppercase">
                  <th className="py-2.5 px-3">Version</th>
                  <th className="py-2.5 px-3">Status</th>
                  <th className="py-2.5 px-3">Chunk</th>
                  <th className="py-2.5 px-3">Champion Score</th>
                  <th className="py-2.5 px-3">Challenger Score</th>
                  <th className="py-2.5 px-3">Trigger Reason</th>
                  <th className="py-2.5 px-3 text-right">Rollback</th>
                </tr>
              </thead>
              <tbody>
                {versions.map((v) => (
                  <tr key={v.id}>
                    <td className="py-2.5 px-3 font-mono font-bold text-white">
                      {v.version_tag}
                      {v.is_active && (
                        <span className="ml-2 rounded-full bg-emerald-400/25 border border-emerald-300/40 px-2 py-0.5 text-[10px] text-emerald-100">
                          ACTIVE
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium border ${
                          v.status === "rejected"
                            ? "bg-rose-400/20 border-rose-300/35 text-rose-100"
                            : "bg-sky-400/20 border-sky-300/35 text-sky-100"
                        }`}
                      >
                        {v.status}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-200">
                      #{v.chunk_idx}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-slate-100">
                      {v.metric_name}: {v.champion_score}
                    </td>
                    <td className="py-2.5 px-3 font-mono text-[#38BDF8]">
                      {v.challenger_score !== null ? v.challenger_score : "—"}
                    </td>
                    <td className="py-2.5 px-3 text-slate-200/90">
                      {v.trigger_reason}
                    </td>
                    <td className="py-2.5 px-3 text-right">
                      {v.is_active ? (
                        <span className="inline-flex items-center gap-1 text-[11px] text-[#34D399]">
                          <CheckCircle2 className="w-3.5 h-3.5" /> Serving
                        </span>
                      ) : (
                        <button
                          onClick={() => handleRollback(v.id)}
                          disabled={busy}
                          className="btn-pill-secondary inline-flex items-center gap-1 px-3 py-1 text-[11px] cursor-pointer"
                        >
                          <RotateCcw className="w-3 h-3" /> Promote / Rollback
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Bottom Grid: Live Ingest + Webhook Alerting */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Live Ingestion Gateway */}
        <div className="glass-panel p-5 lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Zap className="w-4 h-4 text-[#38BDF8]" />
                Real-Time Ingestion Gateway (<code>/api/ingest</code>)
              </h3>
              <p className="text-xs text-slate-200/80">
                Scores external JSON events and evaluates micro-batch drift
                every 25 records.
              </p>
            </div>
            <button
              onClick={() => resetIngest(dataset.id).then(setIngest)}
              className="btn-pill-secondary px-3 py-1 text-xs cursor-pointer"
            >
              Reset
            </button>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-2xl bg-slate-950/35 border border-white/15 p-3">
              <div className="text-[11px] text-slate-200/80">Ingested</div>
              <div className="text-xl font-bold text-white">
                {ingest?.total_ingested ?? 0}
              </div>
            </div>
            <div className="rounded-2xl bg-slate-950/35 border border-white/15 p-3">
              <div className="text-[11px] text-slate-200/80">Micro-Batches</div>
              <div className="text-xl font-bold text-[#38BDF8]">
                {ingest?.batches_evaluated ?? 0}
              </div>
            </div>
            <div className="rounded-2xl bg-slate-950/35 border border-white/15 p-3">
              <div className="text-[11px] text-slate-200/80">Live Alerts</div>
              <div className="text-xl font-bold text-[#FBBF24]">
                {ingest?.drift_alerts ?? 0}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-2.5">
            <button
              onClick={() => handleSimulateIngest(false)}
              disabled={busy}
              className="btn-pill-secondary inline-flex items-center gap-1.5 px-4 py-2 text-xs cursor-pointer"
            >
              <Send className="w-3.5 h-3.5 text-[#34D399]" />
              Send 25 Normal Events
            </button>
            <button
              onClick={() => handleSimulateIngest(true)}
              disabled={busy}
              className="btn-pill-primary inline-flex items-center gap-1.5 px-4 py-2 text-xs cursor-pointer"
            >
              <ShieldAlert className="w-3.5 h-3.5 text-rose-600" />
              Inject 25 Drifted Events
            </button>
          </div>

          <div className="space-y-2 max-h-40 overflow-y-auto">
            {(ingest?.recent_events || []).length === 0 ? (
              <p className="text-xs text-slate-300/80">
                No live ingestion alerts triggered yet.
              </p>
            ) : (
              ingest?.recent_events.map((ev) => (
                <div
                  key={ev.batch_idx}
                  className="rounded-2xl border border-amber-300/35 bg-slate-950/35 px-3 py-2 text-xs"
                >
                  <div className="font-semibold text-[#FBBF24]">
                    Batch #{ev.batch_idx} — {ev.reason}
                  </div>
                  <div className="text-slate-200">
                    Mean KS: {ev.mean_ks.toFixed(4)} • Drifted Features:{" "}
                    {ev.drifted_features}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Webhook Alerting */}
        <div className="glass-panel p-5 lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Bell className="w-4 h-4 text-[#FBBF24]" />
                Webhook Alerting (Discord / Slack / JSON)
              </h3>
              <p className="text-xs text-slate-200/80">
                Dispatches automated alerts on drift. Use{" "}
                <code>dry-run://local</code> for safe local testing.
              </p>
            </div>
            <button
              onClick={handleTestAlert}
              disabled={busy}
              className="btn-pill-secondary px-3 py-1 text-xs cursor-pointer"
            >
              Send Test Alert
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
            <input
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="Channel name"
              className="glass-input px-3 py-1.5"
            />
            <select
              value={newChannel}
              onChange={(e) => setNewChannel(e.target.value)}
              className="glass-input px-3 py-1.5"
            >
              <option value="discord" className="bg-slate-900">Discord</option>
              <option value="slack" className="bg-slate-900">Slack</option>
              <option value="generic" className="bg-slate-900">Generic JSON</option>
            </select>
            <div className="flex gap-1.5">
              <input
                value={newUrl}
                onChange={(e) => setNewUrl(e.target.value)}
                placeholder="https://... or dry-run://local"
                className="glass-input px-3 py-1.5 flex-1 min-w-0"
              />
              <button
                onClick={handleAddWebhook}
                disabled={busy}
                className="btn-pill-primary px-3 py-1.5 inline-flex items-center cursor-pointer"
                title="Add Webhook"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {alerts.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {alerts.map((a) => (
                <div
                  key={a.id}
                  className="inline-flex items-center gap-2 rounded-full bg-slate-950/40 border border-white/20 px-3 py-1 text-xs"
                >
                  <span className="font-semibold text-white">{a.name}</span>
                  <span className="text-slate-300">({a.channel})</span>
                  <button
                    onClick={() => deleteAlert(a.id).then(loadAll)}
                    className="text-rose-300 hover:text-rose-200 cursor-pointer"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              ))}
            </div>
          )}

          <div className="space-y-2 max-h-40 overflow-y-auto">
            {logs.length === 0 ? (
              <p className="text-xs text-slate-300/80">
                No webhook deliveries recorded yet.
              </p>
            ) : (
              logs.map((l) => (
                <div
                  key={l.id}
                  className="rounded-2xl border border-white/15 bg-slate-950/35 px-3 py-2 text-xs flex items-center justify-between gap-2"
                >
                  <div className="min-w-0">
                    <div className="font-semibold text-white truncate">
                      {l.title}
                    </div>
                    <div className="text-slate-300 truncate">{l.message}</div>
                  </div>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold shrink-0 ${
                      l.status === "sent"
                        ? "bg-emerald-400/20 text-emerald-200"
                        : l.status === "simulated"
                        ? "bg-sky-400/20 text-sky-200"
                        : "bg-rose-400/20 text-rose-200"
                    }`}
                  >
                    {l.status}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
