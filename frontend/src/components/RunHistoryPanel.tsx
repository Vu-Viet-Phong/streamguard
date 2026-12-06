"use client";

import { Eye, FileCode, FileText, Trash2 } from "lucide-react";
import { API_BASE, deleteRunById, fetchRunById } from "@/lib/api";
import type { ExperimentRunFull, ExperimentRunSummary } from "@/lib/types";

interface RunHistoryPanelProps {
  runs: ExperimentRunSummary[];
  onRefresh: () => void;
  onLoadRun: (run: ExperimentRunFull) => void;
}

export function RunHistoryPanel({
  runs,
  onRefresh,
  onLoadRun,
}: RunHistoryPanelProps) {
  const handleInspect = async (runId: number) => {
    const full = await fetchRunById(runId);
    onLoadRun(full);
  };

  const handleDelete = async (runId: number) => {
    await deleteRunById(runId);
    onRefresh();
  };

  return (
    <div className="glass-panel rounded-xl p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-100">
            Persisted Experiment Runs &amp; Audit Reports
          </h2>
          <p className="text-xs text-slate-400">
            Every completed live stream or batch race is saved to SQLite for
            reproducibility and audit export.
          </p>
        </div>
        <button
          onClick={onRefresh}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800 cursor-pointer"
        >
          Refresh
        </button>
      </div>

      {runs.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-700 p-8 text-center text-sm text-slate-400">
          No saved experiment runs yet. Start a Live Stream or Instant Full Race
          to record your first run.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 uppercase">
                <th className="py-2 pr-4">Run</th>
                <th className="py-2 pr-4">Dataset</th>
                <th className="py-2 pr-4">Static Acc</th>
                <th className="py-2 pr-4">Adaptive Acc</th>
                <th className="py-2 pr-4">Online HAT</th>
                <th className="py-2 pr-4">Alerts / Retrains</th>
                <th className="py-2 pr-4">Timestamp (UTC)</th>
                <th className="py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {runs.map((r) => {
                const gain = r.summary.accuracy_gain_adaptive * 100;
                return (
                  <tr key={r.id} className="hover:bg-slate-800/30">
                    <td className="py-3 pr-4 font-mono font-semibold text-slate-200">
                      #{r.id}
                    </td>
                    <td className="py-3 pr-4 text-slate-200">
                      {r.dataset_name}
                    </td>
                    <td className="py-3 pr-4 font-mono text-rose-300">
                      {(r.summary.static_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 font-mono text-emerald-400">
                      {(r.summary.adaptive_accuracy * 100).toFixed(2)}%{" "}
                      <span className="text-[11px] text-emerald-300">
                        ({gain >= 0 ? "+" : ""}
                        {gain.toFixed(2)}%)
                      </span>
                    </td>
                    <td className="py-3 pr-4 font-mono text-cyan-300">
                      {(r.summary.online_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 pr-4 font-mono text-amber-300">
                      {r.summary.drift_alerts} / {r.summary.retrains}
                    </td>
                    <td className="py-3 pr-4 text-slate-400">
                      {new Date(r.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          onClick={() => handleInspect(r.id)}
                          title="Load into Live Stream Viewer"
                          className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-[11px] text-cyan-200 hover:bg-cyan-500/25 cursor-pointer"
                        >
                          <Eye className="w-3 h-3" /> View
                        </button>
                        <a
                          href={`${API_BASE}/api/runs/${r.id}/report?format=html`}
                          target="_blank"
                          rel="noreferrer"
                          title="Open HTML Audit Report"
                          className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
                        >
                          <FileText className="w-3 h-3 text-emerald-400" /> HTML
                        </a>
                        <a
                          href={`${API_BASE}/api/runs/${r.id}/report?format=json`}
                          target="_blank"
                          rel="noreferrer"
                          title="Download JSON Audit"
                          className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
                        >
                          <FileCode className="w-3 h-3 text-slate-400" /> JSON
                        </a>
                        <button
                          onClick={() => handleDelete(r.id)}
                          title="Delete Run"
                          className="inline-flex items-center rounded border border-rose-500/30 bg-rose-500/10 p-1 text-rose-300 hover:bg-rose-500/20 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
