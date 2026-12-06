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
    <div className="glass-panel p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-semibold text-white">
            Persisted Experiment Runs &amp; Audit Reports
          </h2>
          <p className="text-xs text-slate-200/80">
            Every completed live stream or batch race is saved to SQLite with
            Root-Cause attribution and Champion–Challenger history.
          </p>
        </div>
        <button
          onClick={onRefresh}
          className="btn-pill-secondary px-4 py-1.5 text-xs cursor-pointer"
        >
          Refresh
        </button>
      </div>

      {runs.length === 0 ? (
        <div className="chart-well p-8 text-center text-sm text-slate-200">
          No saved experiment runs yet. Start a Live Stream or Instant Full Race
          to record your first run.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="glass-table w-full text-left text-xs rounded-xl overflow-hidden">
            <thead>
              <tr className="uppercase">
                <th className="py-2.5 px-3">Run</th>
                <th className="py-2.5 px-3">Dataset</th>
                <th className="py-2.5 px-3">Static</th>
                <th className="py-2.5 px-3">Adaptive Champion</th>
                <th className="py-2.5 px-3">Online HAT</th>
                <th className="py-2.5 px-3">Alerts / Promoted</th>
                <th className="py-2.5 px-3">Timestamp</th>
                <th className="py-2.5 px-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const isReg = r.summary.task_type === "regression";
                const sVal = isReg
                  ? `${r.summary.static_accuracy.toFixed(4)} RMSE`
                  : `${(r.summary.static_accuracy * 100).toFixed(2)}%`;
                const aVal = isReg
                  ? `${r.summary.adaptive_accuracy.toFixed(4)} RMSE`
                  : `${(r.summary.adaptive_accuracy * 100).toFixed(2)}%`;
                const oVal = isReg
                  ? `${r.summary.online_accuracy.toFixed(4)} RMSE`
                  : `${(r.summary.online_accuracy * 100).toFixed(2)}%`;

                return (
                  <tr key={r.id}>
                    <td className="py-3 px-3 font-mono font-semibold text-white">
                      #{r.id}
                    </td>
                    <td className="py-3 px-3 text-slate-100">
                      {r.dataset_name}
                    </td>
                    <td className="py-3 px-3 font-mono text-[#FB7185]">
                      {sVal}
                    </td>
                    <td className="py-3 px-3 font-mono text-[#34D399] font-semibold">
                      {aVal}
                    </td>
                    <td className="py-3 px-3 font-mono text-[#38BDF8]">
                      {oVal}
                    </td>
                    <td className="py-3 px-3 font-mono text-[#FBBF24]">
                      {r.summary.drift_alerts} /{" "}
                      {r.summary.challengers_promoted ?? r.summary.retrains}
                    </td>
                    <td className="py-3 px-3 text-slate-200/80">
                      {new Date(r.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 px-3 text-right">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          onClick={() => handleInspect(r.id)}
                          title="Load into Live Stream Viewer"
                          className="btn-pill-primary inline-flex items-center gap-1 px-2.5 py-1 text-[11px] cursor-pointer"
                        >
                          <Eye className="w-3 h-3" /> View
                        </button>
                        <a
                          href={`${API_BASE}/api/runs/${r.id}/report?format=html`}
                          target="_blank"
                          rel="noreferrer"
                          title="Open HTML Audit Report"
                          className="btn-pill-secondary inline-flex items-center gap-1 px-2.5 py-1 text-[11px]"
                        >
                          <FileText className="w-3 h-3 text-[#34D399]" /> HTML
                        </a>
                        <a
                          href={`${API_BASE}/api/runs/${r.id}/report?format=json`}
                          target="_blank"
                          rel="noreferrer"
                          title="Download JSON Audit"
                          className="btn-pill-secondary inline-flex items-center gap-1 px-2.5 py-1 text-[11px]"
                        >
                          <FileCode className="w-3 h-3 text-slate-200" /> JSON
                        </a>
                        <button
                          onClick={() => handleDelete(r.id)}
                          title="Delete Run"
                          className="btn-pill-secondary inline-flex items-center p-1.5 text-rose-200 cursor-pointer"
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
