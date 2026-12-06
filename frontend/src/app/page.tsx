"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Database,
  History,
  Microscope,
  Radio,
  UploadCloud,
} from "lucide-react";
import { DatasetAuditPanel } from "@/components/DatasetAuditPanel";
import { FeatureInspectorPanel } from "@/components/FeatureInspectorPanel";
import { LiveStreamPanel } from "@/components/LiveStreamPanel";
import { RunHistoryPanel } from "@/components/RunHistoryPanel";
import { UploadCsvModal } from "@/components/UploadCsvModal";
import { fetchDatasets, fetchRuns } from "@/lib/api";
import type {
  DatasetMeta,
  ExperimentRunFull,
  ExperimentRunSummary,
} from "@/lib/types";

type TabId = "live" | "inspector" | "dataset" | "history";

export default function HomePage() {
  const [datasets, setDatasets] = useState<DatasetMeta[]>([]);
  const [selectedId, setSelectedId] = useState<string>("fintech_credit");
  const [tab, setTab] = useState<TabId>("live");
  const [runs, setRuns] = useState<ExperimentRunSummary[]>([]);
  const [loadedRun, setLoadedRun] = useState<ExperimentRunFull | null>(null);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);
  const [backendError, setBackendError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [dsList, runList] = await Promise.all([
        fetchDatasets(),
        fetchRuns(),
      ]);
      setDatasets(dsList);
      setRuns(runList);
      setBackendError(null);
      if (dsList.length > 0 && !dsList.some((d) => d.id === selectedId)) {
        setSelectedId(dsList[0].id);
      }
    } catch (e) {
      setBackendError(
        e instanceof Error
          ? e.message
          : "Cannot reach StreamGuard FastAPI backend at http://127.0.0.1:8000"
      );
    }
  }, [selectedId]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const activeDataset =
    datasets.find((d) => d.id === selectedId) || datasets[0] || null;

  const refreshRuns = async () => {
    const r = await fetchRuns();
    setRuns(r);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[radial-gradient(ellipse_at_top,_rgba(14,116,144,0.16),_transparent_55%)]">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#060a14]/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-emerald-400 to-cyan-500 flex items-center justify-center text-slate-950 shadow-lg shadow-cyan-500/20">
              <Radio className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-100">
                  StreamGuard
                </h1>
                <span className="rounded-full bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                  ML Observability
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Concept Drift Detection &amp; Adaptive Stream Healing
              </p>
            </div>
          </div>

          {/* Dataset Selector & Upload */}
          <div className="flex flex-wrap items-center gap-2.5">
            <select
              value={selectedId}
              onChange={(e) => {
                setSelectedId(e.target.value);
                setLoadedRun(null);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-slate-100 max-w-xs"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.row_count.toLocaleString()} rows)
                </option>
              ))}
            </select>

            <button
              onClick={() => setUploadOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400/60 hover:text-cyan-200 transition cursor-pointer"
            >
              <UploadCloud className="w-3.5 h-3.5 text-cyan-400" />
              Upload CSV
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex gap-1 overflow-x-auto">
          {[
            { id: "live", label: "Live Stream & Model Race", icon: Activity },
            {
              id: "inspector",
              label: "Statistical Deep-Dive (KS + ECDF)",
              icon: Microscope,
            },
            {
              id: "dataset",
              label: "Dataset & Quality Audit",
              icon: Database,
            },
            {
              id: "history",
              label: `Run History & Reports (${runs.length})`,
              icon: History,
            },
          ].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id as TabId)}
                className={`inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium border-b-2 transition whitespace-nowrap cursor-pointer ${
                  active
                    ? "border-cyan-400 text-cyan-300"
                    : "border-transparent text-slate-400 hover:text-slate-200"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {backendError ? (
          <div className="glass-panel rounded-xl p-6 border-rose-500/40 text-sm text-rose-200 space-y-2">
            <div className="font-semibold">Backend Connection Error</div>
            <p className="text-xs text-rose-300/90">{backendError}</p>
            <p className="text-xs text-slate-400">
              Start FastAPI with:{" "}
              <code className="bg-slate-900 px-1.5 py-0.5 rounded">
                uvicorn backend.app.main:app --reload
              </code>
            </p>
          </div>
        ) : !activeDataset ? (
          <div className="glass-panel rounded-xl p-10 text-center text-sm text-slate-400">
            Loading StreamGuard workspace...
          </div>
        ) : (
          <>
            {tab === "live" && (
              <LiveStreamPanel
                dataset={activeDataset}
                loadedRun={loadedRun}
                onRunSaved={() => refreshRuns()}
              />
            )}
            {tab === "inspector" && (
              <FeatureInspectorPanel dataset={activeDataset} />
            )}
            {tab === "dataset" && <DatasetAuditPanel dataset={activeDataset} />}
            {tab === "history" && (
              <RunHistoryPanel
                runs={runs}
                onRefresh={refreshRuns}
                onLoadRun={(full) => {
                  setSelectedId(full.dataset_id);
                  setLoadedRun(full);
                  setTab("live");
                }}
              />
            )}
          </>
        )}
      </main>

      <UploadCsvModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={(ds) => {
          loadAll().then(() => setSelectedId(ds.id));
        }}
      />
    </div>
  );
}
