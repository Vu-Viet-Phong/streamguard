"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Database,
  GitBranch,
  History,
  Microscope,
  Radio,
  UploadCloud,
} from "lucide-react";
import { DatasetAuditPanel } from "@/components/DatasetAuditPanel";
import { FeatureInspectorPanel } from "@/components/FeatureInspectorPanel";
import { LiveStreamPanel } from "@/components/LiveStreamPanel";
import { OpsPlatformPanel } from "@/components/OpsPlatformPanel";
import { RunHistoryPanel } from "@/components/RunHistoryPanel";
import { UploadCsvModal } from "@/components/UploadCsvModal";
import { fetchDatasets, fetchRuns } from "@/lib/api";
import type {
  DatasetMeta,
  ExperimentRunFull,
  ExperimentRunSummary,
} from "@/lib/types";

type TabId = "live" | "inspector" | "dataset" | "ops" | "history";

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
    <div className="min-h-screen flex flex-col">
      {/* Smoked Glass Header */}
      <header className="relative z-30 max-w-7xl w-full mx-auto px-4 sm:px-6 pt-4">
        <div className="glass-panel-strong px-5 py-3.5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="h-10 w-10 rounded-full bg-white/95 flex items-center justify-center text-slate-900 shadow-lg">
                <Radio className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="text-lg font-bold tracking-tight text-white">
                    StreamGuard
                  </h1>
                  <span className="rounded-full bg-white/15 border border-white/30 px-2.5 py-0.5 text-[10px] font-semibold text-white">
                    ML Observability v2
                  </span>
                </div>
                <p className="text-xs text-slate-200/85">
                  Concept Drift Detection, Root-Cause Attribution &amp; Safe
                  Champion–Challenger Healing
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <select
                value={selectedId}
                onChange={(e) => {
                  setSelectedId(e.target.value);
                  setLoadedRun(null);
                }}
                className="glass-input px-4 py-2 text-xs font-medium max-w-xs cursor-pointer"
              >
                {datasets.map((d) => (
                  <option
                    key={d.id}
                    value={d.id}
                    className="bg-slate-900 text-white"
                  >
                    {d.name} ({d.row_count.toLocaleString()} rows)
                  </option>
                ))}
              </select>

              <button
                onClick={() => setUploadOpen(true)}
                className="btn-pill-secondary inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium cursor-pointer"
              >
                <UploadCloud className="w-3.5 h-3.5 text-[#38BDF8]" />
                Upload CSV
              </button>
            </div>
          </div>

          {/* Single-row Pill Navigation Dock */}
          <nav className="flex items-center gap-2 overflow-x-auto pb-0.5">
            {[
              { id: "live", label: "Live Race & Root-Cause", icon: Activity },
              {
                id: "inspector",
                label: "Statistical & Embedding Lab",
                icon: Microscope,
              },
              {
                id: "dataset",
                label: "Dataset & Quality Audit",
                icon: Database,
              },
              {
                id: "ops",
                label: "Registry, Live Ingest & Alerts",
                icon: GitBranch,
              },
              {
                id: "history",
                label: `Runs & Reports (${runs.length})`,
                icon: History,
              },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id as TabId)}
                  className={`inline-flex items-center gap-2 px-4 py-1.5 text-xs whitespace-nowrap rounded-full transition cursor-pointer ${
                    active
                      ? "bg-white/95 text-slate-900 font-semibold shadow-md"
                      : "bg-slate-950/30 text-slate-100/90 border border-white/15 hover:bg-slate-950/45"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {backendError ? (
          <div className="glass-panel p-6 text-sm text-rose-200 space-y-2">
            <div className="font-semibold text-white">
              Backend Connection Error
            </div>
            <p className="text-xs text-rose-200/90">{backendError}</p>
            <p className="text-xs text-slate-200">
              Start FastAPI with:{" "}
              <code className="bg-slate-950/50 px-2 py-0.5 rounded-full border border-white/15">
                uvicorn backend.app.main:app --reload
              </code>
            </p>
          </div>
        ) : !activeDataset ? (
          <div className="glass-panel p-10 text-center text-sm text-slate-200">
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
            {tab === "ops" && <OpsPlatformPanel dataset={activeDataset} />}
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
