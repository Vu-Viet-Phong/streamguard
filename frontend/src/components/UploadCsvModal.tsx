"use client";

import { useState } from "react";
import { UploadCloud, X } from "lucide-react";
import { inspectCsvFile, uploadCsvDataset } from "@/lib/api";
import type { DatasetMeta } from "@/lib/types";

interface UploadCsvModalProps {
  open: boolean;
  onClose: () => void;
  onUploaded: (dataset: DatasetMeta) => void;
}

export function UploadCsvModal({
  open,
  onClose,
  onUploaded,
}: UploadCsvModalProps) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState<string>("");
  const [rowCount, setRowCount] = useState<number>(0);
  const [columns, setColumns] = useState<
    Array<{
      name: string;
      is_numeric: boolean;
      nunique: number;
      sample_values: string[];
    }>
  >([]);
  const [targetCol, setTargetCol] = useState<string>("");
  const [positiveLabel, setPositiveLabel] = useState<string>("1");
  const [orderCol, setOrderCol] = useState<string>("");
  const [featureCols, setFeatureCols] = useState<string[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleFileChange = async (picked: File | null) => {
    if (!picked) return;
    setFile(picked);
    setName(picked.name.replace(/\.csv$/i, ""));
    setError(null);
    setLoading(true);
    try {
      const info = await inspectCsvFile(picked);
      setRowCount(info.row_count);
      setColumns(info.columns);
      const last = info.columns[info.columns.length - 1];
      if (last) {
        setTargetCol(last.name);
        setPositiveLabel(last.sample_values[0] || "1");
      }
      const numericFeats = info.columns
        .filter((c) => c.is_numeric && c.name !== last?.name)
        .map((c) => c.name);
      setFeatureCols(numericFeats);
      setOrderCol("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to parse CSV");
    } finally {
      setLoading(false);
    }
  };

  const toggleFeature = (col: string) => {
    setFeatureCols((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleSubmit = async () => {
    if (!file || !targetCol || featureCols.length === 0) {
      setError("Pick a CSV, target column, and at least one numeric feature.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await uploadCsvDataset({
        file,
        name,
        target_col: targetCol,
        positive_label: positiveLabel,
        feature_cols: featureCols,
        order_col: orderCol,
      });
      onUploaded(res.dataset);
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className="glass-panel w-full max-w-xl rounded-2xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <UploadCloud className="w-5 h-5 text-cyan-400" />
            Upload Custom Stream CSV
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <input
          type="file"
          accept=".csv"
          onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
          className="block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-cyan-500/20 file:px-3 file:py-2 file:text-cyan-200 hover:file:bg-cyan-500/30"
        />

        {columns.length > 0 && (
          <div className="space-y-3 text-xs">
            <div className="text-slate-400">
              Detected <strong className="text-slate-200">{rowCount.toLocaleString()}</strong> rows &amp;{" "}
              <strong className="text-slate-200">{columns.length}</strong> columns.
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-slate-300">Dataset Name</span>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                />
              </label>

              <label className="space-y-1">
                <span className="text-slate-300">Chronological Order Col (optional)</span>
                <select
                  value={orderCol}
                  onChange={(e) => setOrderCol(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                >
                  <option value="">Keep row order</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-slate-300">Binary Target Column</span>
                <select
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                >
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.sample_values.slice(0, 2).join(", ")})
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-slate-300">Positive Class Label</span>
                <input
                  value={positiveLabel}
                  onChange={(e) => setPositiveLabel(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100"
                />
              </label>
            </div>

            <div className="space-y-1.5">
              <span className="text-slate-300">Numeric Feature Columns</span>
              <div className="flex flex-wrap gap-1.5 max-h-32 overflow-y-auto">
                {columns
                  .filter((c) => c.name !== targetCol && c.name !== orderCol)
                  .map((c) => {
                    const selected = featureCols.includes(c.name);
                    return (
                      <button
                        key={c.name}
                        type="button"
                        onClick={() => toggleFeature(c.name)}
                        className={`rounded border px-2 py-1 cursor-pointer ${
                          selected
                            ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                            : "border-slate-700 bg-slate-900 text-slate-400"
                        }`}
                      >
                        {c.name}
                      </button>
                    );
                  })}
              </div>
            </div>
          </div>
        )}

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="flex justify-end gap-2 pt-2">
          <button
            onClick={onClose}
            className="rounded-lg border border-slate-700 px-3.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800 cursor-pointer"
          >
            Cancel
          </button>
          <button
            onClick={handleSubmit}
            disabled={loading || !file}
            className="rounded-lg bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 cursor-pointer"
          >
            {loading ? "Processing..." : "Register Stream"}
          </button>
        </div>
      </div>
    </div>
  );
}
