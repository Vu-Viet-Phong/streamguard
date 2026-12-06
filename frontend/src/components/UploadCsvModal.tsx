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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-md p-4">
      <div className="glass-panel-strong w-full max-w-xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-base font-semibold text-white">
            <UploadCloud className="w-5 h-5 text-[#38BDF8]" />
            Upload Custom Stream CSV
          </div>
          <button
            onClick={onClose}
            className="rounded-full p-1.5 text-slate-200 hover:bg-white/15 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <input
          type="file"
          accept=".csv"
          onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
          className="block w-full text-xs text-slate-100 file:mr-3 file:rounded-full file:border-0 file:bg-white/90 file:px-4 file:py-1.5 file:font-semibold file:text-slate-900 hover:file:bg-white cursor-pointer"
        />

        {columns.length > 0 && (
          <div className="space-y-3 text-xs">
            <div className="text-slate-200">
              Detected <strong className="text-white">{rowCount.toLocaleString()}</strong> rows &amp;{" "}
              <strong className="text-white">{columns.length}</strong> columns.
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-slate-200">Dataset Name</span>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="glass-input w-full px-3.5 py-1.5"
                />
              </label>

              <label className="space-y-1">
                <span className="text-slate-200">Chronological Order Col (optional)</span>
                <select
                  value={orderCol}
                  onChange={(e) => setOrderCol(e.target.value)}
                  className="glass-input w-full px-3.5 py-1.5"
                >
                  <option value="" className="bg-slate-900">Keep row order</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name} className="bg-slate-900">
                      {c.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-slate-200">Binary Target Column</span>
                <select
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  className="glass-input w-full px-3.5 py-1.5"
                >
                  {columns.map((c) => (
                    <option key={c.name} value={c.name} className="bg-slate-900">
                      {c.name} ({c.sample_values.slice(0, 2).join(", ")})
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-slate-200">Positive Class Label</span>
                <input
                  value={positiveLabel}
                  onChange={(e) => setPositiveLabel(e.target.value)}
                  className="glass-input w-full px-3.5 py-1.5"
                />
              </label>
            </div>

            <div className="space-y-1.5">
              <span className="text-slate-200">Numeric Feature Columns</span>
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
                        className={`rounded-full px-3 py-1 cursor-pointer transition ${
                          selected
                            ? "bg-white/95 text-slate-900 font-semibold"
                            : "bg-slate-950/35 text-slate-200 border border-white/20"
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
          <div className="rounded-2xl border border-rose-300/45 bg-rose-500/20 px-3 py-2 text-xs text-rose-100">
            {error}
          </div>
        )}

        <div className="flex justify-end gap-2 pt-2">
          <button
            onClick={onClose}
            className="btn-pill-secondary px-4 py-1.5 text-xs cursor-pointer"
          >
            Cancel
          </button>
          <button
            onClick={handleSubmit}
            disabled={loading || !file}
            className="btn-pill-primary px-5 py-1.5 text-xs disabled:opacity-50 cursor-pointer"
          >
            {loading ? "Processing..." : "Register Stream"}
          </button>
        </div>
      </div>
    </div>
  );
}
