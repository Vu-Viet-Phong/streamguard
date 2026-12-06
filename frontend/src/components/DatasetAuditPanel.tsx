"use client";

import { useEffect, useMemo, useState } from "react";
import * as echarts from "echarts";
import { AlertTriangle, Database, Layers } from "lucide-react";
import { EChartBox } from "./EChartBox";
import { fetchEda } from "@/lib/api";
import type { DatasetMeta, EdaSummary } from "@/lib/types";

interface DatasetAuditPanelProps {
  dataset: DatasetMeta;
}

export function DatasetAuditPanel({ dataset }: DatasetAuditPanelProps) {
  const [eda, setEda] = useState<EdaSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchEda(dataset.id)
      .then((res) => {
        if (active) setEda(res);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [dataset.id]);

  const sparkOption: echarts.EChartsOption = useMemo(() => {
    const pts = eda?.target_timeline || [];
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15,23,42,0.95)",
        borderColor: "rgba(148,163,184,0.25)",
        textStyle: { color: "#e2e8f0", fontSize: 12 },
      },
      grid: { left: 45, right: 16, top: 20, bottom: 26 },
      xAxis: {
        type: "category",
        data: pts.map((p) => `${p.start_row.toLocaleString()}`),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        axisLabel: {
          color: "#94a3b8",
          formatter: (v: number) => `${Math.round(v * 100)}%`,
        },
        splitLine: { lineStyle: { color: "rgba(51,65,85,0.45)" } },
      },
      series: [
        {
          name: "Positive Target Rate",
          type: "line",
          smooth: 0.25,
          lineStyle: { width: 2.3, color: "#38bdf8" },
          areaStyle: { color: "rgba(56,189,248,0.18)" },
          data: pts.map((p) => p.positive_rate),
        },
      ],
    };
  }, [eda]);

  if (loading || !eda) {
    return (
      <div className="glass-panel rounded-xl p-10 text-center text-sm text-slate-400">
        Auditing dataset schema, phase statistics, and data quality...
      </div>
    );
  }

  const previewKeys = eda.preview[0] ? Object.keys(eda.preview[0]) : [];

  return (
    <div className="space-y-5">
      {/* Data Quality Alerts */}
      {eda.quality_alerts.length > 0 && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-300">
            <AlertTriangle className="w-4 h-4" />
            Automated Data Quality Audit ({eda.quality_alerts.length} findings)
          </div>
          <ul className="space-y-1 text-xs text-amber-100/90 list-disc pl-5">
            {eda.quality_alerts.map((a, idx) => (
              <li key={idx}>{a.message}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Top Overview Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="glass-panel rounded-xl p-5 lg:col-span-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Database className="w-4 h-4 text-cyan-400" />
            <span>{eda.dataset.name}</span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            {eda.dataset.description}
          </p>

          <div className="grid grid-cols-3 gap-3 pt-1">
            <div className="rounded-lg bg-slate-900/70 border border-slate-800 p-3">
              <div className="text-[11px] text-slate-400">Rows</div>
              <div className="text-lg font-bold text-slate-100">
                {eda.dataset.row_count.toLocaleString()}
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/70 border border-slate-800 p-3">
              <div className="text-[11px] text-slate-400">Features</div>
              <div className="text-lg font-bold text-cyan-300">
                {eda.dataset.feature_cols.length}
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/70 border border-slate-800 p-3">
              <div className="text-[11px] text-slate-400">
                Target ({eda.class_balance.positive_label})
              </div>
              <div className="text-lg font-bold text-emerald-400">
                {(eda.class_balance.positive_rate * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 lg:col-span-7">
          <h3 className="text-sm font-semibold text-slate-100">
            Target Class Rate Across Chronological Stream
          </h3>
          <p className="text-xs text-slate-400 mb-2">
            Detects class-prior drift p(y) across 24 sequential stream bins
          </p>
          <EChartBox option={sparkOption} height={190} />
        </div>
      </div>

      {/* Phase Breakdown Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {eda.phases.map((p) => (
          <div key={p.id} className="glass-panel rounded-xl p-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs font-semibold text-cyan-300">
              <span className="inline-flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5" /> {p.label}
              </span>
              <span className="text-slate-400">
                {p.row_count?.toLocaleString()} rows
              </span>
            </div>
            <div className="text-xs text-slate-300">{p.note}</div>
            <div className="pt-1 flex items-center justify-between text-[11px] text-slate-400">
              <span>
                Range: {p.start_idx.toLocaleString()}–{p.end_idx.toLocaleString()}
              </span>
              <span>
                Positive rate: {((p.positive_rate || 0) * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Feature Summary Table */}
      <div className="glass-panel rounded-xl p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-slate-100 mb-3">
          Feature Summary Statistics
        </h3>
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400 uppercase">
              <th className="py-2 pr-4">Feature</th>
              <th className="py-2 pr-4">Mean</th>
              <th className="py-2 pr-4">Std</th>
              <th className="py-2 pr-4">Min</th>
              <th className="py-2 pr-4">Median</th>
              <th className="py-2 pr-4">Max</th>
              <th className="py-2">Unique Values</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {eda.feature_stats.map((fs) => (
              <tr key={fs.feature}>
                <td className="py-2 pr-4 font-semibold text-slate-100">
                  {fs.feature}
                </td>
                <td className="py-2 pr-4 font-mono text-slate-300">
                  {fs.mean.toFixed(4)}
                </td>
                <td className="py-2 pr-4 font-mono text-slate-300">
                  {fs.std.toFixed(4)}
                </td>
                <td className="py-2 pr-4 font-mono text-slate-400">
                  {fs.min.toFixed(4)}
                </td>
                <td className="py-2 pr-4 font-mono text-slate-300">
                  {fs.median.toFixed(4)}
                </td>
                <td className="py-2 pr-4 font-mono text-slate-400">
                  {fs.max.toFixed(4)}
                </td>
                <td className="py-2 font-mono text-cyan-300">
                  {fs.nunique.toLocaleString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Data Preview */}
      <div className="glass-panel rounded-xl p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-slate-100 mb-3">
          Stream Head Preview (First 8 Rows)
        </h3>
        <table className="w-full text-left text-xs font-mono">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              {previewKeys.map((k) => (
                <th key={k} className="py-2 pr-4">
                  {k}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {eda.preview.map((row, idx) => (
              <tr key={idx}>
                {previewKeys.map((k) => (
                  <td key={k} className="py-1.5 pr-4 text-slate-300">
                    {String(row[k])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
