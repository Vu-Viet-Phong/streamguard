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
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      grid: { left: 16, right: 16, top: 20, bottom: 14, containLabel: true },
      xAxis: {
        type: "category",
        data: pts.map((p) => `${p.start_row.toLocaleString()}`),
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: eda?.class_balance.task_type === "regression" ? undefined : 1,
        axisLabel: {
          color: "#E2E8F0",
          formatter: (v: number) =>
            eda?.class_balance.task_type === "regression"
              ? v.toFixed(3)
              : `${Math.round(v * 100)}%`,
        },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.10)" } },
      },
      series: [
        {
          name: "Positive Target Rate",
          type: "line",
          smooth: 0.25,
          lineStyle: { width: 2.5, color: "#38BDF8" },
          itemStyle: { color: "#38BDF8" },
          areaStyle: { color: "rgba(56, 189, 248, 0.22)" },
          data: pts.map((p) => p.positive_rate),
        },
      ],
    };
  }, [eda]);

  if (loading || !eda) {
    return (
      <div className="glass-panel p-10 text-center text-sm text-slate-200">
        Auditing dataset schema, phase statistics, and data quality...
      </div>
    );
  }

  const previewKeys = eda.preview[0] ? Object.keys(eda.preview[0]) : [];

  return (
    <div className="space-y-5">
      {eda.quality_alerts.length > 0 && (
        <div className="glass-panel border-amber-300/45 p-5 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#FBBF24]">
            <AlertTriangle className="w-4 h-4" />
            Automated Data Quality Audit ({eda.quality_alerts.length} findings)
          </div>
          <ul className="space-y-1 text-xs text-slate-100 list-disc pl-5">
            {eda.quality_alerts.map((a, idx) => (
              <li key={idx}>{a.message}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Top Overview Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="glass-panel p-5 lg:col-span-5 space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="w-4 h-4 text-[#38BDF8]" />
            <span>{eda.dataset.name}</span>
          </div>
          <p className="text-xs text-slate-200/85 leading-relaxed">
            {eda.dataset.description}
          </p>

          <div className="grid grid-cols-3 gap-3 pt-1">
            <div className="rounded-2xl bg-slate-950/35 border border-white/15 p-3">
              <div className="text-[11px] text-slate-200/80">Rows</div>
              <div className="text-lg font-bold text-white">
                {eda.dataset.row_count.toLocaleString()}
              </div>
            </div>
            <div className="rounded-2xl bg-slate-950/35 border border-white/15 p-3">
              <div className="text-[11px] text-slate-200/80">Features</div>
              <div className="text-lg font-bold text-[#38BDF8]">
                {eda.dataset.feature_cols.length}
              </div>
            </div>
            <div className="rounded-2xl bg-slate-950/35 border border-white/15 p-3">
              <div className="text-[11px] text-slate-200/80">
                {eda.class_balance.task_type === "regression"
                  ? "Mean Target"
                  : `Target (${eda.class_balance.positive_label})`}
              </div>
              <div className="text-lg font-bold text-[#34D399]">
                {eda.class_balance.task_type === "regression"
                  ? eda.class_balance.positive_rate.toFixed(4)
                  : `${(eda.class_balance.positive_rate * 100).toFixed(1)}%`}
              </div>
            </div>
          </div>
        </div>

        <div className="glass-panel p-5 lg:col-span-7">
          <h3 className="text-sm font-semibold text-white">
            Target Class Rate Across Chronological Stream
          </h3>
          <p className="text-xs text-slate-200/80 mb-2">
            Detects class-prior drift p(y) across 24 sequential stream bins
          </p>
          <div className="chart-well p-2">
            <EChartBox option={sparkOption} height={190} />
          </div>
        </div>
      </div>

      {/* Phase Breakdown Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {eda.phases.map((p) => (
          <div key={p.id} className="glass-panel p-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs font-semibold text-[#38BDF8]">
              <span className="inline-flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5" /> {p.label}
              </span>
              <span className="text-slate-200/80">
                {p.row_count?.toLocaleString()} rows
              </span>
            </div>
            <div className="text-xs text-slate-100">{p.note}</div>
            <div className="pt-1 flex items-center justify-between text-[11px] text-slate-200/75">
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
      <div className="glass-panel p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-white mb-3">
          Feature Summary Statistics
        </h3>
        <table className="glass-table w-full text-left text-xs rounded-xl overflow-hidden">
          <thead>
            <tr className="uppercase">
              <th className="py-2.5 px-3">Feature</th>
              <th className="py-2.5 px-3">Mean</th>
              <th className="py-2.5 px-3">Std</th>
              <th className="py-2.5 px-3">Min</th>
              <th className="py-2.5 px-3">Median</th>
              <th className="py-2.5 px-3">Max</th>
              <th className="py-2.5 px-3">Unique Values</th>
            </tr>
          </thead>
          <tbody>
            {eda.feature_stats.map((fs) => (
              <tr key={fs.feature}>
                <td className="py-2.5 px-3 font-semibold text-white">
                  {fs.feature}
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-100">
                  {fs.mean.toFixed(4)}
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-100">
                  {fs.std.toFixed(4)}
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-200/80">
                  {fs.min.toFixed(4)}
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-100">
                  {fs.median.toFixed(4)}
                </td>
                <td className="py-2.5 px-3 font-mono text-slate-200/80">
                  {fs.max.toFixed(4)}
                </td>
                <td className="py-2.5 px-3 font-mono text-[#38BDF8] font-semibold">
                  {fs.nunique.toLocaleString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Data Preview */}
      <div className="glass-panel p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-white mb-3">
          Stream Head Preview (First 8 Rows)
        </h3>
        <table className="glass-table w-full text-left text-xs font-mono rounded-xl overflow-hidden">
          <thead>
            <tr>
              {previewKeys.map((k) => (
                <th key={k} className="py-2.5 px-3">
                  {k}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {eda.preview.map((row, idx) => (
              <tr key={idx}>
                {previewKeys.map((k) => (
                  <td key={k} className="py-2 px-3 text-slate-100">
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
