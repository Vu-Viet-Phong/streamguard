"use client";

import { useEffect, useMemo, useState } from "react";
import * as echarts from "echarts";
import { AlertCircle, CheckCircle2, Microscope } from "lucide-react";
import { EChartBox } from "./EChartBox";
import { fetchFeatureDrift } from "@/lib/api";
import type {
  DatasetMeta,
  FeatureDriftDetail,
  FeatureDriftResponse,
} from "@/lib/types";

interface FeatureInspectorPanelProps {
  dataset: DatasetMeta;
}

export function FeatureInspectorPanel({ dataset }: FeatureInspectorPanelProps) {
  const phases = dataset.phases;
  const [refPhase, setRefPhase] = useState<string>(phases[0]?.id || "phase_1");
  const [curPhase, setCurPhase] = useState<string>(
    phases[1]?.id || phases[0]?.id || "phase_2"
  );
  const [alpha, setAlpha] = useState<number>(0.05);
  const [selectedFeature, setSelectedFeature] = useState<string>(
    dataset.feature_cols[0] || ""
  );
  const [data, setData] = useState<FeatureDriftResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setRefPhase(dataset.phases[0]?.id || "phase_1");
    setCurPhase(dataset.phases[1]?.id || dataset.phases[0]?.id || "phase_2");
    setSelectedFeature(dataset.feature_cols[0] || "");
  }, [dataset]);

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchFeatureDrift({
          dataset_id: dataset.id,
          ref_phase: refPhase,
          cur_phase: curPhase,
          alpha,
        });
        if (!active) return;
        setData(res);
        if (
          res.features.length > 0 &&
          !res.features.some((f) => f.feature === selectedFeature)
        ) {
          setSelectedFeature(res.features[0].feature);
        }
      } catch (e) {
        if (!active) return;
        setError(
          e instanceof Error ? e.message : "Failed to compute feature drift"
        );
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [dataset.id, refPhase, curPhase, alpha]);

  const activeFeature: FeatureDriftDetail | null = useMemo(() => {
    if (!data) return null;
    return (
      data.features.find((f) => f.feature === selectedFeature) ||
      data.features[0] ||
      null
    );
  }, [data, selectedFeature]);

  // KDE Distribution Overlay Chart
  const kdeOption: echarts.EChartsOption = useMemo(() => {
    const pts = activeFeature?.kde_points || [];
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15,23,42,0.95)",
        borderColor: "rgba(148,163,184,0.25)",
        textStyle: { color: "#e2e8f0", fontSize: 12 },
      },
      legend: {
        top: 2,
        textStyle: { color: "#cbd5e1", fontSize: 12 },
      },
      grid: { left: 48, right: 20, top: 38, bottom: 32 },
      xAxis: {
        type: "category",
        data: pts.map((p) => p.x.toFixed(3)),
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        name: "Density",
        nameTextStyle: { color: "#94a3b8", fontSize: 11 },
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(51,65,85,0.45)" } },
      },
      series: [
        {
          name: `Reference (${data?.reference.label || "Ref"})`,
          type: "line",
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#38bdf8" },
          areaStyle: { color: "rgba(56,189,248,0.22)" },
          data: pts.map((p) => p.ref_density),
        },
        {
          name: `Comparison (${data?.current.label || "Cur"})`,
          type: "line",
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#34d399" },
          areaStyle: { color: "rgba(52,211,153,0.20)" },
          data: pts.map((p) => p.cur_density),
        },
      ],
    };
  }, [activeFeature, data]);

  // Empirical CDF Chart with exact KS D-max vertical segment!
  const ecdfOption: echarts.EChartsOption = useMemo(() => {
    const pts = activeFeature?.ecdf_points || [];
    const dMax = activeFeature?.d_max;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15,23,42,0.95)",
        borderColor: "rgba(148,163,184,0.25)",
        textStyle: { color: "#e2e8f0", fontSize: 12 },
      },
      legend: {
        top: 2,
        textStyle: { color: "#cbd5e1", fontSize: 12 },
      },
      grid: { left: 48, right: 24, top: 38, bottom: 32 },
      xAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
        splitLine: { lineStyle: { color: "rgba(51,65,85,0.25)" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        name: "ECDF",
        nameTextStyle: { color: "#94a3b8", fontSize: 11 },
        axisLabel: { color: "#94a3b8", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(51,65,85,0.45)" } },
      },
      series: [
        {
          name: "Ref ECDF",
          type: "line",
          step: "end",
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#38bdf8" },
          data: pts.map((p) => [p.x, p.ref_cdf]),
        },
        {
          name: "Cur ECDF",
          type: "line",
          step: "end",
          showSymbol: false,
          lineStyle: { width: 2.2, color: "#34d399" },
          data: pts.map((p) => [p.x, p.cur_cdf]),
        },
        ...(dMax
          ? [
              {
                name: `KS D-max (${dMax.d_stat.toFixed(4)})`,
                type: "line" as const,
                symbolSize: 8,
                lineStyle: { width: 2.6, type: "dashed" as const, color: "#f43f5e" },
                itemStyle: { color: "#f43f5e" },
                data: [
                  [dMax.x, dMax.ref_cdf],
                  [dMax.x, dMax.cur_cdf],
                ],
              },
            ]
          : []),
      ],
    };
  }, [activeFeature]);

  return (
    <div className="space-y-5">
      {/* Phase Comparison Controls */}
      <div className="glass-panel rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <div className="flex items-center gap-2">
            <Microscope className="w-4 h-4 text-cyan-400" />
            <span className="font-semibold text-slate-200">
              Statistical Window Comparator
            </span>
          </div>

          <select
            value={refPhase}
            onChange={(e) => setRefPhase(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
          >
            {phases.map((p) => (
              <option key={p.id} value={p.id}>
                Ref: {p.label}
              </option>
            ))}
          </select>

          <span className="text-slate-500 text-xs">vs.</span>

          <select
            value={curPhase}
            onChange={(e) => setCurPhase(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
          >
            {phases.map((p) => (
              <option key={p.id} value={p.id}>
                Cur: {p.label}
              </option>
            ))}
          </select>

          <select
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
          >
            <option value={0.05}>α = 0.05</option>
            <option value={0.01}>α = 0.01</option>
            <option value={0.001}>α = 0.001</option>
          </select>
        </div>

        {data && (
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="rounded-md bg-slate-800/80 border border-slate-700 px-2.5 py-1 text-slate-300">
              Drifted Features:{" "}
              <strong className="text-amber-300">
                {data.drifted_features}/{data.total_features}
              </strong>
            </span>
            <span
              className={`rounded-md border px-2.5 py-1 ${
                data.multivariate_pca.drift_detected
                  ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                  : "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
              }`}
            >
              PCA MSE Ratio:{" "}
              <strong>{data.multivariate_pca.drift_ratio.toFixed(2)}x</strong>
            </span>
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-950/50 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Feature Selector Pills */}
      {data && (
        <div className="flex flex-wrap gap-2">
          {data.features.map((f) => {
            const active = f.feature === activeFeature?.feature;
            return (
              <button
                key={f.feature}
                onClick={() => setSelectedFeature(f.feature)}
                className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium cursor-pointer transition ${
                  active
                    ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                    : "border-slate-700/80 bg-slate-900/70 text-slate-300 hover:border-slate-500"
                }`}
              >
                <span>{f.feature}</span>
                <span
                  className={`px-1.5 py-0.2 rounded text-[10px] ${
                    f.drift_detected
                      ? "bg-rose-500/25 text-rose-300"
                      : "bg-emerald-500/25 text-emerald-300"
                  }`}
                >
                  D={f.ks_statistic.toFixed(3)}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Quality Flag Warning for Selected Feature */}
      {activeFeature?.quality_flag && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200 flex items-center gap-2.5">
          <AlertCircle className="w-4 h-4 text-amber-400 shrink-0" />
          <span>
            <strong>Data Quality Alert ({activeFeature.quality_flag}):</strong>{" "}
            One window has zero variance (constant imputed value), which inflates
            KS distance independently of natural concept drift.
          </span>
        </div>
      )}

      {/* Charts: KDE + ECDF D-max */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="glass-panel rounded-xl p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Probability Density Overlay (KDE) — {activeFeature?.feature}
          </h3>
          <p className="text-xs text-slate-400 mb-2">
            Compares smoothed distributions between Reference and Comparison
            windows
          </p>
          {loading || !activeFeature ? (
            <div className="h-[290px] flex items-center justify-center text-xs text-slate-500">
              Computing KDE...
            </div>
          ) : (
            <EChartBox option={kdeOption} height={295} />
          )}
        </div>

        <div className="glass-panel rounded-xl p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Empirical CDF &amp; Exact KS D-max Gap — {activeFeature?.feature}
          </h3>
          <p className="text-xs text-slate-400 mb-2">
            Dashed red vertical line shows max vertical CDF separation (D ={" "}
            {activeFeature?.ks_statistic.toFixed(4)}, p ={" "}
            {activeFeature?.p_value})
          </p>
          {loading || !activeFeature ? (
            <div className="h-[290px] flex items-center justify-center text-xs text-slate-500">
              Computing ECDF...
            </div>
          ) : (
            <EChartBox option={ecdfOption} height={295} />
          )}
        </div>
      </div>

      {/* Multi-Metric Audit Table */}
      {data && (
        <div className="glass-panel rounded-xl p-5 overflow-x-auto">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">
            Full Univariate Drift Matrix (p &lt; {alpha})
          </h3>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 uppercase">
                <th className="py-2 pr-4">Feature</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">KS D-Stat</th>
                <th className="py-2 pr-4">p-value</th>
                <th className="py-2 pr-4">JS Dist</th>
                <th className="py-2 pr-4">Wasserstein</th>
                <th className="py-2 pr-4">PSI</th>
                <th className="py-2 pr-4">Ref Mean ± Std</th>
                <th className="py-2">Cur Mean ± Std</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {data.features.map((f) => (
                <tr
                  key={f.feature}
                  onClick={() => setSelectedFeature(f.feature)}
                  className={`cursor-pointer hover:bg-slate-800/40 ${
                    f.feature === activeFeature?.feature ? "bg-slate-800/30" : ""
                  }`}
                >
                  <td className="py-2.5 pr-4 font-semibold text-slate-100">
                    {f.feature}
                    {f.quality_flag && (
                      <span className="ml-2 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                        const
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4">
                    {f.drift_detected ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 border border-rose-500/30 px-2 py-0.5 text-[11px] text-rose-300">
                        <AlertCircle className="w-3 h-3" /> {f.severity}
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-[11px] text-emerald-300">
                        <CheckCircle2 className="w-3 h-3" /> stable
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-cyan-300">
                    {f.ks_statistic.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    {f.p_value}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    {f.js_distance.toFixed(4)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    {f.wasserstein_norm.toFixed(3)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    {f.psi.toFixed(3)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-400">
                    {f.ref_stats.mean.toFixed(3)} ± {f.ref_stats.std.toFixed(3)}
                  </td>
                  <td className="py-2.5 font-mono text-slate-400">
                    {f.cur_stats.mean.toFixed(3)} ± {f.cur_stats.std.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
