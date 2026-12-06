"use client";

import { useEffect, useMemo, useState } from "react";
import * as echarts from "echarts";
import { AlertCircle, CheckCircle2, Microscope, Sparkles } from "lucide-react";
import { EChartBox } from "./EChartBox";
import {
  analyzeEmbeddingDrift,
  fetchEmbeddingPresets,
  fetchFeatureDrift,
} from "@/lib/api";
import type {
  CategoricalDriftDetail,
  DatasetMeta,
  EmbeddingDriftResult,
  EmbeddingPreset,
  FeatureDriftDetail,
  FeatureDriftResponse,
} from "@/lib/types";

interface FeatureInspectorPanelProps {
  dataset: DatasetMeta;
}

export function FeatureInspectorPanel({ dataset }: FeatureInspectorPanelProps) {
  const [labMode, setLabMode] = useState<"tabular" | "embedding">("tabular");

  // Tabular state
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

  // Embedding state
  const [presets, setPresets] = useState<EmbeddingPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("support_outage");
  const [refTextInput, setRefTextInput] = useState<string>("");
  const [curTextInput, setCurTextInput] = useState<string>("");
  const [embResult, setEmbResult] = useState<EmbeddingDriftResult | null>(null);
  const [embLoading, setEmbLoading] = useState<boolean>(false);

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

  useEffect(() => {
    if (labMode !== "embedding" || presets.length > 0) return;
    fetchEmbeddingPresets().then((list) => {
      setPresets(list);
      if (list[0]) {
        setSelectedPresetId(list[0].id);
        setRefTextInput(list[0].reference_texts.join("\n"));
        setCurTextInput(list[0].current_texts.join("\n"));
      }
    });
  }, [labMode, presets.length]);

  const runEmbeddingAnalysis = async (refLines?: string[], curLines?: string[]) => {
    const r = (refLines ?? refTextInput.split("\n")).filter((s) => s.trim());
    const c = (curLines ?? curTextInput.split("\n")).filter((s) => s.trim());
    if (r.length < 4 || c.length < 4) return;
    setEmbLoading(true);
    try {
      const res = await analyzeEmbeddingDrift({
        reference_texts: r,
        current_texts: c,
        alpha,
      });
      setEmbResult(res);
    } finally {
      setEmbLoading(false);
    }
  };

  useEffect(() => {
    if (labMode === "embedding" && refTextInput && curTextInput && !embResult) {
      runEmbeddingAnalysis();
    }
  }, [labMode, refTextInput, curTextInput, embResult]);

  const activeFeature: FeatureDriftDetail | null = useMemo(() => {
    if (!data) return null;
    return (
      data.features.find((f) => f.feature === selectedFeature) ||
      data.features[0] ||
      null
    );
  }, [data, selectedFeature]);

  const kdeOption: echarts.EChartsOption = useMemo(() => {
    const pts = activeFeature?.kde_points || [];
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      legend: { top: 2, textStyle: { color: "#F8FAFC", fontSize: 12 } },
      grid: { left: 16, right: 20, top: 44, bottom: 16, containLabel: true },
      xAxis: {
        type: "category",
        data: pts.map((p) => p.x.toFixed(3)),
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
      },
      yAxis: {
        type: "value",
        name: "Density",
        nameTextStyle: { color: "#E2E8F0", fontSize: 11 },
        axisLabel: { color: "#E2E8F0", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.10)" } },
      },
      series: [
        {
          name: `Reference (${data?.reference.label || "Ref"})`,
          type: "line",
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.4, color: "#38BDF8" },
          areaStyle: { color: "rgba(56, 189, 248, 0.26)" },
          data: pts.map((p) => p.ref_density),
        },
        {
          name: `Comparison (${data?.current.label || "Cur"})`,
          type: "line",
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.4, color: "#34D399" },
          areaStyle: { color: "rgba(52, 211, 153, 0.24)" },
          data: pts.map((p) => p.cur_density),
        },
      ],
    };
  }, [activeFeature, data]);

  const ecdfOption: echarts.EChartsOption = useMemo(() => {
    const pts = activeFeature?.ecdf_points || [];
    const dMax = activeFeature?.d_max;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      legend: { top: 2, textStyle: { color: "#F8FAFC", fontSize: 12 } },
      grid: { left: 16, right: 24, top: 44, bottom: 16, containLabel: true },
      xAxis: {
        type: "value",
        scale: true,
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.08)" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        name: "ECDF",
        nameTextStyle: { color: "#E2E8F0", fontSize: 11 },
        axisLabel: { color: "#E2E8F0", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.10)" } },
      },
      series: [
        {
          name: "Ref ECDF",
          type: "line",
          step: "end",
          showSymbol: false,
          lineStyle: { width: 2.4, color: "#38BDF8" },
          data: pts.map((p) => [p.x, p.ref_cdf]),
        },
        {
          name: "Cur ECDF",
          type: "line",
          step: "end",
          showSymbol: false,
          lineStyle: { width: 2.4, color: "#34D399" },
          data: pts.map((p) => [p.x, p.cur_cdf]),
        },
        ...(dMax
          ? [
              {
                name: `KS D-max (${dMax.d_stat.toFixed(4)})`,
                type: "line" as const,
                symbolSize: 8,
                lineStyle: {
                  width: 2.8,
                  type: "dashed" as const,
                  color: "#FB7185",
                },
                itemStyle: { color: "#FB7185" },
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

  const firstCat: CategoricalDriftDetail | null =
    data?.categorical_features?.[0] || null;

  const catOption: echarts.EChartsOption = useMemo(() => {
    if (!firstCat) return {};
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      legend: { top: 0, textStyle: { color: "#F8FAFC", fontSize: 11 } },
      grid: { left: 16, right: 16, top: 34, bottom: 14, containLabel: true },
      xAxis: {
        type: "category",
        data: firstCat.categories.map((c) => c.category),
        axisLabel: { color: "#E2E8F0", fontSize: 11 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
      },
      yAxis: {
        type: "value",
        axisLabel: {
          color: "#E2E8F0",
          formatter: (v: number) => `${Math.round(v * 100)}%`,
        },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.10)" } },
      },
      series: [
        {
          name: "Reference",
          type: "bar",
          itemStyle: { color: "#38BDF8", borderRadius: [6, 6, 0, 0] },
          data: firstCat.categories.map((c) => c.ref_pct),
        },
        {
          name: "Comparison",
          type: "bar",
          itemStyle: { color: "#34D399", borderRadius: [6, 6, 0, 0] },
          data: firstCat.categories.map((c) => c.cur_pct),
        },
      ],
    };
  }, [firstCat]);

  const embScatterOption: echarts.EChartsOption = useMemo(() => {
    if (!embResult) return {};
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
        formatter: (p: unknown) => {
          const item = p as { seriesName: string; data: [number, number, string] };
          return `<b>${item.seriesName}</b><br/>${item.data[2]}`;
        },
      },
      legend: { top: 2, textStyle: { color: "#F8FAFC", fontSize: 12 } },
      grid: { left: 16, right: 16, top: 38, bottom: 16, containLabel: true },
      xAxis: {
        type: "value",
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.08)" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        splitLine: { lineStyle: { color: "rgba(255,255,255,0.08)" } },
      },
      series: [
        {
          name: "Reference Embeddings",
          type: "scatter",
          symbolSize: 12,
          itemStyle: { color: "#38BDF8" },
          data: embResult.ref_points.map((pt) => [pt.x, pt.y, pt.text]),
        },
        {
          name: "Current Embeddings",
          type: "scatter",
          symbolSize: 12,
          itemStyle: { color: "#FB7185" },
          data: embResult.cur_points.map((pt) => [pt.x, pt.y, pt.text]),
        },
      ],
    };
  }, [embResult]);

  return (
    <div className="space-y-5">
      {/* Sub-mode Toggle */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          onClick={() => setLabMode("tabular")}
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs cursor-pointer transition ${
            labMode === "tabular"
              ? "bg-white/95 text-slate-900 font-semibold shadow-md"
              : "bg-slate-950/40 text-slate-100 border border-white/20"
          }`}
        >
          <Microscope className="w-3.5 h-3.5" />
          Tabular Statistical Drift (KS + ECDF + Chi²)
        </button>
        <button
          onClick={() => setLabMode("embedding")}
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs cursor-pointer transition ${
            labMode === "embedding"
              ? "bg-white/95 text-slate-900 font-semibold shadow-md"
              : "bg-slate-950/40 text-slate-100 border border-white/20"
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          Text &amp; Embedding Drift Lab (MMD + 2D PCA)
        </button>
      </div>

      {labMode === "tabular" ? (
        <>
          <div className="glass-panel p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <span className="font-semibold text-white">
                Statistical Window Comparator
              </span>
              <select
                value={refPhase}
                onChange={(e) => setRefPhase(e.target.value)}
                className="glass-input px-3.5 py-1.5 text-xs cursor-pointer"
              >
                {phases.map((p) => (
                  <option key={p.id} value={p.id} className="bg-slate-900">
                    Ref: {p.label}
                  </option>
                ))}
              </select>
              <span className="text-slate-200/80 text-xs">vs.</span>
              <select
                value={curPhase}
                onChange={(e) => setCurPhase(e.target.value)}
                className="glass-input px-3.5 py-1.5 text-xs cursor-pointer"
              >
                {phases.map((p) => (
                  <option key={p.id} value={p.id} className="bg-slate-900">
                    Cur: {p.label}
                  </option>
                ))}
              </select>
              <select
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="glass-input px-3.5 py-1.5 text-xs cursor-pointer"
              >
                <option value={0.05} className="bg-slate-900">α = 0.05</option>
                <option value={0.01} className="bg-slate-900">α = 0.01</option>
                <option value={0.001} className="bg-slate-900">α = 0.001</option>
              </select>
            </div>

            {data && (
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <span className="rounded-full bg-slate-950/40 border border-white/25 px-3 py-1 text-white">
                  Drifted Numeric:{" "}
                  <strong className="text-[#FBBF24]">
                    {data.drifted_features}/{data.total_features}
                  </strong>
                </span>
                <span
                  className={`rounded-full border px-3 py-1 font-medium ${
                    data.multivariate_pca.drift_detected
                      ? "border-rose-300/45 bg-rose-500/20 text-rose-100"
                      : "border-emerald-300/45 bg-emerald-500/20 text-emerald-100"
                  }`}
                >
                  PCA MSE Ratio:{" "}
                  <strong>{data.multivariate_pca.drift_ratio.toFixed(2)}x</strong>
                </span>
              </div>
            )}
          </div>

          {error && (
            <div className="glass-panel border-rose-300/40 px-4 py-3 text-sm text-rose-200">
              {error}
            </div>
          )}

          {data && (
            <div className="flex flex-wrap gap-2">
              {data.features.map((f) => {
                const active = f.feature === activeFeature?.feature;
                return (
                  <button
                    key={f.feature}
                    onClick={() => setSelectedFeature(f.feature)}
                    className={`inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs cursor-pointer transition ${
                      active
                        ? "bg-white/95 text-slate-900 font-semibold shadow-md"
                        : "bg-slate-950/35 text-slate-100 border border-white/20 hover:bg-slate-950/55"
                    }`}
                  >
                    <span>{f.feature}</span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                        active
                          ? f.drift_detected
                            ? "bg-rose-500/20 text-rose-800"
                            : "bg-emerald-500/20 text-emerald-800"
                          : f.drift_detected
                          ? "bg-rose-400/25 text-rose-200"
                          : "bg-emerald-400/25 text-emerald-200"
                      }`}
                    >
                      D={f.ks_statistic.toFixed(3)}
                    </span>
                  </button>
                );
              })}
            </div>
          )}

          {activeFeature?.quality_flag && (
            <div className="glass-panel border-amber-300/40 px-4 py-3 text-xs text-amber-100 flex items-center gap-2.5">
              <AlertCircle className="w-4 h-4 text-[#FBBF24] shrink-0" />
              <span>
                <strong>Data Quality Alert ({activeFeature.quality_flag}):</strong>{" "}
                One window has zero variance (constant imputed value), which
                inflates KS distance independently of natural concept drift.
              </span>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="glass-panel p-5">
              <h3 className="text-sm font-semibold text-white">
                Probability Density Overlay (KDE) — {activeFeature?.feature}
              </h3>
              <p className="text-xs text-slate-200/80 mb-3">
                Smoothed distributions between Reference and Comparison windows
              </p>
              <div className="chart-well p-2">
                {loading || !activeFeature ? (
                  <div className="h-[290px] flex items-center justify-center text-xs text-slate-300">
                    Computing KDE...
                  </div>
                ) : (
                  <EChartBox option={kdeOption} height={295} />
                )}
              </div>
            </div>

            <div className="glass-panel p-5">
              <h3 className="text-sm font-semibold text-white">
                Empirical CDF &amp; Exact KS D-max Gap — {activeFeature?.feature}
              </h3>
              <p className="text-xs text-slate-200/80 mb-3">
                Dashed rose vertical line marks max CDF separation (D ={" "}
                {activeFeature?.ks_statistic.toFixed(4)}, p ={" "}
                {activeFeature?.p_value})
              </p>
              <div className="chart-well p-2">
                {loading || !activeFeature ? (
                  <div className="h-[290px] flex items-center justify-center text-xs text-slate-300">
                    Computing ECDF...
                  </div>
                ) : (
                  <EChartBox option={ecdfOption} height={295} />
                )}
              </div>
            </div>
          </div>

          {firstCat && (
            <div className="glass-panel p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
              <div className="lg:col-span-5 space-y-2">
                <h3 className="text-sm font-semibold text-white">
                  Categorical Drift (χ² + TVD) — {firstCat.feature}
                </h3>
                <p className="text-xs text-slate-200/80">
                  Evaluates discrete category shifts using Pearson&apos;s Chi-Square
                  and Total Variation Distance.
                </p>
                <div className="flex flex-wrap gap-2 pt-1 text-xs">
                  <span className="rounded-full bg-slate-950/40 border border-white/20 px-3 py-1">
                    χ² = <strong className="text-[#38BDF8]">{firstCat.chi2_statistic}</strong>
                  </span>
                  <span className="rounded-full bg-slate-950/40 border border-white/20 px-3 py-1">
                    TVD = <strong className="text-[#FBBF24]">{firstCat.tvd}</strong>
                  </span>
                  <span className="rounded-full bg-slate-950/40 border border-white/20 px-3 py-1">
                    p = <strong>{firstCat.p_value}</strong>
                  </span>
                </div>
              </div>
              <div className="lg:col-span-7 chart-well p-2">
                <EChartBox option={catOption} height={190} />
              </div>
            </div>
          )}

          {data && (
            <div className="glass-panel p-5 overflow-x-auto">
              <h3 className="text-sm font-semibold text-white mb-3">
                Full Univariate Drift Matrix (p &lt; {alpha})
              </h3>
              <table className="glass-table w-full text-left text-xs rounded-xl overflow-hidden">
                <thead>
                  <tr className="uppercase">
                    <th className="py-2.5 px-3">Feature</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3">KS D-Stat</th>
                    <th className="py-2.5 px-3">p-value</th>
                    <th className="py-2.5 px-3">JS Dist</th>
                    <th className="py-2.5 px-3">Wasserstein</th>
                    <th className="py-2.5 px-3">PSI</th>
                    <th className="py-2.5 px-3">Ref Mean ± Std</th>
                    <th className="py-2.5 px-3">Cur Mean ± Std</th>
                  </tr>
                </thead>
                <tbody>
                  {data.features.map((f) => (
                    <tr
                      key={f.feature}
                      onClick={() => setSelectedFeature(f.feature)}
                      className={`cursor-pointer ${
                        f.feature === activeFeature?.feature ? "bg-white/10" : ""
                      }`}
                    >
                      <td className="py-2.5 px-3 font-semibold text-white">
                        {f.feature}
                        {f.quality_flag && (
                          <span className="ml-2 rounded-full bg-amber-400/25 px-2 py-0.5 text-[10px] text-amber-200">
                            const
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3">
                        {f.drift_detected ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-rose-400/20 border border-rose-300/35 px-2.5 py-0.5 text-[11px] text-rose-100">
                            <AlertCircle className="w-3 h-3" /> {f.severity}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-400/20 border border-emerald-300/35 px-2.5 py-0.5 text-[11px] text-emerald-100">
                            <CheckCircle2 className="w-3 h-3" /> stable
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[#38BDF8] font-semibold">
                        {f.ks_statistic.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-100">
                        {f.p_value}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-100">
                        {f.js_distance.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-100">
                        {f.wasserstein_norm.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-100">
                        {f.psi.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-200/85">
                        {f.ref_stats.mean.toFixed(3)} ± {f.ref_stats.std.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-200/85">
                        {f.cur_stats.mean.toFixed(3)} ± {f.cur_stats.std.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      ) : (
        /* Text & Embedding MMD Drift Lab */
        <div className="space-y-5">
          <div className="glass-panel p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-sm font-semibold text-white">
                Semantic Preset:
              </span>
              <select
                value={selectedPresetId}
                onChange={(e) => {
                  const id = e.target.value;
                  setSelectedPresetId(id);
                  const found = presets.find((p) => p.id === id);
                  if (found) {
                    setRefTextInput(found.reference_texts.join("\n"));
                    setCurTextInput(found.current_texts.join("\n"));
                    runEmbeddingAnalysis(found.reference_texts, found.current_texts);
                  }
                }}
                className="glass-input px-3.5 py-1.5 text-xs"
              >
                {presets.map((p) => (
                  <option key={p.id} value={p.id} className="bg-slate-900">
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
            <button
              onClick={() => runEmbeddingAnalysis()}
              disabled={embLoading}
              className="btn-pill-primary px-4 py-1.5 text-xs cursor-pointer"
            >
              {embLoading ? "Embedding..." : "Run MMD Embedding Test"}
            </button>
          </div>

          {embResult && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div className="glass-panel p-4">
                  <div className="text-[11px] uppercase text-slate-200/80">
                    RBF MMD²
                  </div>
                  <div className="text-2xl font-bold text-[#FB7185] mt-1">
                    {embResult.mmd_squared.toFixed(4)}
                  </div>
                </div>
                <div className="glass-panel p-4">
                  <div className="text-[11px] uppercase text-slate-200/80">
                    Permutation p-value
                  </div>
                  <div className="text-2xl font-bold text-white mt-1">
                    {embResult.p_value}
                  </div>
                </div>
                <div className="glass-panel p-4">
                  <div className="text-[11px] uppercase text-slate-200/80">
                    Cosine Centroid Dist
                  </div>
                  <div className="text-2xl font-bold text-[#38BDF8] mt-1">
                    {embResult.cosine_distance.toFixed(4)}
                  </div>
                </div>
                <div className="glass-panel p-4">
                  <div className="text-[11px] uppercase text-slate-200/80">
                    Drift Verdict
                  </div>
                  <div
                    className={`text-xl font-bold mt-1 ${
                      embResult.drift_detected
                        ? "text-[#FBBF24]"
                        : "text-[#34D399]"
                    }`}
                  >
                    {embResult.drift_detected ? "DRIFT DETECTED" : "STABLE"}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <div className="glass-panel p-5 lg:col-span-7">
                  <h3 className="text-sm font-semibold text-white">
                    2D PCA Projection of Document Embeddings ({embResult.embedding_dim}D → 2D)
                  </h3>
                  <p className="text-xs text-slate-200/80 mb-2">
                    Hover points to inspect individual texts from Reference vs.
                    Current streams
                  </p>
                  <div className="chart-well p-2">
                    <EChartBox option={embScatterOption} height={295} />
                  </div>
                </div>

                <div className="glass-panel p-5 lg:col-span-5 space-y-4">
                  <div>
                    <h4 className="text-xs font-semibold uppercase text-[#FB7185] mb-2">
                      Emerging Topic Terms (Current Window)
                    </h4>
                    <div className="flex flex-wrap gap-1.5">
                      {embResult.emerging_terms.map((t) => (
                        <span
                          key={t.term}
                          className="rounded-full bg-rose-400/20 border border-rose-300/35 px-2.5 py-1 text-xs text-rose-100"
                        >
                          +{t.term} ({t.delta.toFixed(3)})
                        </span>
                      ))}
                    </div>
                  </div>
                  <div>
                    <h4 className="text-xs font-semibold uppercase text-[#38BDF8] mb-2">
                      Declining Terms (Reference Baseline)
                    </h4>
                    <div className="flex flex-wrap gap-1.5">
                      {embResult.declining_terms.map((t) => (
                        <span
                          key={t.term}
                          className="rounded-full bg-sky-400/20 border border-sky-300/35 px-2.5 py-1 text-xs text-sky-100"
                        >
                          {t.term} ({t.delta.toFixed(3)})
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}

          <div className="glass-panel p-5 grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
            <label className="space-y-1.5">
              <span className="font-semibold text-[#38BDF8]">
                Reference Texts (one per line)
              </span>
              <textarea
                rows={6}
                value={refTextInput}
                onChange={(e) => setRefTextInput(e.target.value)}
                className="w-full rounded-2xl bg-slate-950/45 border border-white/20 p-3 text-slate-100"
              />
            </label>
            <label className="space-y-1.5">
              <span className="font-semibold text-[#FB7185]">
                Current Texts (one per line)
              </span>
              <textarea
                rows={6}
                value={curTextInput}
                onChange={(e) => setCurTextInput(e.target.value)}
                className="w-full rounded-2xl bg-slate-950/45 border border-white/20 p-3 text-slate-100"
              />
            </label>
          </div>
        </div>
      )}
    </div>
  );
}
