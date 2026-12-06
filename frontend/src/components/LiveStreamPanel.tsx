"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  Activity,
  AlertTriangle,
  FastForward,
  FileDown,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  Square,
  Zap,
} from "lucide-react";
import { EChartBox } from "./EChartBox";
import { API_BASE, WS_BASE, runBatchRace } from "@/lib/api";
import type {
  DatasetMeta,
  DriftEvent,
  ExperimentRunFull,
  StreamChunk,
} from "@/lib/types";

interface LiveStreamPanelProps {
  dataset: DatasetMeta;
  loadedRun: ExperimentRunFull | null;
  onRunSaved: (runId: number) => void;
}

const FEATURE_COLORS = [
  "#38BDF8",
  "#FBBF24",
  "#FB7185",
  "#34D399",
  "#C4B5FD",
  "#F472B6",
  "#93C5FD",
];

export function LiveStreamPanel({
  dataset,
  loadedRun,
  onRunSaved,
}: LiveStreamPanelProps) {
  const [chunks, setChunks] = useState<StreamChunk[]>([]);
  const [status, setStatus] = useState<
    "idle" | "streaming" | "paused" | "completed" | "error"
  >("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [speedMs, setSpeedMs] = useState<number>(130);
  const [chunkSize, setChunkSize] = useState<number>(dataset.default_chunk_size);
  const [ksTrigger, setKsTrigger] = useState<number>(0.18);
  const [savedRunId, setSavedRunId] = useState<number | null>(null);
  const [batchLoading, setBatchLoading] = useState<boolean>(false);

  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    wsRef.current?.close();
    wsRef.current = null;
    setChunkSize(dataset.default_chunk_size);
    setChunks([]);
    setStatus("idle");
    setErrorMsg(null);
    setSavedRunId(null);
  }, [dataset.id, dataset.default_chunk_size]);

  useEffect(() => {
    if (!loadedRun) return;
    wsRef.current?.close();
    wsRef.current = null;
    setChunks(loadedRun.chunks);
    setSavedRunId(loadedRun.id);
    setStatus("completed");
    setErrorMsg(null);
  }, [loadedRun]);

  useEffect(() => {
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const startLiveStream = () => {
    wsRef.current?.close();
    setChunks([]);
    setErrorMsg(null);
    setSavedRunId(null);
    setStatus("streaming");

    const ws = new WebSocket(`${WS_BASE}/api/ws/stream`);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(
        JSON.stringify({
          action: "start",
          dataset_id: dataset.id,
          chunk_size: chunkSize,
          ref_chunks: dataset.default_ref_chunks,
          ks_trigger_threshold: ksTrigger,
          speed_ms: speedMs,
        })
      );
    };

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type === "chunk") {
        setChunks((prev) => [...prev, msg.data as StreamChunk]);
      } else if (msg.type === "complete") {
        setStatus("completed");
        setSavedRunId(msg.run_id);
        onRunSaved(msg.run_id);
        ws.close();
      } else if (msg.type === "error") {
        setErrorMsg(msg.detail || "Stream error");
        setStatus("error");
      }
    };

    ws.onerror = () => {
      setErrorMsg(
        "WebSocket connection failed. Ensure FastAPI backend is running on port 8000."
      );
      setStatus("error");
    };
  };

  const togglePause = () => {
    if (!wsRef.current) return;
    if (status === "streaming") {
      wsRef.current.send(JSON.stringify({ action: "pause" }));
      setStatus("paused");
    } else if (status === "paused") {
      wsRef.current.send(JSON.stringify({ action: "resume" }));
      setStatus("streaming");
    }
  };

  const stopStream = () => {
    if (wsRef.current) {
      wsRef.current.send(JSON.stringify({ action: "stop" }));
      wsRef.current.close();
      wsRef.current = null;
    }
    setStatus(chunks.length > 0 ? "completed" : "idle");
  };

  const changeSpeed = (ms: number) => {
    setSpeedMs(ms);
    if (wsRef.current && (status === "streaming" || status === "paused")) {
      wsRef.current.send(JSON.stringify({ action: "speed", speed_ms: ms }));
    }
  };

  const handleInstantBatch = async () => {
    wsRef.current?.close();
    setBatchLoading(true);
    setErrorMsg(null);
    try {
      const run = await runBatchRace({
        dataset_id: dataset.id,
        chunk_size: chunkSize,
        ref_chunks: dataset.default_ref_chunks,
        ks_trigger_threshold: ksTrigger,
      });
      setChunks(run.chunks);
      setSavedRunId(run.id);
      setStatus("completed");
      onRunSaved(run.id);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Batch race failed");
      setStatus("error");
    } finally {
      setBatchLoading(false);
    }
  };

  const latest = chunks.length > 0 ? chunks[chunks.length - 1] : null;
  const staticAcc = latest ? latest.static.cumulative_accuracy * 100 : null;
  const adaptiveAcc = latest ? latest.adaptive.cumulative_accuracy * 100 : null;
  const onlineAcc = latest ? latest.online.cumulative_accuracy * 100 : null;
  const adaptiveGain =
    staticAcc !== null && adaptiveAcc !== null ? adaptiveAcc - staticAcc : null;
  const onlineGain =
    staticAcc !== null && onlineAcc !== null ? onlineAcc - staticAcc : null;

  const driftEvents: DriftEvent[] = useMemo(
    () =>
      chunks
        .filter((c) => c.drift.alert_reason !== null)
        .map((c) => ({
          chunk_idx: c.chunk_idx,
          start_row: c.start_row,
          end_row: c.end_row,
          reason: c.drift.alert_reason || "",
          retrained: c.drift.retrained,
          mean_ks: c.drift.mean_ks,
          static_acc: c.static.accuracy,
          adaptive_acc: c.adaptive.accuracy,
        }))
        .reverse(),
    [chunks]
  );

  const raceOption: echarts.EChartsOption = useMemo(() => {
    const labels = chunks.map((c) => `#${c.chunk_idx}`);
    const retrainLines = chunks
      .filter((c) => c.drift.retrained && c.drift.alert_reason)
      .map((c) => ({
        xAxis: `#${c.chunk_idx}`,
        name: c.drift.alert_reason || "Retrain",
      }));

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      legend: {
        top: 4,
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      grid: { left: 16, right: 20, top: 44, bottom: 16, containLabel: true },
      xAxis: {
        type: "category",
        data: labels,
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
        axisLabel: { color: "#E2E8F0", fontSize: 11 },
      },
      yAxis: {
        type: "value",
        min: 0.25,
        max: 1.0,
        axisLabel: {
          color: "#E2E8F0",
          formatter: (v: number) => `${Math.round(v * 100)}%`,
        },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.10)" } },
      },
      series: [
        {
          name: "Static RF (Baseline)",
          type: "line",
          smooth: 0.2,
          showSymbol: false,
          lineStyle: { width: 2.3, color: "#FB7185" },
          itemStyle: { color: "#FB7185" },
          data: chunks.map((c) => c.static.accuracy),
        },
        {
          name: "Adaptive RF (Drift-Triggered)",
          type: "line",
          smooth: 0.2,
          showSymbol: false,
          lineStyle: { width: 3.0, color: "#34D399" },
          itemStyle: { color: "#34D399" },
          areaStyle: {
            color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: "rgba(52, 211, 153, 0.26)" },
              { offset: 1, color: "rgba(52, 211, 153, 0.0)" },
            ]),
          },
          data: chunks.map((c) => c.adaptive.accuracy),
          markLine:
            retrainLines.length > 0
              ? {
                  symbol: ["none", "none"],
                  label: {
                    show: true,
                    formatter: "Retrain",
                    color: "#FBBF24",
                    fontSize: 10,
                  },
                  lineStyle: { color: "#FBBF24", type: "dashed", width: 1.4 },
                  data: retrainLines,
                }
              : undefined,
        },
        {
          name: "Online Learner (HAT)",
          type: "line",
          smooth: 0.2,
          showSymbol: false,
          lineStyle: { width: 2.4, color: "#38BDF8" },
          itemStyle: { color: "#38BDF8" },
          data: chunks.map((c) => c.online.accuracy),
        },
        {
          name: "Delayed-Label Est. (Static Conf.)",
          type: "line",
          smooth: 0.2,
          showSymbol: false,
          lineStyle: { width: 1.7, type: "dashed", color: "#CBD5E1" },
          itemStyle: { color: "#CBD5E1" },
          data: chunks.map((c) => c.static.estimated_accuracy),
        },
      ],
    };
  }, [chunks]);

  const ksTimelineOption: echarts.EChartsOption = useMemo(() => {
    const labels = chunks.map((c) => `#${c.chunk_idx}`);
    const features = dataset.feature_cols;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      legend: {
        top: 2,
        textStyle: { color: "#F8FAFC", fontSize: 11 },
      },
      grid: { left: 16, right: 16, top: 42, bottom: 16, containLabel: true },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        axisLabel: { color: "#E2E8F0", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.10)" } },
      },
      series: features.map((feat, idx) => ({
        name: feat,
        type: "line",
        smooth: 0.2,
        showSymbol: false,
        lineStyle: {
          width: 2.0,
          color: FEATURE_COLORS[idx % FEATURE_COLORS.length],
        },
        itemStyle: { color: FEATURE_COLORS[idx % FEATURE_COLORS.length] },
        data: chunks.map((c) => c.drift.feature_ks[feat] ?? 0),
        markLine:
          idx === 0
            ? {
                symbol: ["none", "none"],
                label: {
                  position: "insideEndTop",
                  formatter: `Trigger (${ksTrigger})`,
                  color: "#FB7185",
                  fontSize: 10,
                },
                lineStyle: { color: "#FB7185", type: "dashed" },
                data: [{ yAxis: ksTrigger }],
              }
            : undefined,
      })),
    };
  }, [chunks, dataset.feature_cols, ksTrigger]);

  const pcaOption: echarts.EChartsOption = useMemo(() => {
    const labels = chunks.map((c) => `#${c.chunk_idx}`);
    const threshold = chunks[0]?.drift.pca.threshold ?? 0;
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: "rgba(15, 23, 42, 0.92)",
        borderColor: "rgba(255, 255, 255, 0.25)",
        textStyle: { color: "#F8FAFC", fontSize: 12 },
      },
      grid: { left: 16, right: 16, top: 24, bottom: 16, containLabel: true },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { color: "#E2E8F0", fontSize: 10 },
        axisLine: { lineStyle: { color: "rgba(255,255,255,0.22)" } },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#E2E8F0", fontSize: 11 },
        splitLine: { lineStyle: { color: "rgba(255, 255, 255, 0.10)" } },
      },
      series: [
        {
          name: "PCA Reconstruction MSE",
          type: "line",
          smooth: 0.2,
          showSymbol: false,
          lineStyle: { width: 2.4, color: "#38BDF8" },
          areaStyle: { color: "rgba(56, 189, 248, 0.18)" },
          data: chunks.map((c) => c.drift.pca.reconstruction_mse),
          markLine:
            threshold > 0
              ? {
                  symbol: ["none", "none"],
                  label: {
                    position: "insideEndTop",
                    formatter: "PCA Threshold",
                    color: "#FBBF24",
                    fontSize: 10,
                  },
                  lineStyle: { color: "#FBBF24", type: "dashed" },
                  data: [{ yAxis: threshold }],
                }
              : undefined,
        },
      ],
    };
  }, [chunks]);

  return (
    <div className="space-y-5">
      {/* Control Bar */}
      <div className="glass-panel p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2.5">
          {status !== "streaming" && status !== "paused" ? (
            <button
              onClick={startLiveStream}
              className="btn-pill-primary inline-flex items-center gap-2 px-5 py-2 text-sm cursor-pointer"
            >
              <Play className="w-4 h-4 fill-current" />
              Start Live Stream
            </button>
          ) : (
            <>
              <button
                onClick={togglePause}
                className="btn-pill-primary inline-flex items-center gap-2 px-4 py-2 text-sm cursor-pointer"
              >
                {status === "streaming" ? (
                  <>
                    <Pause className="w-4 h-4" /> Pause
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4" /> Resume
                  </>
                )}
              </button>
              <button
                onClick={stopStream}
                className="btn-pill-secondary inline-flex items-center gap-1.5 px-4 py-2 text-sm text-rose-200 cursor-pointer"
              >
                <Square className="w-3.5 h-3.5 fill-current text-rose-300" /> Stop
              </button>
            </>
          )}

          <button
            onClick={handleInstantBatch}
            disabled={batchLoading}
            className="btn-pill-secondary inline-flex items-center gap-2 px-4 py-2 text-sm font-medium disabled:opacity-50 cursor-pointer"
          >
            <Zap className="w-4 h-4 text-sky-300" />
            {batchLoading ? "Running..." : "Instant Full Race"}
          </button>

          {savedRunId && (
            <a
              href={`${API_BASE}/api/runs/${savedRunId}/report?format=html`}
              target="_blank"
              rel="noreferrer"
              className="btn-pill-secondary inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium"
            >
              <FileDown className="w-4 h-4 text-emerald-300" />
              Audit Report #{savedRunId}
            </a>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-100">
          <div className="flex items-center gap-1.5">
            <FastForward className="w-3.5 h-3.5 text-slate-200" />
            <span>Speed:</span>
            {[
              { label: "1x", ms: 260 },
              { label: "3x", ms: 110 },
              { label: "10x", ms: 25 },
            ].map((sp) => (
              <button
                key={sp.label}
                onClick={() => changeSpeed(sp.ms)}
                className={`px-3 py-1 rounded-full cursor-pointer transition ${
                  speedMs === sp.ms
                    ? "bg-white/95 text-slate-900 font-semibold"
                    : "bg-slate-950/35 text-slate-100 border border-white/20 hover:bg-slate-950/55"
                }`}
              >
                {sp.label}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-1.5">
            <span>Chunk:</span>
            <input
              type="number"
              min={100}
              max={2000}
              step={100}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value) || 400)}
              className="glass-input w-20 px-3 py-1 text-center"
            />
          </label>

          <label className="flex items-center gap-1.5">
            <span>KS Trigger:</span>
            <input
              type="number"
              min={0.05}
              max={0.8}
              step={0.02}
              value={ksTrigger}
              onChange={(e) => setKsTrigger(Number(e.target.value) || 0.18)}
              className="glass-input w-16 px-2.5 py-1 text-center"
            />
          </label>
        </div>
      </div>

      {errorMsg && (
        <div className="glass-panel border-rose-300/40 px-4 py-3 text-sm text-rose-200">
          {errorMsg}
        </div>
      )}

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-panel p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-200/85 font-semibold">
            <span>Static Baseline RF</span>
            <Activity className="w-4 h-4 text-[#FB7185]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-white">
              {staticAcc !== null ? `${staticAcc.toFixed(2)}%` : "—"}
            </span>
            {latest && (
              <span className="text-xs text-slate-200/80">
                CBPE Est: {(latest.static.estimated_accuracy * 100).toFixed(1)}%
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-200/75">
            Trained once on initial reference window
          </p>
        </div>

        <div className="glass-panel p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-200/85 font-semibold">
            <span>Adaptive Retrain RF</span>
            <ShieldCheck className="w-4 h-4 text-[#34D399]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-[#34D399]">
              {adaptiveAcc !== null ? `${adaptiveAcc.toFixed(2)}%` : "—"}
            </span>
            {adaptiveGain !== null && (
              <span
                className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                  adaptiveGain >= 0
                    ? "bg-emerald-400/20 text-emerald-200 border border-emerald-300/35"
                    : "bg-rose-400/20 text-rose-200 border border-rose-300/35"
                }`}
              >
                {adaptiveGain >= 0 ? "+" : ""}
                {adaptiveGain.toFixed(2)}%
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-200/75">
            Purges stale history &amp; retrains on drift
          </p>
        </div>

        <div className="glass-panel p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-200/85 font-semibold">
            <span>Online Learner (HAT)</span>
            <RefreshCw className="w-4 h-4 text-[#38BDF8]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-[#38BDF8]">
              {onlineAcc !== null ? `${onlineAcc.toFixed(2)}%` : "—"}
            </span>
            {onlineGain !== null && (
              <span
                className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                  onlineGain >= 0
                    ? "bg-sky-400/20 text-sky-200 border border-sky-300/35"
                    : "bg-rose-400/20 text-rose-200 border border-rose-300/35"
                }`}
              >
                {onlineGain >= 0 ? "+" : ""}
                {onlineGain.toFixed(2)}%
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-slate-200/75">
            Hoeffding Adaptive Tree (sample-by-sample)
          </p>
        </div>

        <div className="glass-panel p-5">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-200/85 font-semibold">
            <span>Drift Alerts &amp; Retrains</span>
            <AlertTriangle className="w-4 h-4 text-[#FBBF24]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-[#FBBF24]">
              {latest
                ? `${latest.totals.drift_alerts} / ${latest.totals.retrains}`
                : "—"}
            </span>
            <span className="text-xs text-slate-200/80">
              {latest
                ? `Chunk ${latest.chunk_idx + 1}/${latest.total_chunks}`
                : "Ready"}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-200/75">
            {latest
              ? `${latest.totals.samples_processed.toLocaleString()} samples streamed`
              : "Click Start Live Stream to begin"}
          </p>
        </div>
      </div>

      {/* Main Model Race Chart */}
      <div className="glass-panel p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-base font-semibold text-white">
              Live Model Race — Accuracy Over Streaming Chunks
            </h2>
            <p className="text-xs text-slate-200/80">
              Comparing Static Baseline vs. ADWIN/KS-Triggered Retraining vs.
              Online Hoeffding Adaptive Tree ({dataset.name})
            </p>
          </div>
          <span
            className={`px-3 py-1 rounded-full text-xs font-semibold border ${
              status === "streaming"
                ? "border-emerald-300/50 bg-emerald-400/20 text-emerald-100 animate-pulse"
                : status === "completed"
                ? "border-white/35 bg-white/15 text-white"
                : "border-white/20 bg-slate-950/35 text-slate-200"
            }`}
          >
            {status.toUpperCase()}
          </span>
        </div>

        <div className="chart-well p-2">
          {chunks.length === 0 ? (
            <div className="h-[320px] flex flex-col items-center justify-center text-slate-200/90 text-sm">
              <p>
                Press <strong className="text-white">Start Live Stream</strong>{" "}
                for chunk-by-chunk WebSocket playback or{" "}
                <strong className="text-[#38BDF8]">Instant Full Race</strong>.
              </p>
            </div>
          ) : (
            <EChartBox option={raceOption} height={330} />
          )}
        </div>
      </div>

      {/* Bottom Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="glass-panel p-5 lg:col-span-7">
          <h3 className="text-sm font-semibold text-white">
            Feature Covariate Drift Timeline (KS Statistic vs. Reference)
          </h3>
          <p className="text-xs text-slate-200/80 mb-3">
            Tracks individual feature distribution distance (KS D) across chunks
          </p>
          <div className="chart-well p-2">
            {chunks.length === 0 ? (
              <div className="h-[260px] flex items-center justify-center text-xs text-slate-300">
                Waiting for stream chunks...
              </div>
            ) : (
              <EChartBox option={ksTimelineOption} height={265} />
            )}
          </div>
        </div>

        <div className="glass-panel p-5 lg:col-span-5 flex flex-col gap-4">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Multivariate PCA Reconstruction Error
            </h3>
            <p className="text-xs text-slate-200/80 mb-2">
              Detects joint feature-correlation shifts
            </p>
            <div className="chart-well p-2">
              {chunks.length === 0 ? (
                <div className="h-[135px] flex items-center justify-center text-xs text-slate-300">
                  Waiting for stream chunks...
                </div>
              ) : (
                <EChartBox option={pcaOption} height={145} />
              )}
            </div>
          </div>

          <div className="border-t border-white/15 pt-3 flex-1">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-200 mb-2">
              Drift Event Log ({driftEvents.length})
            </h4>
            <div className="max-h-36 overflow-y-auto space-y-2 pr-1">
              {driftEvents.length === 0 ? (
                <p className="text-xs text-slate-300/80">
                  No drift events triggered yet.
                </p>
              ) : (
                driftEvents.map((ev) => (
                  <div
                    key={`${ev.chunk_idx}-${ev.reason}`}
                    className="rounded-2xl border border-amber-300/35 bg-slate-950/35 px-3.5 py-2 text-xs"
                  >
                    <div className="flex items-center justify-between font-semibold text-[#FBBF24]">
                      <span>
                        Chunk #{ev.chunk_idx} ({ev.start_row.toLocaleString()}–
                        {ev.end_row.toLocaleString()})
                      </span>
                      <span>
                        {ev.retrained ? "Retrained" : "Alert Only"}
                      </span>
                    </div>
                    <div className="text-slate-100 mt-0.5">{ev.reason}</div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
