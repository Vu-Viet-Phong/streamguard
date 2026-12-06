"""FastAPI application: REST API + interactive WebSocket stream for StreamGuard."""
from __future__ import annotations

import asyncio
import io
import json
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from .db import (
    delete_experiment_run,
    get_experiment_run,
    init_db,
    list_experiment_runs,
    save_experiment_run,
)
from .engine.datasets import (
    compute_eda_summary,
    get_phase_specs,
    list_datasets,
    load_dataset,
    register_uploaded_csv,
)
from .engine.detectors import MultivariatePCADrift, compute_batch_feature_drift
from .engine.race import run_model_race, stream_model_race
from .report import render_html_audit_report
from .schemas import FeatureDriftRequest, ModelRaceRequest

app = FastAPI(
    title="StreamGuard API",
    version="1.0.0",
    description="Real-time ML Observability, Concept Drift Detection & Auto-Adaptation API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "streamguard"}


@app.get("/api/datasets")
def api_list_datasets() -> dict[str, Any]:
    return {"datasets": list_datasets()}


@app.get("/api/datasets/{dataset_id}/eda")
def api_dataset_eda(dataset_id: str) -> dict[str, Any]:
    try:
        return compute_eda_summary(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/inspect-csv")
async def api_inspect_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse an uploaded CSV header & sample values so the UI can map columns."""
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    columns = []
    for col in df.columns:
        is_num = bool(pd.api.types.is_numeric_dtype(df[col]))
        uniq = df[col].dropna().unique()[:5].tolist()
        columns.append(
            {
                "name": str(col),
                "is_numeric": is_num,
                "nunique": int(df[col].nunique()),
                "sample_values": [str(v) for v in uniq],
            }
        )
    return {"filename": file.filename, "row_count": int(len(df)), "columns": columns}


@app.post("/api/datasets/upload")
async def api_upload_csv(
    file: UploadFile = File(...),
    name: str = Form(...),
    target_col: str = Form(...),
    positive_label: str = Form("1"),
    feature_cols: str = Form(...),
    order_col: str = Form(""),
    chunk_size: int = Form(300),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        parsed_features = [c.strip() for c in json.loads(feature_cols)]
    except Exception:
        parsed_features = [c.strip() for c in feature_cols.split(",") if c.strip()]

    try:
        info = register_uploaded_csv(
            name=name,
            csv_bytes=raw,
            target_col=target_col,
            feature_cols=parsed_features,
            positive_label=positive_label,
            order_col=order_col or None,
            chunk_size=chunk_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"dataset": info.to_dict()}


@app.post("/api/analysis/feature-drift")
def api_feature_drift(req: FeatureDriftRequest) -> dict[str, Any]:
    """Deep-dive statistical drift comparison (KS + ECDF D-max + KDE + JS + Wasserstein + PSI + PCA)."""
    try:
        df, info = load_dataset(req.dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    phases = {p.id: p for p in get_phase_specs(req.dataset_id, row_count=len(df))}

    if req.ref_phase and req.ref_phase in phases:
        p_ref = phases[req.ref_phase]
        ref_start, ref_end = p_ref.start_idx, p_ref.end_idx
        ref_label = p_ref.label
    else:
        ref_start = req.ref_start or 0
        ref_end = req.ref_end or (len(df) // 3)
        ref_label = f"Rows [{ref_start:,}..{ref_end:,}]"

    if req.cur_phase and req.cur_phase in phases:
        p_cur = phases[req.cur_phase]
        cur_start, cur_end = p_cur.start_idx, p_cur.end_idx
        cur_label = p_cur.label
    else:
        cur_start = req.cur_start or (len(df) // 3)
        cur_end = req.cur_end or len(df)
        cur_label = f"Rows [{cur_start:,}..{cur_end:,}]"

    ref_df = df.iloc[ref_start:ref_end]
    cur_df = df.iloc[cur_start:cur_end]
    if len(ref_df) < 10 or len(cur_df) < 10:
        raise HTTPException(status_code=400, detail="Both reference and comparison windows need at least 10 rows.")

    uni = compute_batch_feature_drift(ref_df, cur_df, info.feature_cols, alpha=req.alpha, include_curves=True)
    pca = MultivariatePCADrift().fit(ref_df, info.feature_cols).score_chunk(cur_df)

    return {
        "dataset_id": req.dataset_id,
        "dataset_name": info.name,
        "reference": {"label": ref_label, "start_idx": ref_start, "end_idx": ref_end, "rows": int(len(ref_df))},
        "current": {"label": cur_label, "start_idx": cur_start, "end_idx": cur_end, "rows": int(len(cur_df))},
        "multivariate_pca": pca,
        **uni,
    }


@app.post("/api/analysis/race")
def api_run_race(req: ModelRaceRequest) -> dict[str, Any]:
    """Run full chronological Model Race and persist run to SQLite."""
    try:
        result = run_model_race(
            dataset_id=req.dataset_id,
            chunk_size=req.chunk_size,
            ref_chunks=req.ref_chunks,
            alpha=req.alpha,
            ks_trigger_threshold=req.ks_trigger_threshold,
            retrain_window_chunks=req.retrain_window_chunks,
            adwin_delta=req.adwin_delta,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    saved = save_experiment_run(result)
    return saved


@app.get("/api/runs")
def api_list_runs() -> dict[str, Any]:
    return {"runs": list_experiment_runs()}


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: int) -> dict[str, Any]:
    run = get_experiment_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run #{run_id} not found")
    return run


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: int) -> dict[str, bool]:
    if not delete_experiment_run(run_id):
        raise HTTPException(status_code=404, detail=f"Run #{run_id} not found")
    return {"deleted": True}


@app.get("/api/runs/{run_id}/report")
def api_export_report(run_id: int, format: str = "html") -> Any:
    run = get_experiment_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run #{run_id} not found")
    if format == "json":
        return JSONResponse(
            content=run,
            headers={"Content-Disposition": f'attachment; filename="streamguard_run_{run_id}.json"'},
        )
    html = render_html_audit_report(run)
    return HTMLResponse(
        content=html,
        headers={"Content-Disposition": f'inline; filename="streamguard_run_{run_id}.html"'},
    )


@app.websocket("/api/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    """Interactive live playback WebSocket supporting pause, resume, speed control, and auto-save."""
    await ws.accept()
    state = {"paused": False, "stopped": False, "speed_ms": 180}

    try:
        start_msg = await ws.receive_json()
        dataset_id = start_msg.get("dataset_id", "fintech_credit")
        state["speed_ms"] = int(start_msg.get("speed_ms", 180))

        chunk_size = start_msg.get("chunk_size")
        ref_chunks = start_msg.get("ref_chunks")
        alpha = float(start_msg.get("alpha", 0.05))
        ks_trigger = float(start_msg.get("ks_trigger_threshold", 0.18))
        retrain_win = int(start_msg.get("retrain_window_chunks", 4))
        adwin_delta = float(start_msg.get("adwin_delta", 0.002))

        _, info = load_dataset(dataset_id)
        await ws.send_json(
            {
                "type": "metadata",
                "dataset_id": dataset_id,
                "dataset_name": info.name,
                "feature_cols": info.feature_cols,
                "drift_annotations": info.drift_annotations,
            }
        )

        async def _control_listener() -> None:
            try:
                while not state["stopped"]:
                    cmd = await ws.receive_json()
                    action = cmd.get("action")
                    if action == "pause":
                        state["paused"] = True
                    elif action == "resume":
                        state["paused"] = False
                    elif action == "speed":
                        state["speed_ms"] = max(10, min(2000, int(cmd.get("speed_ms", 180))))
                    elif action == "stop":
                        state["stopped"] = True
            except WebSocketDisconnect:
                state["stopped"] = True
            except Exception:
                pass

        listener_task = asyncio.create_task(_control_listener())
        collected_chunks: list[dict[str, Any]] = []

        iterator = stream_model_race(
            dataset_id=dataset_id,
            chunk_size=chunk_size,
            ref_chunks=ref_chunks,
            alpha=alpha,
            ks_trigger_threshold=ks_trigger,
            retrain_window_chunks=retrain_win,
            adwin_delta=adwin_delta,
        )

        while True:
            while state["paused"] and not state["stopped"]:
                await asyncio.sleep(0.08)
            if state["stopped"]:
                break

            chunk = await asyncio.to_thread(next, iterator, None)
            if chunk is None:
                break

            collected_chunks.append(chunk)
            await ws.send_json({"type": "chunk", "data": chunk})
            await asyncio.sleep(state["speed_ms"] / 1000.0)

        listener_task.cancel()

        if collected_chunks and not state["stopped"]:
            last = collected_chunks[-1]
            static_cum = last["static"]["cumulative_accuracy"]
            adaptive_cum = last["adaptive"]["cumulative_accuracy"]
            online_cum = last["online"]["cumulative_accuracy"]
            drift_events = [
                {
                    "chunk_idx": c["chunk_idx"],
                    "start_row": c["start_row"],
                    "end_row": c["end_row"],
                    "reason": c["drift"]["alert_reason"],
                    "retrained": c["drift"]["retrained"],
                    "mean_ks": c["drift"]["mean_ks"],
                    "static_acc": c["static"]["accuracy"],
                    "adaptive_acc": c["adaptive"]["accuracy"],
                }
                for c in collected_chunks
                if c["drift"]["alert_reason"] is not None
            ]
            run_payload = {
                "dataset_id": dataset_id,
                "dataset_name": info.name,
                "feature_cols": info.feature_cols,
                "drift_annotations": info.drift_annotations,
                "config": {
                    "chunk_size": chunk_size or info.default_chunk_size,
                    "ref_chunks": ref_chunks or info.default_ref_chunks,
                    "alpha": alpha,
                    "ks_trigger_threshold": ks_trigger,
                    "retrain_window_chunks": retrain_win,
                    "adwin_delta": adwin_delta,
                },
                "summary": {
                    "total_chunks": len(collected_chunks),
                    "samples_evaluated": last["totals"]["samples_processed"],
                    "static_accuracy": static_cum,
                    "adaptive_accuracy": adaptive_cum,
                    "online_accuracy": online_cum,
                    "accuracy_gain_adaptive": round(adaptive_cum - static_cum, 4),
                    "accuracy_gain_online": round(online_cum - static_cum, 4),
                    "drift_alerts": last["totals"]["drift_alerts"],
                    "retrains": last["totals"]["retrains"],
                },
                "drift_events": drift_events,
                "chunks": collected_chunks,
            }
            saved = save_experiment_run(run_payload)
            await ws.send_json(
                {
                    "type": "complete",
                    "run_id": saved["id"],
                    "summary": saved["summary"],
                    "drift_events": saved["drift_events"],
                }
            )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass
