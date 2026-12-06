"""FastAPI REST + WebSocket integration tests for StreamGuard."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_and_datasets() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    ds_res = client.get("/api/datasets")
    assert ds_res.status_code == 200
    ids = {d["id"] for d in ds_res.json()["datasets"]}
    assert {"elec2", "fintech_credit", "iot_sensor"}.issubset(ids)


def test_eda_and_feature_drift_endpoints() -> None:
    eda_res = client.get("/api/datasets/elec2/eda")
    assert eda_res.status_code == 200
    eda = eda_res.json()
    assert eda["dataset"]["row_count"] == 45312
    assert len(eda["quality_alerts"]) >= 2

    drift_res = client.post(
        "/api/analysis/feature-drift",
        json={"dataset_id": "elec2", "ref_phase": "phase_1", "cur_phase": "phase_2", "alpha": 0.05},
    )
    assert drift_res.status_code == 200
    payload = drift_res.json()
    assert payload["total_features"] == 6
    assert payload["drifted_features"] >= 1
    assert "d_max" in payload["features"][0]
    assert "ecdf_points" in payload["features"][0]


def test_race_persistence_and_report_export() -> None:
    race_res = client.post(
        "/api/analysis/race",
        json={"dataset_id": "fintech_credit", "chunk_size": 1000, "ref_chunks": 4},
    )
    assert race_res.status_code == 200
    run = race_res.json()
    run_id = run["id"]
    assert run["summary"]["adaptive_accuracy"] > run["summary"]["static_accuracy"]

    runs_res = client.get("/api/runs")
    assert runs_res.status_code == 200
    assert any(r["id"] == run_id for r in runs_res.json()["runs"])

    html_res = client.get(f"/api/runs/{run_id}/report?format=html")
    assert html_res.status_code == 200
    assert "StreamGuard — Concept Drift Audit Report" in html_res.text

    del_res = client.delete(f"/api/runs/{run_id}")
    assert del_res.status_code == 200


def test_websocket_live_stream() -> None:
    with client.websocket_connect("/api/ws/stream") as ws:
        ws.send_json(
            {
                "dataset_id": "iot_sensor",
                "chunk_size": 1500,
                "ref_chunks": 4,
                "speed_ms": 10,
            }
        )
        meta = ws.receive_json()
        assert meta["type"] == "metadata"
        assert meta["dataset_id"] == "iot_sensor"

        saw_chunk = False
        saw_complete = False
        run_id = None
        for _ in range(30):
            msg = ws.receive_json()
            if msg["type"] == "chunk":
                saw_chunk = True
            elif msg["type"] == "complete":
                saw_complete = True
                run_id = msg["run_id"]
                break

        assert saw_chunk
        assert saw_complete
        assert run_id is not None

    # Clean up test run from SQLite
    client.delete(f"/api/runs/{run_id}")
