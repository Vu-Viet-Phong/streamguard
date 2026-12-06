"""FastAPI REST + WebSocket + Registry + Ingest + Alerts integration tests."""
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
    assert {"elec2", "fintech_credit", "iot_sensor", "elec2_regression"}.issubset(ids)


def test_eda_and_feature_drift_with_categorical() -> None:
    eda_res = client.get("/api/datasets/elec2/eda")
    assert eda_res.status_code == 200
    assert len(eda_res.json()["quality_alerts"]) >= 2

    drift_res = client.post(
        "/api/analysis/feature-drift",
        json={"dataset_id": "elec2", "ref_phase": "phase_1", "cur_phase": "phase_2", "alpha": 0.05},
    )
    assert drift_res.status_code == 200
    payload = drift_res.json()
    assert payload["total_features"] == 6
    assert len(payload["categorical_features"]) == 1
    assert payload["categorical_features"][0]["feature"] == "day"


def test_race_registry_rollback_and_report_export() -> None:
    race_res = client.post(
        "/api/analysis/race",
        json={"dataset_id": "fintech_credit", "chunk_size": 1000, "ref_chunks": 4},
    )
    assert race_res.status_code == 200
    run = race_res.json()
    run_id = run["id"]
    assert run["summary"]["adaptive_accuracy"] > run["summary"]["static_accuracy"]

    models_res = client.get("/api/models?dataset_id=fintech_credit")
    assert models_res.status_code == 200
    versions = models_res.json()["versions"]
    assert len(versions) >= 1
    first_id = versions[-1]["id"]

    rb_res = client.post(f"/api/models/{first_id}/rollback")
    assert rb_res.status_code == 200
    assert rb_res.json()["version"]["is_active"] is True

    html_res = client.get(f"/api/runs/{run_id}/report?format=html")
    assert html_res.status_code == 200
    assert "Root-Cause Attribution" in html_res.text

    assert client.delete(f"/api/runs/{run_id}").status_code == 200


def test_embedding_drift_endpoint() -> None:
    presets = client.get("/api/embeddings/presets")
    assert presets.status_code == 200
    p = presets.json()["presets"][0]

    res = client.post(
        "/api/embeddings/drift",
        json={"reference_texts": p["reference_texts"], "current_texts": p["current_texts"], "alpha": 0.05},
    )
    assert res.status_code == 200
    assert res.json()["drift_detected"] is True


def test_live_ingest_and_webhook_alerts() -> None:
    cfg_res = client.post(
        "/api/alerts/configs",
        json={"name": "DryRun Discord", "channel": "discord", "webhook_url": "dry-run://local"},
    )
    assert cfg_res.status_code == 200
    cfg_id = cfg_res.json()["config"]["id"]

    test_alert = client.post("/api/alerts/test", json={"dataset_id": "fintech_credit"})
    assert test_alert.status_code == 200
    assert test_alert.json()["deliveries"][0]["status"] == "simulated"

    client.post("/api/ingest/iot_sensor/reset")
    batch = [
        {
            "vibration": 5.0,
            "temperature": 4.0,
            "pressure": -2.0,
            "rpm_norm": 1.5,
            "voltage": 2.0,
            "acoustic_db": -1.5,
            "target": 1,
        }
        for _ in range(25)
    ]
    ing = client.post("/api/ingest/iot_sensor", json={"records": batch})
    assert ing.status_code == 200
    assert ing.json()["ingested"] == 25
    assert ing.json()["batch_alert"] is not None

    client.delete(f"/api/alerts/configs/{cfg_id}")


def test_websocket_live_stream() -> None:
    with client.websocket_connect("/api/ws/stream") as ws:
        ws.send_json({"dataset_id": "iot_sensor", "chunk_size": 1500, "ref_chunks": 4, "speed_ms": 10})
        meta = ws.receive_json()
        assert meta["type"] == "metadata"
        run_id = None
        for _ in range(30):
            msg = ws.receive_json()
            if msg["type"] == "complete":
                run_id = msg["run_id"]
                break
        assert run_id is not None
    client.delete(f"/api/runs/{run_id}")
