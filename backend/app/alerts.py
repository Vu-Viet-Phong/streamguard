"""Webhook alerting dispatcher for Discord, Slack, and generic JSON endpoints."""
from __future__ import annotations

from typing import Any

import httpx

from .db import list_alert_configs, record_alert_delivery


def _build_payload(channel: str, title: str, message: str, dataset_id: str) -> dict[str, Any]:
    if channel == "discord":
        return {
            "username": "StreamGuard Drift Monitor",
            "embeds": [
                {
                    "title": title,
                    "description": message,
                    "color": 16426522,
                    "footer": {"text": f"StreamGuard • Dataset: {dataset_id}"},
                }
            ],
        }
    if channel == "slack":
        return {
            "text": f"*{title}* (`{dataset_id}`)\n{message}",
        }
    return {
        "source": "streamguard",
        "dataset_id": dataset_id,
        "title": title,
        "message": message,
    }


def dispatch_drift_alert(dataset_id: str, title: str, message: str) -> list[dict[str, Any]]:
    """Send drift notification to all enabled webhook configs and persist delivery audit."""
    configs = [c for c in list_alert_configs() if c["enabled"]]
    deliveries: list[dict[str, Any]] = []

    if not configs:
        # Always log local internal audit entry even when no external webhook is registered
        deliveries.append(
            record_alert_delivery(
                config_name="Internal Audit Feed",
                channel="internal",
                dataset_id=dataset_id,
                title=title,
                message=message,
                status="simulated",
                http_code=None,
            )
        )
        return deliveries

    for cfg in configs:
        url = cfg["webhook_url"].strip()
        channel = cfg["channel"]
        if url.startswith("dry-run://") or url.startswith("demo://"):
            deliveries.append(
                record_alert_delivery(
                    config_name=cfg["name"],
                    channel=channel,
                    dataset_id=dataset_id,
                    title=title,
                    message=message,
                    status="simulated",
                    http_code=200,
                )
            )
            continue

        payload = _build_payload(channel, title, message, dataset_id)
        try:
            resp = httpx.post(url, json=payload, timeout=4.0)
            ok = 200 <= resp.status_code < 300
            deliveries.append(
                record_alert_delivery(
                    config_name=cfg["name"],
                    channel=channel,
                    dataset_id=dataset_id,
                    title=title,
                    message=message,
                    status="sent" if ok else "failed",
                    http_code=resp.status_code,
                )
            )
        except Exception:
            deliveries.append(
                record_alert_delivery(
                    config_name=cfg["name"],
                    channel=channel,
                    dataset_id=dataset_id,
                    title=title,
                    message=message,
                    status="failed",
                    http_code=None,
                )
            )
    return deliveries
