"""Standalone HTML Drift Audit Report generator."""
from __future__ import annotations

from html import escape
from typing import Any


def render_html_audit_report(run: dict[str, Any]) -> str:
    """Render a clean, printable HTML Drift & Model Adaptation Audit Report."""
    s = run["summary"]
    cfg = run["config"]
    events = run.get("drift_events", [])

    gain_adapt = s["accuracy_gain_adaptive"] * 100
    gain_online = s["accuracy_gain_online"] * 100

    event_rows = "".join(
        f"""
        <tr>
            <td>Chunk #{e['chunk_idx']}</td>
            <td>{e['start_row']:,} – {e['end_row']:,}</td>
            <td>{escape(str(e['reason']))}</td>
            <td>{'Yes' if e['retrained'] else 'No'}</td>
            <td>{e['mean_ks']:.4f}</td>
            <td>{e['static_acc']*100:.2f}%</td>
            <td>{e['adaptive_acc']*100:.2f}%</td>
        </tr>
        """
        for e in events
    )
    if not event_rows:
        event_rows = "<tr><td colspan='7'>No drift alerts were triggered during this stream.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>StreamGuard Drift Audit Report — {escape(run['dataset_name'])}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; margin: 40px auto; max-width: 960px; line-height: 1.5; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #475569; font-size: 14px; margin-bottom: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }}
    .card {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; background: #f8fafc; }}
    .card-label {{ font-size: 12px; text-transform: uppercase; color: #64748b; font-weight: 600; }}
    .card-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    .pos {{ color: #059669; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    @media print {{ body {{ margin: 16px; }} }}
  </style>
</head>
<body>
  <h1>StreamGuard — Concept Drift Audit Report</h1>
  <div class="meta">
    Run #{run.get('id', 'Live')} &bull; Dataset: <strong>{escape(run['dataset_name'])}</strong> ({escape(run['dataset_id'])})
    &bull; Generated: {escape(str(run.get('created_at', '')))}
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-label">Static Baseline Acc</div>
      <div class="card-val">{s['static_accuracy']*100:.2f}%</div>
    </div>
    <div class="card">
      <div class="card-label">Adaptive Retrain Acc</div>
      <div class="card-val class='pos'">{s['adaptive_accuracy']*100:.2f}% <span style="font-size:14px;color:#059669;">({gain_adapt:+.2f}%)</span></div>
    </div>
    <div class="card">
      <div class="card-label">Online HAT Acc</div>
      <div class="card-val">{s['online_accuracy']*100:.2f}% <span style="font-size:14px;color:#0284c7;">({gain_online:+.2f}%)</span></div>
    </div>
    <div class="card">
      <div class="card-label">Drift Alerts / Retrains</div>
      <div class="card-val">{s['drift_alerts']} / {s['retrains']}</div>
    </div>
  </div>

  <h2>Experiment Configuration</h2>
  <p>
    <strong>Chunk Size:</strong> {cfg['chunk_size']} &bull;
    <strong>Reference Chunks:</strong> {cfg['ref_chunks']} &bull;
    <strong>KS Alpha (&alpha;):</strong> {cfg['alpha']} &bull;
    <strong>KS Trigger:</strong> {cfg['ks_trigger_threshold']} &bull;
    <strong>ADWIN &delta;:</strong> {cfg['adwin_delta']} &bull;
    <strong>Samples Evaluated:</strong> {s['samples_evaluated']:,}
  </p>

  <h2>Detected Drift Events &amp; Adaptation Log</h2>
  <table>
    <thead>
      <tr>
        <th>Chunk</th>
        <th>Row Range</th>
        <th>Trigger Reason</th>
        <th>Retrained</th>
        <th>Mean KS</th>
        <th>Static Acc</th>
        <th>Adaptive Acc</th>
      </tr>
    </thead>
    <tbody>
      {event_rows}
    </tbody>
  </table>
</body>
</html>
"""
