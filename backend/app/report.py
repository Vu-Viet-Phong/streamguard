"""Standalone HTML Drift Audit Report generator (Classification & Regression)."""
from __future__ import annotations

from html import escape
from typing import Any


def render_html_audit_report(run: dict[str, Any]) -> str:
    """Render a clean, printable HTML Drift, Root-Cause & Champion-Challenger Audit Report."""
    s = run["summary"]
    cfg = run["config"]
    events = run.get("drift_events", [])
    challengers = run.get("challenger_events", [])
    root_cause = run.get("root_cause", [])
    is_reg = run.get("task_type") == "regression"

    if is_reg:
        m_label = "RMSE"
        v_static = f"{s['static_rmse']:.5f}"
        v_adapt = f"{s['adaptive_rmse']:.5f}"
        v_online = f"{s['online_rmse']:.5f}"
        g_adapt = f"({-s['rmse_reduction_adaptive']:+.5f})"
        g_online = f"({-s['rmse_reduction_online']:+.5f})"
    else:
        m_label = "Accuracy"
        v_static = f"{s['static_accuracy']*100:.2f}%"
        v_adapt = f"{s['adaptive_accuracy']*100:.2f}%"
        v_online = f"{s['online_accuracy']*100:.2f}%"
        g_adapt = f"({s['accuracy_gain_adaptive']*100:+.2f}%)"
        g_online = f"({s['accuracy_gain_online']*100:+.2f}%)"

    event_rows = "".join(
        f"""
        <tr>
            <td>Chunk #{e['chunk_idx']}</td>
            <td>{e['start_row']:,} – {e['end_row']:,}</td>
            <td>{escape(str(e['reason']))}</td>
            <td>{'Yes' if e['retrained'] else 'No'}</td>
            <td>{e['mean_ks']:.4f}</td>
            <td>{e['static_acc']:.4f}</td>
            <td>{e['adaptive_acc']:.4f}</td>
        </tr>
        """
        for e in events
    ) or "<tr><td colspan='7'>No drift alerts were triggered during this stream.</td></tr>"

    rc_rows = "".join(
        f"""
        <tr>
            <td>{escape(r['feature'])}</td>
            <td>{r['impact_score']:.4f}</td>
            <td>{r['pearson_r']:+.4f}</td>
            <td>{r['spearman_r']:+.4f}</td>
            <td>{r['max_ks']:.4f}</td>
        </tr>
        """
        for r in root_cause
    ) or "<tr><td colspan='5'>Insufficient chunks for root-cause ranking.</td></tr>"

    chal_rows = "".join(
        f"""
        <tr>
            <td>Chunk #{c['chunk_idx']}</td>
            <td>{escape(c['decision'].upper())}</td>
            <td>{escape(c['version'])}</td>
            <td>{c['champion_score']}</td>
            <td>{c['challenger_score']}</td>
            <td>{escape(c['trigger_reason'])}</td>
        </tr>
        """
        for c in challengers
    ) or "<tr><td colspan='6'>No shadow Challenger evaluations occurred.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>StreamGuard Drift Audit Report — {escape(run['dataset_name'])}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; margin: 40px auto; max-width: 980px; line-height: 1.5; }}
    h1 {{ margin-bottom: 4px; }}
    .meta {{ color: #475569; font-size: 14px; margin-bottom: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }}
    .card {{ border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; background: #f8fafc; }}
    .card-label {{ font-size: 12px; text-transform: uppercase; color: #64748b; font-weight: 600; }}
    .card-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; margin-bottom: 24px; font-size: 13px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    @media print {{ body {{ margin: 16px; }} }}
  </style>
</head>
<body>
  <h1>StreamGuard — Concept Drift Audit Report</h1>
  <div class="meta">
    Run #{run.get('id', 'Live')} &bull; Dataset: <strong>{escape(run['dataset_name'])}</strong> ({escape(run['dataset_id'])})
    &bull; Task: <strong>{escape(run.get('task_type', 'classification'))}</strong>
    &bull; Generated: {escape(str(run.get('created_at', '')))}
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-label">Static Baseline ({m_label})</div>
      <div class="card-val">{v_static}</div>
    </div>
    <div class="card">
      <div class="card-label">Adaptive Champion ({m_label})</div>
      <div class="card-val">{v_adapt} <span style="font-size:13px;color:#059669;">{g_adapt}</span></div>
    </div>
    <div class="card">
      <div class="card-label">Online HAT ({m_label})</div>
      <div class="card-val">{v_online} <span style="font-size:13px;color:#0284c7;">{g_online}</span></div>
    </div>
    <div class="card">
      <div class="card-label">Alerts / Promoted / Rejected</div>
      <div class="card-val">{s['drift_alerts']} / {s.get('challengers_promoted', 0)} / {s.get('challengers_rejected', 0)}</div>
    </div>
  </div>

  <h2>Root-Cause Attribution (Drift-to-Error Correlation)</h2>
  <table>
    <thead>
      <tr><th>Feature</th><th>Impact Score</th><th>Pearson r</th><th>Spearman r</th><th>Max KS D</th></tr>
    </thead>
    <tbody>{rc_rows}</tbody>
  </table>

  <h2>Champion–Challenger Decisions</h2>
  <table>
    <thead>
      <tr><th>Chunk</th><th>Decision</th><th>Version</th><th>Champion</th><th>Challenger</th><th>Trigger Reason</th></tr>
    </thead>
    <tbody>{chal_rows}</tbody>
  </table>

  <h2>Detected Drift Events</h2>
  <table>
    <thead>
      <tr><th>Chunk</th><th>Row Range</th><th>Trigger Reason</th><th>Retrained</th><th>Mean KS</th><th>Static</th><th>Adaptive</th></tr>
    </thead>
    <tbody>{event_rows}</tbody>
  </table>
</body>
</html>
"""
