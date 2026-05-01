from __future__ import annotations

from html import escape
from typing import Any


def render_html(result: dict[str, Any]) -> str:
    hardware = result["hardware"]
    scores = result["scores"]
    workload_rows = "\n".join(
        "<tr>"
        f"<td>{escape(str(workload['name']))}</td>"
        f"<td>{escape(str(workload['status']))}</td>"
        f"<td>{workload['average_latency_ms']}</td>"
        f"<td>{workload['p95_latency_ms']}</td>"
        f"<td>{workload['throughput_per_sec']}</td>"
        f"<td>{workload.get('tokens_per_sec') or '-'}</td>"
        f"<td>{workload['samples_per_sec']}</td>"
        f"<td>{workload['score']}</td>"
        "</tr>"
        for workload in result["workloads"]
    )
    warnings = "".join(f"<li>{escape(item)}</li>" for item in result.get("warnings", [])) or "<li>None</li>"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>GreyNOC AI/GPU Benchmark Report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 32px; color: #172033; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #d8dee9; padding: 8px; text-align: left; }}
    th {{ background: #eef2f7; }}
    .score {{ display: inline-block; padding: 12px 16px; background: #0f766e; color: white; border-radius: 8px; }}
    .note {{ color: #5b6472; }}
  </style>
</head>
<body>
  <h1>GreyNOC AI/GPU Benchmark Report</h1>
  <p class="note">Benchmark scores are environment-dependent and should not be treated as universal hardware rankings.</p>
  <h2 class="score">Composite Score: {scores['composite_score']}</h2>
  <h2>Hardware</h2>
  <ul>
    <li>Vendor: {escape(str(hardware['vendor']))}</li>
    <li>Device: {escape(str(hardware['gpu_name']))}</li>
    <li>Driver: {escape(str(hardware.get('driver_version') or 'unavailable'))}</li>
    <li>VRAM total/free/used MB: {hardware.get('vram_total_mb')}/{hardware.get('vram_free_mb')}/{hardware.get('vram_used_mb')}</li>
    <li>Power draw W: {hardware.get('power_draw_w') or 'unavailable'}</li>
  </ul>
  <h2>Score Breakdown</h2>
  <ul>
    <li>Raw GPU: {scores['raw_gpu_score']}</li>
    <li>AI inference: {scores['ai_inference_score']}</li>
    <li>Memory: {scores['memory_score']}</li>
    <li>Efficiency: {scores['efficiency_score']}</li>
    <li>Stability: {scores['stability_score']}</li>
  </ul>
  <h2>Workloads</h2>
  <table>
    <thead><tr><th>Workload</th><th>Status</th><th>Avg latency ms</th><th>p95 ms</th><th>Throughput/sec</th><th>Tokens/sec</th><th>Samples/sec</th><th>Score</th></tr></thead>
    <tbody>{workload_rows}</tbody>
  </table>
  <h2>Warnings</h2>
  <ul>{warnings}</ul>
</body>
</html>
"""
