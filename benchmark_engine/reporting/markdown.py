from __future__ import annotations

from typing import Any


def render_markdown(result: dict[str, Any]) -> str:
    hardware = result["hardware"]
    scores = result["scores"]
    rows = [
        "| Workload | Status | Avg latency ms | p95 ms | Throughput/sec | Tokens/sec | Samples/sec | Score |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for workload in result["workloads"]:
        rows.append(
            f"| {workload['name']} | {workload['status']} | {workload['average_latency_ms']} | "
            f"{workload['p95_latency_ms']} | {workload['throughput_per_sec']} | "
            f"{workload.get('tokens_per_sec') or '-'} | {workload['samples_per_sec']} | {workload['score']} |"
        )
    warnings = "\n".join(f"- {item}" for item in result.get("warnings", [])) or "- None"
    return f"""# GreyNOC AI/GPU Benchmark Report

Benchmark scores are environment-dependent and should not be treated as universal hardware rankings.

## Hardware

- Vendor: {hardware['vendor']}
- Device: {hardware['gpu_name']}
- Driver: {hardware.get('driver_version') or 'unavailable'}
- VRAM total/free/used MB: {hardware.get('vram_total_mb')}/{hardware.get('vram_free_mb')}/{hardware.get('vram_used_mb')}
- Temperature C: {hardware.get('temperature_c') or 'unavailable'}
- Power draw W: {hardware.get('power_draw_w') or 'unavailable'}

## Scores

- Raw GPU score: {scores['raw_gpu_score']}
- AI inference score: {scores['ai_inference_score']}
- Memory score: {scores['memory_score']}
- Efficiency score: {scores['efficiency_score']}
- Stability score: {scores['stability_score']}
- Composite score: {scores['composite_score']}

## Workloads

{chr(10).join(rows)}

## Warnings

{warnings}
"""
