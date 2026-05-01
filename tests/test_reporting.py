from __future__ import annotations

from benchmark_engine.reporting.compare import comparison_table
from benchmark_engine.reporting.html import render_html
from benchmark_engine.reporting.markdown import render_markdown


def _result(score: float = 50.0) -> dict:
    return {
        "hardware": {
            "vendor": "CPU",
            "gpu_name": "CPU fallback",
            "driver_version": None,
            "vram_total_mb": None,
            "vram_free_mb": None,
            "vram_used_mb": None,
            "temperature_c": None,
            "power_draw_w": None,
        },
        "workloads": [
            {
                "name": "ai_inference",
                "status": "ok",
                "average_latency_ms": 1.0,
                "p95_latency_ms": 2.0,
                "throughput_per_sec": 10.0,
                "samples_per_sec": 20.0,
                "score": score,
            }
        ],
        "scores": {
            "raw_gpu_score": score,
            "ai_inference_score": score,
            "memory_score": score,
            "efficiency_score": score,
            "stability_score": score,
            "composite_score": score,
        },
        "warnings": [],
    }


def test_render_markdown_report() -> None:
    rendered = render_markdown(_result())
    assert "GreyNOC AI/GPU Benchmark Report" in rendered
    assert "environment-dependent" in rendered


def test_render_html_report() -> None:
    rendered = render_html(_result())
    assert "<html" in rendered
    assert "Composite Score" in rendered


def test_comparison_table() -> None:
    table = comparison_table(_result(40), _result(55))
    assert "composite_score" in table
    assert "+15.00" in table
