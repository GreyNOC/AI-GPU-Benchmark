from __future__ import annotations

import logging
from pathlib import Path

from benchmark_engine.core.config import BenchmarkConfig, config_to_dict
from benchmark_engine.core.io import write_json
from benchmark_engine.core.models import BenchmarkSuiteResult, utc_now_iso
from benchmark_engine.core.scoring import compute_scores
from benchmark_engine.hardware.detection import detect_hardware
from benchmark_engine.reporting.markdown import render_markdown
from benchmark_engine.reporting.html import render_html
from benchmark_engine.workloads.registry import WORKLOADS, build_workload

LOGGER = logging.getLogger(__name__)


def run_benchmarks(config: BenchmarkConfig) -> BenchmarkSuiteResult:
    started_at = utc_now_iso()
    hardware = detect_hardware(config.device)
    LOGGER.info("Detected hardware: %s via %s", hardware.gpu_name, hardware.source)

    warnings: list[str] = []
    if hardware.source == "cpu":
        warnings.append("GPU tools were unavailable or no supported GPU was detected; CPU fallback mode was used.")
    if config.precision != "fp32" and not (hardware.cuda_available or hardware.rocm_available):
        warnings.append(f"Precision {config.precision} requested, but CPU fallback may use fp32-compatible operations.")

    workload_results = []
    for name, workload_config in config.workloads.items():
        if name not in WORKLOADS:
            LOGGER.warning("Unknown workload %s ignored", name)
            warnings.append(f"Unknown workload ignored: {name}")
            continue
        workload = build_workload(name, workload_config)
        LOGGER.info("Running workload %s", name)
        workload_results.append(workload.run(config, hardware))

    scores = compute_scores(workload_results, hardware)
    return BenchmarkSuiteResult(
        engine="GreyNOC AI/GPU Benchmark Engine",
        version="0.1.0",
        started_at=started_at,
        finished_at=utc_now_iso(),
        config=config_to_dict(config),
        hardware=hardware,
        workloads=workload_results,
        scores=scores,
        warnings=warnings,
    )


def write_result_bundle(result: BenchmarkSuiteResult, output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path = write_json(root / "latest.json", result.to_dict())
    markdown_path = root / "latest.md"
    markdown_path.write_text(render_markdown(result.to_dict()), encoding="utf-8")
    html_path = root / "latest.html"
    html_path.write_text(render_html(result.to_dict()), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path, "html": html_path}
