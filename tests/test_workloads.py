from __future__ import annotations

from benchmark_engine.core.models import BenchmarkConfig, HardwareInfo, WorkloadConfig
from benchmark_engine.workloads.ai import LLMTokenWorkload
from benchmark_engine.workloads.visual import OpenGLVisualStressWindow, TkVisualStressWindow, VisualGpuStressWorkload


def test_llm_token_workload_reports_tokens_per_second() -> None:
    config = BenchmarkConfig(device="cpu", warmup_runs=0, benchmark_runs=1, batch_sizes=[1], precision="fp32")
    workload = LLMTokenWorkload(WorkloadConfig(enabled=True, timeout_seconds=5, size=16))

    result = workload.run(config, HardwareInfo())

    assert result.status == "ok"
    assert result.tokens_per_sec is not None
    assert result.tokens_per_sec > 0


def test_visual_stress_window_type_is_importable() -> None:
    assert OpenGLVisualStressWindow.__name__ == "OpenGLVisualStressWindow"
    assert TkVisualStressWindow.__name__ == "TkVisualStressWindow"


def test_visual_gpu_stress_workload_runs_bounded_cpu_path() -> None:
    config = BenchmarkConfig(device="cpu", warmup_runs=0, benchmark_runs=1, batch_sizes=[1], precision="fp32")
    workload = VisualGpuStressWorkload(WorkloadConfig(enabled=True, timeout_seconds=5, size=128, iterations=2))

    result = workload.run(config, HardwareInfo())

    assert result.status == "ok"
    assert result.samples_per_sec > 0
    assert result.details["backend"] == "cpu_fallback"
