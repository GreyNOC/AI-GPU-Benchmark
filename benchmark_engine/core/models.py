from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

DevicePreference = Literal["auto", "cuda", "rocm", "cpu"]
Precision = Literal["fp32", "fp16", "bf16", "int8"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class WorkloadConfig:
    enabled: bool = True
    timeout_seconds: float = 30.0
    size: int = 512
    iterations: int | None = None


@dataclass(slots=True)
class BenchmarkConfig:
    device: DevicePreference = "auto"
    warmup_runs: int = 2
    benchmark_runs: int = 5
    batch_sizes: list[int] = field(default_factory=lambda: [1, 4, 8])
    precision: Precision = "fp32"
    output_dir: str = "results"
    workloads: dict[str, WorkloadConfig] = field(default_factory=dict)


@dataclass(slots=True)
class HardwareInfo:
    vendor: str = "CPU"
    gpu_name: str = "CPU fallback"
    driver_version: str | None = None
    cuda_available: bool = False
    rocm_available: bool = False
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    vram_used_mb: int | None = None
    temperature_c: float | None = None
    power_draw_w: float | None = None
    source: str = "fallback"


@dataclass(slots=True)
class WorkloadResult:
    name: str
    enabled: bool
    device: str
    precision: str
    average_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    throughput_per_sec: float
    samples_per_sec: float
    tokens_per_sec: float | None = None
    vram_peak_mb: int | None = None
    power_draw_w: float | None = None
    performance_per_watt: float | None = None
    score: float = 0.0
    status: str = "ok"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ScoreBreakdown:
    raw_gpu_score: float
    ai_inference_score: float
    memory_score: float
    efficiency_score: float
    stability_score: float
    composite_score: float


@dataclass(slots=True)
class BenchmarkSuiteResult:
    engine: str
    version: str
    started_at: str
    finished_at: str
    config: dict[str, Any]
    hardware: HardwareInfo
    workloads: list[WorkloadResult]
    scores: ScoreBreakdown
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BenchmarkResult = BenchmarkSuiteResult
