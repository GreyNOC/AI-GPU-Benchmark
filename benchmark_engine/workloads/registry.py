from __future__ import annotations

from benchmark_engine.core.models import WorkloadConfig
from benchmark_engine.workloads.ai import AIInferenceWorkload, ImageModelProbeWorkload, LLMTokenWorkload
from benchmark_engine.workloads.base import BenchmarkWorkload
from benchmark_engine.workloads.memory import MemoryBandwidthWorkload
from benchmark_engine.workloads.synthetic import SyntheticMatmulWorkload
from benchmark_engine.workloads.visual import VisualGpuStressWorkload

WORKLOADS: dict[str, type[BenchmarkWorkload]] = {
    "synthetic_matmul": SyntheticMatmulWorkload,
    "memory_bandwidth": MemoryBandwidthWorkload,
    "ai_inference": AIInferenceWorkload,
    "llm_tokens": LLMTokenWorkload,
    "image_model": ImageModelProbeWorkload,
    "visual_gpu_stress": VisualGpuStressWorkload,
}


def build_workload(name: str, config: WorkloadConfig) -> BenchmarkWorkload:
    workload_type = WORKLOADS[name]
    return workload_type(config)
