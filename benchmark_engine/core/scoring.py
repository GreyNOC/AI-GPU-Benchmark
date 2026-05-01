from __future__ import annotations

from statistics import mean

from benchmark_engine.core.models import HardwareInfo, ScoreBreakdown, WorkloadResult


def clamp_score(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)


def normalize(value: float, reference: float) -> float:
    if reference <= 0:
        return 0.0
    return clamp_score((value / reference) * 100.0)


def score_workload(result: WorkloadResult, reference_throughput: float, latency_target_ms: float) -> float:
    throughput_score = normalize(result.throughput_per_sec, reference_throughput)
    latency_score = normalize(latency_target_ms, max(result.p95_latency_ms, 0.001))
    return clamp_score((throughput_score * 0.65) + (latency_score * 0.35))


def compute_scores(workloads: list[WorkloadResult], hardware: HardwareInfo) -> ScoreBreakdown:
    by_name = {workload.name: workload for workload in workloads if workload.enabled}
    raw_scores = [
        workload.score
        for name, workload in by_name.items()
        if name in {"synthetic_matmul", "visual_gpu_stress"} and workload.status == "ok"
    ]
    raw_gpu_score = mean(raw_scores) if raw_scores else 0.0
    ai_scores = [
        workload.score
        for name, workload in by_name.items()
        if name in {"ai_inference", "llm_tokens", "image_model"} and workload.status == "ok"
    ]
    ai_inference_score = mean(ai_scores) if ai_scores else 0.0
    memory_score = by_name.get("memory_bandwidth", WorkloadResult("none", False, "cpu", "fp32", 0, 0, 0, 0, 0, 0)).score

    perf_per_watt = [w.performance_per_watt for w in workloads if w.performance_per_watt is not None]
    if perf_per_watt:
        efficiency_score = normalize(mean(perf_per_watt), 500.0)
    else:
        efficiency_score = 50.0 if hardware.power_draw_w is None else 0.0

    failed = sum(1 for workload in workloads if workload.enabled and workload.status != "ok")
    latency_spread = [workload.p99_latency_ms / max(workload.p50_latency_ms, 0.001) for workload in workloads if workload.enabled]
    spread_penalty = min(35.0, max(latency_spread, default=1.0) * 5.0)
    stability_score = clamp_score(100.0 - failed * 20.0 - spread_penalty)

    composite = (
        raw_gpu_score * 0.25
        + ai_inference_score * 0.35
        + memory_score * 0.20
        + efficiency_score * 0.10
        + stability_score * 0.10
    )

    return ScoreBreakdown(
        raw_gpu_score=clamp_score(raw_gpu_score),
        ai_inference_score=clamp_score(ai_inference_score),
        memory_score=clamp_score(memory_score),
        efficiency_score=clamp_score(efficiency_score),
        stability_score=clamp_score(stability_score),
        composite_score=clamp_score(composite),
    )
