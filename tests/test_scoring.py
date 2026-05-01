from __future__ import annotations

from benchmark_engine.core.models import HardwareInfo, WorkloadResult
from benchmark_engine.core.scoring import compute_scores, normalize


def test_normalize_clamps_to_100() -> None:
    assert normalize(200, 100) == 100.0
    assert normalize(50, 100) == 50.0


def test_compute_scores_weighted_composite() -> None:
    workloads = [
        WorkloadResult("synthetic_matmul", True, "cpu", "fp32", 1, 1, 1, 1, 1, 1, score=80),
        WorkloadResult("ai_inference", True, "cpu", "fp32", 1, 1, 1, 1, 1, 1, score=60),
        WorkloadResult("memory_bandwidth", True, "cpu", "fp32", 1, 1, 1, 1, 1, 1, score=70),
    ]

    scores = compute_scores(workloads, HardwareInfo())

    assert scores.raw_gpu_score == 80
    assert scores.ai_inference_score == 60
    assert scores.memory_score == 70
    assert 0 <= scores.composite_score <= 100
