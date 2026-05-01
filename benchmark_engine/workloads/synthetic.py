from __future__ import annotations

import random

from benchmark_engine.core.models import BenchmarkConfig, HardwareInfo
from benchmark_engine.core.scoring import score_workload
from benchmark_engine.workloads.base import BenchmarkWorkload


class SyntheticMatmulWorkload(BenchmarkWorkload):
    name = "synthetic_matmul"

    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        torch = _try_torch()
        size = max(32, min(self.config.size, 2048))
        if torch is not None and _torch_cuda_available(torch) and hardware.cuda_available and suite_config.device in ("auto", "cuda"):
            device = torch.device("cuda")
            dtype = torch.float16 if suite_config.precision == "fp16" else torch.float32
            a = torch.randn((size, size), device=device, dtype=dtype)
            b = torch.randn((size, size), device=device, dtype=dtype)
            c = a @ b
            torch.cuda.synchronize()
            checksum = float(c[0, 0].detach().cpu())
        else:
            checksum = _cpu_matrix_probe(max(16, min(size, 96)))
        return {"samples": 1, "matrix_size": size, "checksum": checksum}

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo):
        result = super().run(suite_config, hardware)
        result.score = score_workload(result, reference_throughput=250.0 if hardware.cuda_available else 45.0, latency_target_ms=8.0)
        return result


def _try_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _torch_cuda_available(torch_module) -> bool:
    try:
        return bool(torch_module.cuda.is_available())
    except Exception:
        return False


def _cpu_matrix_probe(size: int) -> float:
    random.seed(7)
    a = [[random.random() for _ in range(size)] for _ in range(size)]
    b = [[random.random() for _ in range(size)] for _ in range(size)]
    total = 0.0
    for i in range(size):
        for k in range(size):
            total += a[i][k] * b[k][i]
    return total
