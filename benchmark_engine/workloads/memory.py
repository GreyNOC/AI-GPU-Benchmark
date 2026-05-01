from __future__ import annotations

from benchmark_engine.core.models import BenchmarkConfig, HardwareInfo
from benchmark_engine.core.scoring import score_workload
from benchmark_engine.workloads.base import BenchmarkWorkload


class MemoryBandwidthWorkload(BenchmarkWorkload):
    name = "memory_bandwidth"

    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        torch = _try_torch()
        size_mb = max(1, min(self.config.size, 1024))
        if torch is not None and _torch_cuda_available(torch) and hardware.cuda_available and suite_config.device in ("auto", "cuda"):
            device = torch.device("cuda")
            count = size_mb * 1024 * 1024 // 4
            a = torch.ones((count,), device=device)
            b = a.clone()
            b.add_(a)
            torch.cuda.synchronize()
            checksum = float(b[0].detach().cpu())
        else:
            count = size_mb * 256 * 1024
            data = bytearray(count)
            mirror = bytearray(count)
            mirror[:] = data
            checksum = float(mirror[0] if mirror else 0)
        return {"samples": size_mb, "size_mb": size_mb, "checksum": checksum}

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo):
        result = super().run(suite_config, hardware)
        result.score = score_workload(result, reference_throughput=800.0 if hardware.cuda_available else 180.0, latency_target_ms=5.0)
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
