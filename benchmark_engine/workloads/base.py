from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from statistics import mean
from typing import Callable

from benchmark_engine.core.models import BenchmarkConfig, HardwareInfo, WorkloadConfig, WorkloadResult
from benchmark_engine.core.stats import percentile

LOGGER = logging.getLogger(__name__)


class BenchmarkWorkload(ABC):
    name: str

    def __init__(self, config: WorkloadConfig) -> None:
        self.config = config

    @abstractmethod
    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        raise NotImplementedError

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> WorkloadResult:
        if not self.config.enabled:
            return WorkloadResult(self.name, False, suite_config.device, suite_config.precision, 0, 0, 0, 0, 0, 0, status="skipped")
        try:
            return _run_with_timeout(lambda: self._run_bounded(suite_config, hardware), self.config.timeout_seconds)
        except TimeoutError:
            LOGGER.warning("Workload %s timed out after %.1fs", self.name, self.config.timeout_seconds)
            return WorkloadResult(self.name, True, suite_config.device, suite_config.precision, 0, 0, 0, 0, 0, 0, status="timeout")
        except Exception as exc:
            LOGGER.exception("Workload %s failed", self.name)
            return WorkloadResult(self.name, True, suite_config.device, suite_config.precision, 0, 0, 0, 0, 0, 0, status="error", details={"error": str(exc)})

    def _run_bounded(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> WorkloadResult:
        for _ in range(max(0, suite_config.warmup_runs)):
            self._run_once(suite_config, hardware)

        latencies: list[float] = []
        details: dict[str, float | int | None] = {}
        for _ in range(max(1, suite_config.benchmark_runs)):
            start = time.perf_counter()
            details = self._run_once(suite_config, hardware)
            latencies.append((time.perf_counter() - start) * 1000.0)

        average = mean(latencies)
        throughput = 1000.0 / average if average > 0 else 0.0
        samples = float(details.get("samples") or max(suite_config.batch_sizes or [1]))
        samples_per_sec = samples * throughput
        tokens = float(details["tokens"]) if details.get("tokens") is not None else None
        tokens_per_sec = tokens * throughput if tokens is not None else None
        power = hardware.power_draw_w
        perf_per_watt = samples_per_sec / power if power and power > 0 else None

        return WorkloadResult(
            name=self.name,
            enabled=True,
            device=hardware.vendor.lower(),
            precision=suite_config.precision,
            average_latency_ms=round(average, 4),
            p50_latency_ms=round(percentile(latencies, 0.50), 4),
            p95_latency_ms=round(percentile(latencies, 0.95), 4),
            p99_latency_ms=round(percentile(latencies, 0.99), 4),
            throughput_per_sec=round(throughput, 4),
            samples_per_sec=round(samples_per_sec, 4),
            tokens_per_sec=round(tokens_per_sec, 4) if tokens_per_sec is not None else None,
            vram_peak_mb=hardware.vram_used_mb,
            power_draw_w=power,
            performance_per_watt=round(perf_per_watt, 4) if perf_per_watt is not None else None,
            details=dict(details),
        )


def _run_with_timeout(fn: Callable[[], WorkloadResult], timeout_seconds: float) -> WorkloadResult:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except TimeoutError:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if future.done():
            executor.shutdown(wait=True, cancel_futures=False)
