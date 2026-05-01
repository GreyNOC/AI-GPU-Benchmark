from __future__ import annotations

import math

from benchmark_engine.core.models import BenchmarkConfig, HardwareInfo
from benchmark_engine.core.scoring import score_workload
from benchmark_engine.workloads.base import BenchmarkWorkload


class AIInferenceWorkload(BenchmarkWorkload):
    name = "ai_inference"

    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        torch = _try_torch()
        batch = max(suite_config.batch_sizes or [1])
        size = max(32, min(self.config.size, 2048))
        if torch is not None:
            use_cuda = _torch_cuda_available(torch) and hardware.cuda_available and suite_config.device in ("auto", "cuda")
            device = torch.device("cuda" if use_cuda else "cpu")
            dtype = torch.float16 if use_cuda and suite_config.precision == "fp16" else torch.float32
            model = torch.nn.Sequential(
                torch.nn.Linear(size, size),
                torch.nn.ReLU(),
                torch.nn.Linear(size, max(8, size // 2)),
                torch.nn.ReLU(),
                torch.nn.Linear(max(8, size // 2), 16),
            ).to(device=device, dtype=dtype)
            x = torch.randn((batch, size), device=device, dtype=dtype)
            with torch.no_grad():
                y = model(x)
            if use_cuda:
                torch.cuda.synchronize()
            checksum = float(y.flatten()[0].detach().cpu())
        else:
            checksum = _cpu_fallback_inference(batch, size)
        return {"samples": batch, "feature_size": size, "checksum": checksum}

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo):
        result = super().run(suite_config, hardware)
        result.score = score_workload(result, reference_throughput=350.0 if hardware.cuda_available else 70.0, latency_target_ms=10.0)
        return result


class LLMTokenWorkload(BenchmarkWorkload):
    name = "llm_tokens"

    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        torch = _try_torch()
        token_count = max(16, min(self.config.size, 1024))
        batch = max(suite_config.batch_sizes or [1])
        hidden = max(64, min(self.config.size, 768))
        vocab = 4096
        if torch is not None:
            use_cuda = _torch_cuda_available(torch) and hardware.cuda_available and suite_config.device in ("auto", "cuda")
            device = torch.device("cuda" if use_cuda else "cpu")
            dtype = torch.float16 if use_cuda and suite_config.precision == "fp16" else torch.float32
            embedding = torch.nn.Embedding(vocab, hidden).to(device=device)
            projection = torch.nn.Sequential(
                torch.nn.Linear(hidden, hidden),
                torch.nn.GELU(),
                torch.nn.Linear(hidden, vocab),
            ).to(device=device, dtype=dtype)
            token = torch.zeros((batch,), dtype=torch.long, device=device)
            checksum = 0.0
            with torch.no_grad():
                for _ in range(token_count):
                    state = embedding(token).to(dtype=dtype)
                    logits = projection(state)
                    token = torch.argmax(logits, dim=-1)
                    checksum += float(token[0].detach().cpu())
            if use_cuda:
                torch.cuda.synchronize()
        else:
            checksum = _cpu_token_decode(batch=batch, token_count=token_count, hidden=hidden, vocab=vocab)
        return {"samples": batch, "tokens": token_count * batch, "hidden": hidden, "vocab": vocab, "checksum": checksum}

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo):
        result = super().run(suite_config, hardware)
        result.score = score_workload(result, reference_throughput=50.0 if hardware.cuda_available else 12.0, latency_target_ms=120.0)
        return result


class ImageModelProbeWorkload(BenchmarkWorkload):
    name = "image_model"

    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        size = max(32, min(self.config.size, 512))
        pixels = size * size * 3
        checksum = sum((idx % 255) * 0.001 for idx in range(0, pixels, max(1, pixels // 2000)))
        return {"samples": max(suite_config.batch_sizes or [1]), "image_size": size, "checksum": checksum}

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo):
        result = super().run(suite_config, hardware)
        result.score = score_workload(result, reference_throughput=90.0, latency_target_ms=18.0)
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


def _cpu_fallback_inference(batch: int, size: int) -> float:
    total = 0.0
    for item in range(batch):
        for feature in range(min(size, 256)):
            total += math.sin((item + 1) * (feature + 1))
    return total


def _cpu_token_decode(batch: int, token_count: int, hidden: int, vocab: int) -> float:
    checksum = 0.0
    token = 1
    lanes = min(hidden, 256)
    for _ in range(token_count):
        for item in range(batch):
            acc = token + item
            for lane in range(lanes):
                acc = (acc * 1664525 + lane + 1013904223) % vocab
            token = acc
            checksum += token
    return checksum
