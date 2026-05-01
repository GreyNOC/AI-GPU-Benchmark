from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - exercised through load_config behavior
    yaml = None

from benchmark_engine.core.models import BenchmarkConfig, WorkloadConfig

DEFAULT_WORKLOADS = {
    "synthetic_matmul": WorkloadConfig(enabled=True, timeout_seconds=20.0, size=256),
    "memory_bandwidth": WorkloadConfig(enabled=True, timeout_seconds=20.0, size=16),
    "ai_inference": WorkloadConfig(enabled=True, timeout_seconds=30.0, size=256),
    "llm_tokens": WorkloadConfig(enabled=False, timeout_seconds=15.0, size=128),
    "image_model": WorkloadConfig(enabled=False, timeout_seconds=15.0, size=224),
    "visual_gpu_stress": WorkloadConfig(enabled=True, timeout_seconds=30.0, size=512, iterations=12),
}


def _workload_from_dict(raw: dict[str, Any]) -> WorkloadConfig:
    return WorkloadConfig(
        enabled=bool(raw.get("enabled", True)),
        timeout_seconds=float(raw.get("timeout_seconds", 30.0)),
        size=int(raw.get("size", 512)),
        iterations=int(raw["iterations"]) if raw.get("iterations") is not None else None,
    )


def load_config(path: str | Path) -> BenchmarkConfig:
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) if yaml is not None else _parse_simple_yaml(text)
    data = data or {}
    workloads = dict(DEFAULT_WORKLOADS)
    for name, raw_workload in (data.get("workloads") or {}).items():
        base = workloads.get(name, WorkloadConfig())
        override = _workload_from_dict(raw_workload or {})
        workloads[name] = WorkloadConfig(
            enabled=override.enabled,
            timeout_seconds=override.timeout_seconds if "timeout_seconds" in raw_workload else base.timeout_seconds,
            size=override.size if "size" in raw_workload else base.size,
            iterations=override.iterations if "iterations" in raw_workload else base.iterations,
        )

    return BenchmarkConfig(
        device=data.get("device", "auto"),
        warmup_runs=int(data.get("warmup_runs", 2)),
        benchmark_runs=max(1, int(data.get("benchmark_runs", 5))),
        batch_sizes=[int(item) for item in data.get("batch_sizes", [1, 4, 8])],
        precision=data.get("precision", "fp32"),
        output_dir=str(data.get("output_dir", "results")),
        workloads=workloads,
    )


def config_to_dict(config: BenchmarkConfig) -> dict[str, Any]:
    return {
        "device": config.device,
        "warmup_runs": config.warmup_runs,
        "benchmark_runs": config.benchmark_runs,
        "batch_sizes": config.batch_sizes,
        "precision": config.precision,
        "output_dir": config.output_dir,
        "workloads": {
            name: {
                "enabled": workload.enabled,
                "timeout_seconds": workload.timeout_seconds,
                "size": workload.size,
                "iterations": workload.iterations,
            }
            for name, workload in config.workloads.items()
        },
    }


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    current_section: str | None = None
    current_item: str | None = None
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, _, value = raw_line.strip().partition(":")
        parsed = _parse_scalar(value.strip())
        if indent == 0:
            if value.strip():
                result[key] = parsed
                current_section = None
            else:
                result[key] = {}
                current_section = key
            current_item = None
        elif indent == 2 and current_section:
            if value.strip():
                result[current_section][key] = parsed
                current_item = None
            else:
                result[current_section][key] = {}
                current_item = key
        elif indent >= 4 and current_section and current_item:
            result[current_section][current_item][key] = parsed
    return result


def _parse_scalar(value: str) -> Any:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        raw_items = [item.strip() for item in value[1:-1].split(",") if item.strip()]
        return [_parse_scalar(item) for item in raw_items]
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value.strip('"').strip("'")
