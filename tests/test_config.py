from __future__ import annotations

from pathlib import Path

from benchmark_engine.core.config import load_config


def test_load_config_merges_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
device: cpu
benchmark_runs: 2
workloads:
  synthetic_matmul:
    enabled: false
    size: 64
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.device == "cpu"
    assert config.benchmark_runs == 2
    assert config.workloads["synthetic_matmul"].enabled is False
    assert config.workloads["synthetic_matmul"].size == 64
    assert config.workloads["ai_inference"].enabled is True
    assert config.workloads["visual_gpu_stress"].enabled is True
