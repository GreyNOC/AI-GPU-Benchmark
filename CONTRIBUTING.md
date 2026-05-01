# Contributing

Thanks for helping improve GreyNOC AI/GPU Benchmark Engine.

## Development Setup

```bash
python -m venv .venv
python -m pip install -e .[dev]
pytest
```

Optional PyTorch support:

```bash
python -m pip install -e .[torch,dev]
```

## Pull Request Checklist

- Keep workloads bounded by config.
- Do not add overclocking, driver changes, or destructive stress behavior.
- Add tests for config, parsing, scoring, reporting, or workload changes.
- Keep generated files out of commits.
- Run `pytest` before opening a PR.

## Reporting Benchmarks

Benchmark output is environment-dependent. Include hardware, driver, OS, Python, PyTorch, and config details when comparing results.
