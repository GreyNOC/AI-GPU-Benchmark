# Contributing

Thanks for helping improve GreyNOC AI/GPU Benchmark Engine.

## Community Access and Approval

- Stars, watches, forks, comments, issues, discussions, and pull requests are welcome when GitHub permissions allow them.
- Direct push access is not granted through comments, stars, forks, or pull requests.
- A change may be merged only after approval by @GreyNOC or by a maintainer explicitly trusted by @GreyNOC. Codex-assisted review may be used when GreyNOC authorizes it.
- Security-sensitive reports should follow SECURITY.md instead of being posted publicly.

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
- Do not submit secrets, credentials, private data, malware, backdoors, or destructive payloads.
- Add tests for config, parsing, scoring, reporting, or workload changes.
- Keep generated files out of commits.
- Run `pytest` before opening a PR.

## Reporting Benchmarks

Benchmark output is environment-dependent. Include hardware, driver, OS, Python, PyTorch, and config details when comparing results.
