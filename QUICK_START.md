# Quick Start

## Windows Desktop App

```bat
run.bat
```

Click **Run Benchmark** to start the benchmark and visible OpenGL stress window together. Use **Visual Stress** by itself when you only want the visible load.

## Command Line

```bash
python -m venv .venv
python -m pip install -e .[dev]
python -m benchmark_engine detect
python -m benchmark_engine run --config configs/default.yaml
python -m benchmark_engine visual --duration 20 --objects 9000
```

Reports are written to `results/`.
