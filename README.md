# GreyNOC AI/GPU Benchmark Engine

GreyNOC AI/GPU Benchmark Engine is a Python 3.11+ benchmarking package for comparing GPU hardware capability against AI workload behavior. It measures bounded synthetic compute, memory pressure, AI inference latency/throughput, token decode throughput, image-shape compute probes, hardware telemetry when available, and produces JSON, Markdown, HTML, and comparison reports.

This project is inspired by modern AI benchmarking practice: prescribed, reproducible benchmark conditions, realistic inference scenarios, latency and throughput reporting, and clear disclosure of the test environment. MLCommons describes MLPerf Inference v6.0 as a major update with new and updated datacenter workloads for real-world AI deployments, including LLM, reasoning, recommender, text-to-video, vision-language, and edge object-detection tests. NVIDIA's MLPerf overview similarly frames MLPerf as prescribed-condition training and inference benchmarks that evolve with state-of-the-art workloads and report inference performance across model families.

Sources:
- [MLCommons: MLPerf Inference v6.0 results](https://mlcommons.org/2026/04/mlperf-inference-v6-0-results/)
- [NVIDIA: MLPerf AI Benchmarks](https://www.nvidia.com/en-us/data-center/resources/mlperf-benchmarks/)

## Install

```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
python -m pip install -e .[dev]
```

PyTorch is optional:

```bash
python -m pip install -e .[torch,dev]
```

Without PyTorch, the engine still runs bounded CPU fallback workloads so the CLI, reports, and scoring remain functional.

## Usage

```bash
greynoc-bench detect
greynoc-bench run --config configs/default.yaml
greynoc-bench report --input results/latest.json --format html
greynoc-bench compare --baseline results/a.json --candidate results/b.json
greynoc-bench visual --duration 20 --objects 420
```

You can also run without installation:

```bash
python -m benchmark_engine run --config configs/default.yaml
```

For the local desktop UI, run:

```bash
python -m benchmark_engine.ui
```

On Windows, double-click or run:

```bat
run.bat
```

## Project Structure

```text
benchmark_engine/
  core/        config loading, result models, runner, scoring, JSON IO
  hardware/    NVIDIA, AMD ROCm, and CPU fallback detection
  workloads/   synthetic matmul, memory bandwidth, AI inference, token decode, visual stress
  reporting/   Markdown, HTML, and comparison reports
configs/       YAML benchmark configs
tests/         pytest coverage for core behavior
```

## Configuration

`configs/default.yaml` controls:

- `device`: `auto`, `cuda`, `rocm`, or `cpu`
- `warmup_runs`
- `benchmark_runs`
- `batch_sizes`
- `precision`: `fp32`, `fp16`, `bf16`, or `int8` where supported
- per-workload `enabled`, `timeout_seconds`, and size bounds
- `output_dir`

## Hardware Detection

GreyNOC detects:

- NVIDIA GPUs through `nvidia-smi`
- AMD ROCm GPUs through `rocm-smi`
- CPU fallback when GPU tooling is missing

Collected fields include GPU name, VRAM total/free/used, driver version, CUDA/ROCm availability, temperature, and power draw when vendor tools expose them. Missing telemetry is reported as unavailable, not guessed.

## Workloads

- `synthetic_matmul`: bounded matrix multiplication test
- `memory_bandwidth`: bounded memory copy/stress test
- `ai_inference`: small PyTorch MLP inference when PyTorch is installed, CPU fallback otherwise
- `llm_tokens`: bounded local token decode benchmark
- `image_model`: optional image-shape compute probe
- `visual_gpu_stress`: shader-style tensor workload that uses CUDA when PyTorch has CUDA support, otherwise CPU fallback
- `visual`: visible OpenGL stress window from the desktop UI or `greynoc-bench visual`; if OpenGL is unavailable, it falls back to a CPU renderer

The engine does not overclock, modify drivers, tune clocks, or change system settings.

## Scoring

All score components are normalized from `0` to `100`.

Per-workload score:

```text
workload_score = 0.65 * throughput_score + 0.35 * latency_score
throughput_score = clamp((measured_throughput / reference_throughput) * 100, 0, 100)
latency_score = clamp((latency_target_ms / measured_p95_latency_ms) * 100, 0, 100)
```

Composite score:

```text
composite_score =
  0.25 * raw_gpu_score +
  0.35 * ai_inference_score +
  0.20 * memory_score +
  0.10 * efficiency_score +
  0.10 * stability_score
```

Efficiency score uses performance-per-watt when power telemetry is available. If power is unavailable, the engine uses a neutral efficiency value and reports the missing telemetry.

Benchmark scores are environment-dependent and should not be treated as universal hardware rankings. Driver version, OS, thermals, background load, power limits, framework version, precision mode, and model/workload shape can all change results.

## Reporting

Each benchmark run writes:

- `results/latest.json`
- `results/latest.md`
- `results/latest.html`

Reports include hardware details, latency percentiles, throughput, samples/sec, optional tokens/sec, VRAM peak, power draw, performance-per-watt, score breakdown, warnings, and the composite score.

## Safety

- No overclocking or system modification.
- No destructive stress tests.
- Workloads are bounded by YAML config.
- Each workload has timeout protection.
- CPU fallback keeps the engine usable on developer laptops and CI.

## Development

```bash
python -m pip install -e .[dev]
pytest
```

## Limitations

- PyTorch GPU execution currently supports CUDA paths first; ROCm detection is present, while ROCm workload acceleration depends on the installed PyTorch build.
- LLM token throughput is a local bounded decode benchmark, not a model-quality evaluation.
- Power and thermal telemetry depends on vendor CLI tools and permissions.
- This is not an official MLPerf implementation or submission harness.

## Roadmap

1. Add real ONNX Runtime inference workloads.
2. Add CUDA/ROCm-specific memory kernels.
3. Add real LLM token generation with configurable models.
4. Add image classification/vision-language benchmark adapters.
5. Add signed result manifests and environment fingerprints.
6. Add multi-run stability analysis and regression thresholds.
