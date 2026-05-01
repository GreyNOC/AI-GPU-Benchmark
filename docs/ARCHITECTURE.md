# Architecture

GreyNOC AI/GPU Benchmark Engine has four main layers:

- `benchmark_engine.hardware`: vendor telemetry and CPU fallback detection
- `benchmark_engine.workloads`: bounded benchmark workloads
- `benchmark_engine.core`: config loading, orchestration, models, scoring, and JSON IO
- `benchmark_engine.reporting`: Markdown, HTML, and comparison output

The desktop app in `benchmark_engine.ui` calls the engine directly. It does not start a web server.

## Visual Stress

The visible stress test attempts a Windows OpenGL renderer first. If OpenGL cannot create a context, it falls back to a Tk canvas renderer and labels the fallback in the UI.

The `visual_gpu_stress` workload uses PyTorch CUDA tensor operations when CUDA-enabled PyTorch is installed. Otherwise it runs a bounded CPU fallback and records the execution path in result details.

## Safety

Workloads are bounded by YAML config. GreyNOC does not change clocks, drivers, power limits, or system settings.
