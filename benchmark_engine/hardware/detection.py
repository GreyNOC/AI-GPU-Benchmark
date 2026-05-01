from __future__ import annotations

import logging
import platform
import shutil
import subprocess

from benchmark_engine.core.models import DevicePreference, HardwareInfo

LOGGER = logging.getLogger(__name__)


def _run_tool(args: list[str], timeout: float = 5.0) -> str | None:
    try:
        completed = subprocess.run(args, check=False, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired) as exc:
        LOGGER.debug("Hardware probe failed for %s: %s", args[0], exc)
        return None
    if completed.returncode != 0:
        LOGGER.debug("Hardware probe returned %s for %s: %s", completed.returncode, args[0], completed.stderr.strip())
        return None
    return completed.stdout.strip()


def _to_int(value: str) -> int | None:
    try:
        return int(float(value.strip()))
    except ValueError:
        return None


def _to_float(value: str) -> float | None:
    try:
        return float(value.strip())
    except ValueError:
        return None


def parse_nvidia_smi_csv(output: str) -> HardwareInfo | None:
    line = next((item.strip() for item in output.splitlines() if item.strip()), "")
    if not line:
        return None
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 8:
        return None
    return HardwareInfo(
        vendor="NVIDIA",
        gpu_name=parts[0],
        driver_version=parts[1],
        cuda_available=True,
        rocm_available=False,
        vram_total_mb=_to_int(parts[2]),
        vram_free_mb=_to_int(parts[3]),
        vram_used_mb=_to_int(parts[4]),
        temperature_c=_to_float(parts[5]),
        power_draw_w=_to_float(parts[6]),
        source="nvidia-smi",
    )


def parse_rocm_smi_csv(output: str) -> HardwareInfo | None:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    headers = [item.strip().strip('"').lower() for item in lines[0].split(",")]
    values = [item.strip().strip('"') for item in lines[1].split(",")]
    data = dict(zip(headers, values))
    name = data.get("card series") or data.get("card model") or data.get("gpu") or "AMD GPU"
    total = data.get("vram total memory (b)") or data.get("vram total memory")
    used = data.get("vram total used memory (b)") or data.get("vram total used memory")
    total_mb = int(int(total) / (1024 * 1024)) if total and total.isdigit() else None
    used_mb = int(int(used) / (1024 * 1024)) if used and used.isdigit() else None
    return HardwareInfo(
        vendor="AMD",
        gpu_name=name,
        driver_version=data.get("driver version"),
        cuda_available=False,
        rocm_available=True,
        vram_total_mb=total_mb,
        vram_free_mb=(total_mb - used_mb) if total_mb is not None and used_mb is not None else None,
        vram_used_mb=used_mb,
        temperature_c=_to_float(data.get("temperature (sensor edge) (c)", "")),
        power_draw_w=_to_float(data.get("average graphics package power (w)", "")),
        source="rocm-smi",
    )


def detect_nvidia() -> HardwareInfo | None:
    if shutil.which("nvidia-smi") is None:
        return None
    output = _run_tool(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.free,memory.used,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    return parse_nvidia_smi_csv(output) if output else None


def detect_rocm() -> HardwareInfo | None:
    if shutil.which("rocm-smi") is None:
        return None
    output = _run_tool(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showpower", "--showtemp", "--csv"])
    return parse_rocm_smi_csv(output) if output else None


def cpu_fallback() -> HardwareInfo:
    return HardwareInfo(
        vendor="CPU",
        gpu_name=f"CPU fallback ({platform.processor() or platform.machine()})",
        source="cpu",
    )


def detect_hardware(preference: DevicePreference = "auto") -> HardwareInfo:
    if preference in ("auto", "cuda"):
        nvidia = detect_nvidia()
        if nvidia is not None:
            return nvidia
        if preference == "cuda":
            LOGGER.warning("CUDA requested but nvidia-smi was unavailable; falling back to CPU.")

    if preference in ("auto", "rocm"):
        rocm = detect_rocm()
        if rocm is not None:
            return rocm
        if preference == "rocm":
            LOGGER.warning("ROCm requested but rocm-smi was unavailable; falling back to CPU.")

    return cpu_fallback()
