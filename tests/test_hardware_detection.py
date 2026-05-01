from __future__ import annotations

from benchmark_engine.hardware.detection import parse_nvidia_smi_csv, parse_rocm_smi_csv


def test_parse_nvidia_smi_csv() -> None:
    info = parse_nvidia_smi_csv("NVIDIA RTX 4090, 555.10, 24576, 20000, 4576, 62, 280.5, 450")

    assert info is not None
    assert info.vendor == "NVIDIA"
    assert info.gpu_name == "NVIDIA RTX 4090"
    assert info.vram_total_mb == 24576
    assert info.power_draw_w == 280.5
    assert info.cuda_available is True


def test_parse_rocm_smi_csv() -> None:
    output = (
        '"card series","driver version","vram total memory (B)",'
        '"vram total used memory (B)","temperature (sensor edge) (C)","average graphics package power (W)"\n'
        '"AMD Instinct","6.1","17179869184","2147483648","55.5","190.0"\n'
    )

    info = parse_rocm_smi_csv(output)

    assert info is not None
    assert info.vendor == "AMD"
    assert info.vram_total_mb == 16384
    assert info.vram_used_mb == 2048
    assert info.rocm_available is True
