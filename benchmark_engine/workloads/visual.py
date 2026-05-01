from __future__ import annotations

import math
import os
import time
import tkinter as tk
from dataclasses import dataclass
from typing import Protocol

from benchmark_engine.core.models import BenchmarkConfig, HardwareInfo
from benchmark_engine.core.scoring import score_workload
from benchmark_engine.workloads.base import BenchmarkWorkload


@dataclass(slots=True)
class VisualStressResult:
    frames: int
    duration_seconds: float
    average_fps: float
    objects: int


class StressWindow(Protocol):
    def stop(self) -> None:
        ...


class TkVisualStressWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc, duration_seconds: float = 20.0, objects: int = 1200) -> None:
        super().__init__(parent)
        self.title("GreyNOC Visual Stress - CPU Fallback")
        self.geometry("1280x720")
        self.minsize(960, 540)
        self.duration_seconds = max(5.0, min(duration_seconds, 120.0))
        self.objects = max(128, min(objects, 6000))
        self.started = time.perf_counter()
        self.last = self.started
        self.frames = 0
        self.running = True
        self.pixels: list[tk.PhotoImage] = []
        self.tiles = 32
        self.close_button: tk.Button | None = None

        self.canvas = tk.Canvas(self, background="#05070d", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.StringVar(value="CPU fallback renderer starting")
        label = tk.Label(self, textvariable=self.status, anchor="w", background="#111827", foreground="#e5e7eb")
        label.pack(fill="x")
        self.protocol("WM_DELETE_WINDOW", self.stop)
        self.after(16, self._draw_frame)

    def stop(self) -> None:
        self.running = False
        self.destroy()

    def _draw_frame(self) -> None:
        if not self.running:
            return
        now = time.perf_counter()
        elapsed = now - self.started
        if elapsed >= self.duration_seconds:
            fps = self.frames / max(elapsed, 0.001)
            self.status.set(f"CPU fallback complete - {fps:.1f} FPS average")
            self.running = False
            self._show_close_button()
            return

        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)
        self.canvas.delete("all")
        self._draw_shader_tiles(width, height, elapsed)
        self._draw_objects(width, height, elapsed)
        self.frames += 1
        fps = self.frames / max(elapsed, 0.001)
        remaining = max(0.0, self.duration_seconds - elapsed)
        self.status.set(f"CPU fallback  |  {fps:.1f} FPS  |  {self.objects} objects  |  {remaining:.1f}s")
        self.after(1, self._draw_frame)

    def _draw_shader_tiles(self, width: int, height: int, elapsed: float) -> None:
        self.pixels.clear()
        columns = max(8, min(self.tiles, width // 24))
        rows = max(6, min(self.tiles, height // 24))
        tile_w = max(1, width // columns)
        tile_h = max(1, height // rows)
        for row in range(rows):
            for col in range(columns):
                nx = (col / max(columns - 1, 1)) * 2.0 - 1.0
                ny = (row / max(rows - 1, 1)) * 2.0 - 1.0
                wave = 0.0
                for band in range(8):
                    wave += math.sin((nx * (band + 2.1) + ny * (band + 1.7) + elapsed * (1.2 + band * 0.17)) * math.pi)
                red = int(70 + 70 * math.sin(wave + elapsed))
                green = int(95 + 85 * math.sin(wave * 0.7 + elapsed * 1.4))
                blue = int(140 + 90 * math.cos(wave * 0.5 + elapsed * 1.1))
                color = f"#{red & 255:02x}{green & 255:02x}{blue & 255:02x}"
                self.canvas.create_rectangle(col * tile_w, row * tile_h, (col + 1) * tile_w + 1, (row + 1) * tile_h + 1, fill=color, outline="")

    def _draw_objects(self, width: int, height: int, elapsed: float) -> None:
        cx = width / 2
        cy = height / 2
        for idx in range(self.objects):
            phase = idx * 0.113
            radius = 4 + (idx % 23) * 2.2
            orbit = 28 + (idx % 37) * min(width, height) / 110
            x = cx + math.sin(elapsed * (0.8 + (idx % 7) * 0.09) + phase) * orbit
            y = cy + math.cos(elapsed * (0.7 + (idx % 5) * 0.11) + phase * 1.7) * orbit * 0.62
            r = radius * (0.55 + 0.35 * math.sin(elapsed + idx))
            red = int(80 + 90 * math.sin(phase + elapsed * 0.9))
            green = int(120 + 80 * math.sin(phase * 1.3 + elapsed * 0.4))
            blue = int(160 + 70 * math.cos(phase * 0.8 + elapsed * 0.6))
            color = f"#{red & 255:02x}{green & 255:02x}{blue & 255:02x}"
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="")

    def _show_close_button(self) -> None:
        if self.close_button is not None:
            return
        self.close_button = tk.Button(
            self.canvas,
            text="Close",
            command=self.stop,
            font=("Segoe UI", 16, "bold"),
            padx=28,
            pady=12,
            background="#e5e7eb",
            foreground="#111827",
            activebackground="#ffffff",
            activeforeground="#111827",
        )
        self.canvas.create_window(
            max(self.canvas.winfo_width(), 1) // 2,
            max(self.canvas.winfo_height(), 1) // 2,
            window=self.close_button,
            anchor="center",
        )


class OpenGLVisualStressWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc, duration_seconds: float = 20.0, objects: int = 9000) -> None:
        if os.name != "nt":
            raise RuntimeError("OpenGL visual renderer is currently implemented for Windows.")
        super().__init__(parent)
        self.title("GreyNOC Visual Stress - OpenGL")
        self.geometry("1280x720")
        self.minsize(960, 540)
        self.duration_seconds = max(5.0, min(duration_seconds, 120.0))
        self.objects = max(1024, min(objects, 50000))
        self.started = time.perf_counter()
        self.frames = 0
        self.running = True
        self.hdc = None
        self.hglrc = None
        self.gl = None
        self.gdi = None
        self.user32 = None
        self.close_button: tk.Button | None = None
        self.renderer_name = "OpenGL"

        self.container = tk.Frame(self, background="#05070d")
        self.container.pack(fill="both", expand=True)
        self.surface = tk.Frame(self.container, background="#05070d")
        self.surface.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.status = tk.StringVar(value="OpenGL renderer starting")
        tk.Label(self, textvariable=self.status, anchor="w", background="#111827", foreground="#e5e7eb").pack(fill="x")
        self.protocol("WM_DELETE_WINDOW", self.stop)
        self.update()
        self._init_gl()
        self.after(1, self._draw_frame)

    def _init_gl(self) -> None:
        import ctypes
        from ctypes import wintypes

        class PixelFormatDescriptor(ctypes.Structure):
            _fields_ = [
                ("nSize", wintypes.WORD),
                ("nVersion", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("iPixelType", ctypes.c_ubyte),
                ("cColorBits", ctypes.c_ubyte),
                ("cRedBits", ctypes.c_ubyte),
                ("cRedShift", ctypes.c_ubyte),
                ("cGreenBits", ctypes.c_ubyte),
                ("cGreenShift", ctypes.c_ubyte),
                ("cBlueBits", ctypes.c_ubyte),
                ("cBlueShift", ctypes.c_ubyte),
                ("cAlphaBits", ctypes.c_ubyte),
                ("cAlphaShift", ctypes.c_ubyte),
                ("cAccumBits", ctypes.c_ubyte),
                ("cAccumRedBits", ctypes.c_ubyte),
                ("cAccumGreenBits", ctypes.c_ubyte),
                ("cAccumBlueBits", ctypes.c_ubyte),
                ("cAccumAlphaBits", ctypes.c_ubyte),
                ("cDepthBits", ctypes.c_ubyte),
                ("cStencilBits", ctypes.c_ubyte),
                ("cAuxBuffers", ctypes.c_ubyte),
                ("iLayerType", ctypes.c_ubyte),
                ("bReserved", ctypes.c_ubyte),
                ("dwLayerMask", wintypes.DWORD),
                ("dwVisibleMask", wintypes.DWORD),
                ("dwDamageMask", wintypes.DWORD),
            ]

        pfd = PixelFormatDescriptor()
        pfd.nSize = ctypes.sizeof(PixelFormatDescriptor)
        pfd.nVersion = 1
        pfd.dwFlags = 0x00000004 | 0x00000020 | 0x00000001
        pfd.iPixelType = 0
        pfd.cColorBits = 32
        pfd.cDepthBits = 24
        pfd.iLayerType = 0

        self.user32 = ctypes.windll.user32
        self.gdi = ctypes.windll.gdi32
        self.gl = ctypes.windll.opengl32

        self.user32.GetDC.argtypes = [wintypes.HWND]
        self.user32.GetDC.restype = wintypes.HDC
        self.gdi.ChoosePixelFormat.argtypes = [wintypes.HDC, ctypes.POINTER(PixelFormatDescriptor)]
        self.gdi.ChoosePixelFormat.restype = ctypes.c_int
        self.gdi.SetPixelFormat.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.POINTER(PixelFormatDescriptor)]
        self.gdi.SetPixelFormat.restype = wintypes.BOOL
        self.gdi.SwapBuffers.argtypes = [wintypes.HDC]
        self.gdi.SwapBuffers.restype = wintypes.BOOL
        hglrc_type = ctypes.c_void_p
        self.gl.wglCreateContext.argtypes = [wintypes.HDC]
        self.gl.wglCreateContext.restype = hglrc_type
        self.gl.wglMakeCurrent.argtypes = [wintypes.HDC, hglrc_type]
        self.gl.wglMakeCurrent.restype = wintypes.BOOL
        self.gl.wglDeleteContext.argtypes = [hglrc_type]
        self.gl.wglDeleteContext.restype = wintypes.BOOL

        hwnd = self._wait_for_surface_handle()
        self.hdc = self.user32.GetDC(hwnd)
        if not self.hdc:
            raise RuntimeError("Could not acquire window device context.")
        pixel_format = self.gdi.ChoosePixelFormat(self.hdc, ctypes.byref(pfd))
        if not pixel_format:
            raise RuntimeError("OpenGL pixel format selection failed.")
        if not self.gdi.SetPixelFormat(self.hdc, pixel_format, ctypes.byref(pfd)):
            raise RuntimeError("OpenGL pixel format setup failed.")
        self.hglrc = self.gl.wglCreateContext(self.hdc)
        if not self.hglrc:
            raise RuntimeError("OpenGL context creation failed.")
        if not self.gl.wglMakeCurrent(self.hdc, self.hglrc):
            raise RuntimeError("OpenGL context activation failed.")

        self.gl.glClearColor.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
        self.gl.glColor3f.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
        self.gl.glVertex2f.argtypes = [ctypes.c_float, ctypes.c_float]
        self.gl.glViewport.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]

    def _wait_for_surface_handle(self) -> int:
        deadline = time.perf_counter() + 2.0
        last_handle = 0
        while time.perf_counter() < deadline:
            self.update()
            last_handle = int(self.surface.winfo_id())
            if last_handle and self.surface.winfo_ismapped():
                return last_handle
            time.sleep(0.02)
        if last_handle:
            return last_handle
        raise RuntimeError("OpenGL surface was not ready.")

    def stop(self) -> None:
        self.running = False
        try:
            if self.gl and self.hglrc:
                self.gl.wglMakeCurrent(0, 0)
                self.gl.wglDeleteContext(self.hglrc)
        finally:
            self.destroy()

    def _draw_frame(self) -> None:
        if not self.running:
            return
        now = time.perf_counter()
        elapsed = now - self.started
        if elapsed >= self.duration_seconds:
            fps = self.frames / max(elapsed, 0.001)
            self.status.set(f"OpenGL complete - {fps:.1f} FPS average")
            self.running = False
            self._show_close_button()
            return

        width = max(self.surface.winfo_width(), 1)
        height = max(self.surface.winfo_height(), 1)
        self._render_gl(width, height, elapsed)
        self.frames += 1
        fps = self.frames / max(elapsed, 0.001)
        self.status.set(f"OpenGL GPU renderer  |  {fps:.1f} FPS  |  {self.objects} triangles  |  {self.duration_seconds - elapsed:.1f}s")
        self.after(1, self._draw_frame)

    def _render_gl(self, width: int, height: int, elapsed: float) -> None:
        GL_COLOR_BUFFER_BIT = 0x00004000
        GL_TRIANGLES = 0x0004
        self.gl.glViewport(0, 0, width, height)
        self.gl.glClearColor(0.01, 0.015, 0.03, 1.0)
        self.gl.glClear(GL_COLOR_BUFFER_BIT)
        self.gl.glBegin(GL_TRIANGLES)
        for idx in range(self.objects):
            phase = idx * 0.017
            orbit = 0.15 + (idx % 97) * 0.008
            cx = math.sin(elapsed * (0.9 + (idx % 11) * 0.013) + phase) * orbit
            cy = math.cos(elapsed * (0.8 + (idx % 13) * 0.011) + phase * 1.3) * orbit
            size = 0.004 + (idx % 17) * 0.00045
            angle = elapsed * (1.0 + (idx % 5) * 0.2) + phase
            red = 0.35 + 0.35 * math.sin(phase + elapsed)
            green = 0.45 + 0.35 * math.sin(phase * 1.7 + elapsed * 0.7)
            blue = 0.55 + 0.35 * math.cos(phase * 1.1 + elapsed * 1.2)
            self.gl.glColor3f(red, green, blue)
            for corner in range(3):
                theta = angle + corner * 2.09439510239
                self.gl.glVertex2f(cx + math.cos(theta) * size, cy + math.sin(theta) * size)
        self.gl.glEnd()
        self.gdi.SwapBuffers(self.hdc)

    def _show_close_button(self) -> None:
        if self.close_button is not None:
            return
        self.close_button = tk.Button(
            self.container,
            text="Close",
            command=self.stop,
            font=("Segoe UI", 16, "bold"),
            padx=28,
            pady=12,
            background="#e5e7eb",
            foreground="#111827",
            activebackground="#ffffff",
            activeforeground="#111827",
        )
        self.close_button.place(relx=0.5, rely=0.5, anchor="center")
        self.close_button.lift()


def open_visual_stress(parent: tk.Misc, duration_seconds: float = 20.0, objects: int = 1200) -> StressWindow:
    try:
        return OpenGLVisualStressWindow(parent=parent, duration_seconds=duration_seconds, objects=max(objects, 9000))
    except Exception as exc:
        fallback = TkVisualStressWindow(parent=parent, duration_seconds=duration_seconds, objects=objects)
        fallback.status.set(f"CPU fallback renderer - OpenGL unavailable: {exc}")
        return fallback


class VisualGpuStressWorkload(BenchmarkWorkload):
    name = "visual_gpu_stress"

    def _run_once(self, suite_config: BenchmarkConfig, hardware: HardwareInfo) -> dict[str, float | int | None]:
        torch = _try_torch()
        size = max(128, min(self.config.size, 2048))
        frames = int(self.config.iterations or 12)
        if torch is not None and _torch_cuda_available(torch) and hardware.cuda_available and suite_config.device in ("auto", "cuda"):
            backend = "cuda"
            device = torch.device("cuda")
            dtype = torch.float16 if suite_config.precision == "fp16" else torch.float32
            x = torch.linspace(-1.0, 1.0, size, device=device, dtype=dtype)
            y = torch.linspace(-1.0, 1.0, size, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            frame_sum = torch.zeros((), device=device, dtype=dtype)
            for frame in range(frames):
                wave = torch.zeros_like(xx)
                t = frame / max(frames, 1)
                for band in range(10):
                    wave = wave + torch.sin((xx * (band + 1.7) + yy * (band + 2.3) + t * (band + 1.0)) * math.pi)
                red = torch.sin(wave + t)
                green = torch.cos(wave * 0.7 + t * 1.3)
                blue = torch.sin(wave * 1.1 - t * 0.8)
                frame_sum = frame_sum + (red.square().mean() + green.square().mean() + blue.square().mean())
            torch.cuda.synchronize()
            checksum = float(frame_sum.detach().cpu())
        else:
            backend = "cpu_fallback"
            checksum = _cpu_visual_probe(size=min(size, 384), frames=frames)
        return {"samples": frames, "frames": frames, "render_size": size, "backend": backend, "checksum": checksum}

    def run(self, suite_config: BenchmarkConfig, hardware: HardwareInfo):
        result = super().run(suite_config, hardware)
        result.score = score_workload(result, reference_throughput=80.0 if hardware.cuda_available else 12.0, latency_target_ms=180.0)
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


def _cpu_visual_probe(size: int, frames: int) -> float:
    checksum = 0.0
    step = max(1, size // 160)
    for frame in range(frames):
        t = frame / max(frames, 1)
        for y in range(0, size, step):
            ny = (y / max(size - 1, 1)) * 2.0 - 1.0
            for x in range(0, size, step):
                nx = (x / max(size - 1, 1)) * 2.0 - 1.0
                wave = 0.0
                for band in range(8):
                    wave += math.sin((nx * (band + 1.7) + ny * (band + 2.3) + t * (band + 1.0)) * math.pi)
                checksum += math.sin(wave + t) ** 2 + math.cos(wave * 0.7 + t * 1.3) ** 2
    return checksum
