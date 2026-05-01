from __future__ import annotations

import logging
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from benchmark_engine.core.config import load_config
from benchmark_engine.core.runner import run_benchmarks, write_result_bundle
from benchmark_engine.hardware.detection import detect_hardware
from benchmark_engine.workloads.visual import open_visual_stress

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
RESULTS_DIR = ROOT / "results"


class GreyNOCApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("GreyNOC AI/GPU Benchmark Engine")
        self.geometry("1040x720")
        self.minsize(920, 620)
        self.queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False
        self._build_ui()
        self.after(100, self._drain_queue)
        self._run_background(self._detect_hardware)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self, padding=16)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        ttk.Label(header, text="GreyNOC AI/GPU Benchmark", font=("Segoe UI", 18, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(header, text="Local benchmark console", foreground="#4b5563").grid(row=1, column=0, sticky="w", pady=(4, 0))

        actions = ttk.Frame(header)
        actions.grid(row=0, column=1, rowspan=2, sticky="e")
        self.detect_button = ttk.Button(actions, text="Detect Hardware", command=lambda: self._run_background(self._detect_hardware))
        self.detect_button.grid(row=0, column=0, padx=4)
        self.run_button = ttk.Button(actions, text="Run Benchmark", command=self._start_benchmark)
        self.run_button.grid(row=0, column=1, padx=4)
        self.report_button = ttk.Button(actions, text="Open HTML Report", command=self._open_report)
        self.report_button.grid(row=0, column=2, padx=4)
        self.visual_button = ttk.Button(actions, text="Visual Stress", command=self._open_visual_stress)
        self.visual_button.grid(row=0, column=3, padx=4)

        self.status = tk.StringVar(value="Ready")
        ttk.Label(self, textvariable=self.status, padding=(16, 0, 16, 8)).grid(row=1, column=0, sticky="ew")

        body = ttk.PanedWindow(self, orient=tk.VERTICAL)
        body.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 16))

        top = ttk.Frame(body)
        top.columnconfigure(0, weight=1)
        top.columnconfigure(1, weight=1)
        body.add(top, weight=1)

        hardware_box = ttk.LabelFrame(top, text="Hardware", padding=12)
        hardware_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        hardware_box.columnconfigure(1, weight=1)
        self.hardware_vars = {}
        for row, label in enumerate(["Vendor", "Device", "Driver", "VRAM MB", "Temperature C", "Power W", "Source"]):
            ttk.Label(hardware_box, text=label).grid(row=row, column=0, sticky="w", pady=3)
            value = tk.StringVar(value="Unavailable")
            self.hardware_vars[label] = value
            ttk.Label(hardware_box, textvariable=value).grid(row=row, column=1, sticky="w", padx=(12, 0), pady=3)

        score_box = ttk.LabelFrame(top, text="Scores", padding=12)
        score_box.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        score_box.columnconfigure(1, weight=1)
        self.score_vars = {}
        for row, label in enumerate(["Composite", "Raw GPU", "AI Inference", "Memory", "Efficiency", "Stability"]):
            ttk.Label(score_box, text=label).grid(row=row, column=0, sticky="w", pady=3)
            value = tk.StringVar(value="-")
            self.score_vars[label] = value
            ttk.Label(score_box, textvariable=value, font=("Segoe UI", 10, "bold")).grid(row=row, column=1, sticky="w", padx=(12, 0), pady=3)

        middle = ttk.Frame(body)
        middle.rowconfigure(0, weight=1)
        middle.columnconfigure(0, weight=1)
        body.add(middle, weight=2)

        columns = ("status", "avg", "p95", "throughput", "tokens", "samples", "score")
        self.workload_table = ttk.Treeview(middle, columns=columns, show="tree headings", height=8)
        self.workload_table.heading("#0", text="Workload")
        self.workload_table.heading("status", text="Status")
        self.workload_table.heading("avg", text="Avg ms")
        self.workload_table.heading("p95", text="P95 ms")
        self.workload_table.heading("throughput", text="Throughput/s")
        self.workload_table.heading("tokens", text="Tokens/s")
        self.workload_table.heading("samples", text="Samples/s")
        self.workload_table.heading("score", text="Score")
        self.workload_table.column("#0", width=210)
        for column in columns:
            self.workload_table.column(column, width=110, anchor="e")
        self.workload_table.grid(row=0, column=0, sticky="nsew")

        log_box = ttk.LabelFrame(body, text="Log", padding=8)
        log_box.rowconfigure(0, weight=1)
        log_box.columnconfigure(0, weight=1)
        body.add(log_box, weight=1)
        self.log = ScrolledText(log_box, height=8, wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew")

    def _run_background(self, target) -> None:
        if self.running:
            return
        self.running = True
        self._set_buttons(False)
        threading.Thread(target=target, daemon=True).start()

    def _detect_hardware(self) -> None:
        self.queue.put(("status", "Detecting hardware..."))
        try:
            self.queue.put(("hardware", detect_hardware("auto")))
            self.queue.put(("log", "Hardware detected."))
        except Exception as exc:
            self.queue.put(("error", f"Hardware detection failed: {exc}"))
        finally:
            self.queue.put(("done", None))

    def _run_benchmark(self) -> None:
        self.queue.put(("status", "Running benchmark suite..."))
        try:
            config = load_config(CONFIG_PATH)
            result = run_benchmarks(config)
            paths = write_result_bundle(result, RESULTS_DIR)
            self.queue.put(("result", result.to_dict()))
            self.queue.put(("log", f"Wrote JSON: {paths['json']}"))
            self.queue.put(("log", f"Wrote Markdown: {paths['markdown']}"))
            self.queue.put(("log", f"Wrote HTML: {paths['html']}"))
            self.queue.put(("status", f"Complete. Composite score: {result.scores.composite_score}"))
        except Exception as exc:
            self.queue.put(("error", f"Benchmark failed: {exc}"))
        finally:
            self.queue.put(("done", None))

    def _drain_queue(self) -> None:
        while True:
            try:
                kind, payload = self.queue.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status.set(str(payload))
            elif kind == "hardware":
                self._show_hardware(payload)
            elif kind == "result":
                self._show_result(payload)
            elif kind == "log":
                self._append_log(str(payload))
            elif kind == "error":
                self.status.set(str(payload))
                self._append_log(str(payload))
                messagebox.showerror("GreyNOC", str(payload))
            elif kind == "done":
                self.running = False
                self._set_buttons(True)
        self.after(100, self._drain_queue)

    def _show_hardware(self, hardware) -> None:
        self.hardware_vars["Vendor"].set(hardware.vendor)
        self.hardware_vars["Device"].set(hardware.gpu_name)
        self.hardware_vars["Driver"].set(hardware.driver_version or "Unavailable")
        self.hardware_vars["VRAM MB"].set(f"{hardware.vram_used_mb or 'N/A'} used / {hardware.vram_free_mb or 'N/A'} free / {hardware.vram_total_mb or 'N/A'} total")
        self.hardware_vars["Temperature C"].set(str(hardware.temperature_c) if hardware.temperature_c is not None else "Unavailable")
        self.hardware_vars["Power W"].set(str(hardware.power_draw_w) if hardware.power_draw_w is not None else "Unavailable")
        self.hardware_vars["Source"].set(hardware.source)

    def _show_result(self, result: dict) -> None:
        hardware = result["hardware"]
        self.hardware_vars["Vendor"].set(str(hardware["vendor"]))
        self.hardware_vars["Device"].set(str(hardware["gpu_name"]))
        self.hardware_vars["Driver"].set(str(hardware.get("driver_version") or "Unavailable"))
        self.hardware_vars["VRAM MB"].set(f"{hardware.get('vram_used_mb') or 'N/A'} used / {hardware.get('vram_free_mb') or 'N/A'} free / {hardware.get('vram_total_mb') or 'N/A'} total")
        self.hardware_vars["Temperature C"].set(str(hardware.get("temperature_c") or "Unavailable"))
        self.hardware_vars["Power W"].set(str(hardware.get("power_draw_w") or "Unavailable"))
        self.hardware_vars["Source"].set(str(hardware.get("source") or "Unavailable"))

        scores = result["scores"]
        self.score_vars["Composite"].set(str(scores["composite_score"]))
        self.score_vars["Raw GPU"].set(str(scores["raw_gpu_score"]))
        self.score_vars["AI Inference"].set(str(scores["ai_inference_score"]))
        self.score_vars["Memory"].set(str(scores["memory_score"]))
        self.score_vars["Efficiency"].set(str(scores["efficiency_score"]))
        self.score_vars["Stability"].set(str(scores["stability_score"]))

        for item in self.workload_table.get_children():
            self.workload_table.delete(item)
        for workload in result["workloads"]:
            self.workload_table.insert(
                "",
                "end",
                text=workload["name"],
                values=(
                    workload["status"],
                    workload["average_latency_ms"],
                    workload["p95_latency_ms"],
                    workload["throughput_per_sec"],
                    workload.get("tokens_per_sec") or "-",
                    workload["samples_per_sec"],
                    workload["score"],
                ),
            )

    def _append_log(self, message: str) -> None:
        self.log.insert("end", message + "\n")
        self.log.see("end")

    def _set_buttons(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.detect_button.configure(state=state)
        self.run_button.configure(state=state)
        self.report_button.configure(state=state)
        self.visual_button.configure(state=state)

    def _open_report(self) -> None:
        report = RESULTS_DIR / "latest.html"
        if not report.exists():
            messagebox.showinfo("GreyNOC", "No HTML report exists yet. Run a benchmark first.")
            return
        os.startfile(report)

    def _open_visual_stress(self) -> None:
        window = open_visual_stress(self, duration_seconds=25.0, objects=1600)
        backend = "OpenGL renderer" if window.__class__.__name__ == "OpenGLVisualStressWindow" else "CPU fallback renderer"
        self.status.set(f"Visual stress running: {backend}")
        self._append_log(f"Visual stress started: {backend}")

    def _start_benchmark(self) -> None:
        if self.running:
            return
        self._open_visual_stress()
        self._run_background(self._run_benchmark)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = GreyNOCApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
