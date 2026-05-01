from __future__ import annotations

import argparse
import logging
from pathlib import Path

from benchmark_engine.core.config import load_config
from benchmark_engine.core.io import read_json
from benchmark_engine.core.runner import run_benchmarks, write_result_bundle
from benchmark_engine.hardware.detection import detect_hardware
from benchmark_engine.reporting.compare import comparison_table
from benchmark_engine.reporting.html import render_html
from benchmark_engine.reporting.markdown import render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="greynoc-bench", description="GreyNOC AI/GPU Benchmark Engine")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run benchmark suite")
    run.add_argument("--config", default="configs/default.yaml")

    detect = sub.add_parser("detect", help="Detect GPU hardware")
    detect.add_argument("--device", default="auto", choices=["auto", "cuda", "rocm", "cpu"])

    report = sub.add_parser("report", help="Generate report from JSON result")
    report.add_argument("--input", required=True)
    report.add_argument("--format", default="markdown", choices=["markdown", "html", "json"])
    report.add_argument("--output")

    compare = sub.add_parser("compare", help="Compare two JSON result files")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output")

    visual = sub.add_parser("visual", help="Run visible local graphics stress")
    visual.add_argument("--duration", type=float, default=20.0)
    visual.add_argument("--objects", type=int, default=420)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(name)s: %(message)s")

    if args.command == "detect":
        info = detect_hardware(args.device)
        print(info)
        return 0

    if args.command == "run":
        config = load_config(args.config)
        result = run_benchmarks(config)
        paths = write_result_bundle(result, config.output_dir)
        print(f"Wrote JSON: {paths['json']}")
        print(f"Wrote Markdown: {paths['markdown']}")
        print(f"Wrote HTML: {paths['html']}")
        print(f"Composite score: {result.scores.composite_score}")
        return 0

    if args.command == "report":
        data = read_json(args.input)
        if args.format == "html":
            rendered = render_html(data)
            suffix = ".html"
        elif args.format == "json":
            rendered = Path(args.input).read_text(encoding="utf-8")
            suffix = ".json"
        else:
            rendered = render_markdown(data)
            suffix = ".md"
        output = Path(args.output) if args.output else Path(args.input).with_suffix(suffix)
        output.write_text(rendered, encoding="utf-8")
        print(f"Wrote report: {output}")
        return 0

    if args.command == "compare":
        table = comparison_table(read_json(args.baseline), read_json(args.candidate))
        if args.output:
            Path(args.output).write_text(table, encoding="utf-8")
            print(f"Wrote comparison: {args.output}")
        else:
            print(table)
        return 0

    if args.command == "visual":
        import tkinter as tk

        from benchmark_engine.workloads.visual import open_visual_stress

        root = tk.Tk()
        root.withdraw()
        window = open_visual_stress(root, duration_seconds=args.duration, objects=args.objects)
        window.protocol("WM_DELETE_WINDOW", root.destroy)
        root.mainloop()
        return 0

    parser.error("Unknown command")
    return 2
