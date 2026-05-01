from __future__ import annotations

from typing import Any


def comparison_table(baseline: dict[str, Any], candidate: dict[str, Any]) -> str:
    rows = [
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric in [
        "raw_gpu_score",
        "ai_inference_score",
        "memory_score",
        "efficiency_score",
        "stability_score",
        "composite_score",
    ]:
        base = float(baseline["scores"][metric])
        cand = float(candidate["scores"][metric])
        rows.append(f"| {metric} | {base:.2f} | {cand:.2f} | {cand - base:+.2f} |")
    return "\n".join(rows)
