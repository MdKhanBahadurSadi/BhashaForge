"""Report generation for a BhashaBench run (JSON + Markdown).

A run result is a dict::

    {
      "mode": "mock" | "endpoint" | "callable",
      "model": "<name or MOCK label>",
      "is_mock": bool,
      "results": [{"id", "category", "prompt", "response",
                   "passed", "score", "reason"}, ...],
    }

Mock runs are labelled in both the JSON (``is_mock: true``) and the
Markdown header, and must never be presented as real measurements.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

MOCK_BANNER = "⚠️ MOCK / SAMPLE RUN — NOT a real model measurement."


def summarise(run: dict) -> dict:
    """Category-wise and overall pass counts for a run."""
    per_cat: dict[str, dict] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in run.get("results", []):
        bucket = per_cat[r["category"]]
        bucket["total"] += 1
        bucket["passed"] += 1 if r["passed"] else 0
    categories = {}
    for cat, b in sorted(per_cat.items()):
        categories[cat] = {
            **b,
            "accuracy": round(b["passed"] / b["total"], 4) if b["total"] else 0.0,
        }
    total = sum(b["total"] for b in per_cat.values())
    passed = sum(b["passed"] for b in per_cat.values())
    return {
        "categories": categories,
        "overall": {
            "passed": passed,
            "total": total,
            "accuracy": round(passed / total, 4) if total else 0.0,
        },
    }


def to_markdown(run: dict) -> str:
    summary = summarise(run)
    lines = ["# BhashaBench report", ""]
    if run.get("is_mock"):
        lines += [f"> {MOCK_BANNER}", ""]
    lines += [
        f"- Mode: `{run.get('mode', '?')}`",
        f"- Model: `{run.get('model', '?')}`",
        f"- Overall: **{summary['overall']['passed']}/{summary['overall']['total']}**"
        f" ({summary['overall']['accuracy']:.1%})",
        "",
        "| Category | Passed | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for cat, b in summary["categories"].items():
        lines.append(f"| {cat} | {b['passed']} | {b['total']} | {b['accuracy']:.1%} |")
    lines += ["", "## Per-item results", ""]
    for r in run.get("results", []):
        mark = "✅" if r["passed"] else "❌"
        lines.append(f"- {mark} `{r['id']}` ({r['category']}) — {r['reason']}")
        lines.append(f"  - Prompt: {r['prompt']}")
        lines.append(f"  - Response: {r['response']!r}")
    lines.append("")
    return "\n".join(lines)


def write_reports(run: dict, out_dir: str | Path, stem: str = "bhashabench_report") -> dict:
    """Write ``<stem>.json`` and ``<stem>.md`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {**run, "summary": summarise(run)}
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(run), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
