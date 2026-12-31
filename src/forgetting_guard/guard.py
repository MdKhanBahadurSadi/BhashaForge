"""Catastrophic-forgetting guard.

Bangla fine-tuning can quietly damage English and coding ability.
This guard runs a small fixed set (10 English + 10 code items,
``data/forgetting_seed.jsonl``) against the model *before* and *after*
training and reports the delta per category. A drop beyond
``threshold`` (default 10 percentage points) is flagged as a regression.

Usage::

    PYTHONPATH=src python -m forgetting_guard.guard --mock
    # or in Python:
    from forgetting_guard import compare
    report = compare(before_fn, after_fn)   # callables: prompt -> str

``--mock`` uses canned responses and is labelled MOCK everywhere;
it only exercises the plumbing, never report it as a measurement.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

MOCK_BANNER = "⚠️ MOCK / SAMPLE RUN — NOT a real model measurement."
DEFAULT_THRESHOLD = 0.10  # 10 percentage points


def default_seed_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "forgetting_seed.jsonl"


def load_items(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else default_seed_path()
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _passed(item: dict, response: str) -> bool:
    low = (response or "").lower()
    return any(kw.lower() in low for kw in item.get("expected", []))


def _accuracy(items: list[dict], model_fn: Callable[[str], str]) -> dict:
    per_cat: dict[str, dict] = {}
    details = []
    for item in items:
        response = model_fn(item["prompt"])
        ok = _passed(item, response)
        bucket = per_cat.setdefault(item["category"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += 1 if ok else 0
        details.append({"id": item["id"], "category": item["category"],
                        "response": response, "passed": ok})
    for bucket in per_cat.values():
        bucket["accuracy"] = round(bucket["passed"] / bucket["total"], 4) if bucket["total"] else 0.0
    total = sum(b["total"] for b in per_cat.values())
    passed = sum(b["passed"] for b in per_cat.values())
    return {
        "categories": per_cat,
        "overall": {"passed": passed, "total": total,
                    "accuracy": round(passed / total, 4) if total else 0.0},
        "details": details,
    }


def compare(before_fn: Callable[[str], str], after_fn: Callable[[str], str],
            items: list[dict] | None = None,
            threshold: float = DEFAULT_THRESHOLD,
            is_mock: bool = False) -> dict:
    """Before/after delta report. ``regression`` flags a big drop."""
    items = items if items is not None else load_items()
    before = _accuracy(items, before_fn)
    after = _accuracy(items, after_fn)
    deltas = {}
    for cat in sorted(set(before["categories"]) | set(after["categories"])):
        b = before["categories"].get(cat, {}).get("accuracy", 0.0)
        a = after["categories"].get(cat, {}).get("accuracy", 0.0)
        deltas[cat] = {"before": b, "after": a, "delta": round(a - b, 4),
                       "regression": (a - b) < -threshold}
    overall_delta = round(after["overall"]["accuracy"] - before["overall"]["accuracy"], 4)
    return {
        "is_mock": is_mock,
        "threshold": threshold,
        "before": before,
        "after": after,
        "deltas": deltas,
        "overall_delta": overall_delta,
        "regression": overall_delta < -threshold or any(d["regression"] for d in deltas.values()),
    }


def _mock_before(item: dict) -> str:
    # Canned: "before" mock answers everything with the first expected
    # keyword; "after" mock misses every 5th item, to show a delta.
    return item["expected"][0] if item.get("expected") else ""


def run_mock_comparison(items: list[dict] | None = None) -> dict:
    items = items if items is not None else load_items()
    by_prompt = {it["prompt"]: (i, it) for i, it in enumerate(items)}

    def before_fn(prompt: str) -> str:
        return _mock_before(by_prompt[prompt][1])

    def after_fn(prompt: str) -> str:
        i, item = by_prompt[prompt]
        return "I don't know." if i % 5 == 4 else _mock_before(item)

    return compare(before_fn, after_fn, items=items, is_mock=True)


def to_markdown(report: dict) -> str:
    lines = ["# Forgetting guard — before/after delta", ""]
    if report.get("is_mock"):
        lines += [f"> {MOCK_BANNER}", ""]
    lines += [
        f"- Regression threshold: {report['threshold']:.0%} drop",
        f"- Overall delta: **{report['overall_delta']:+.1%}**"
        f" ({report['before']['overall']['accuracy']:.1%} → {report['after']['overall']['accuracy']:.1%})",
        f"- Regression flagged: **{'YES ⚠️' if report['regression'] else 'no'}**",
        "",
        "| Category | Before | After | Delta | Regression |",
        "|---|---:|---:|---:|---|",
    ]
    for cat, d in report["deltas"].items():
        lines.append(f"| {cat} | {d['before']:.1%} | {d['after']:.1%} |"
                     f" {d['delta']:+.1%} | {'YES ⚠️' if d['regression'] else 'no'} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forgetting guard before/after check.")
    parser.add_argument("--mock", action="store_true",
                        help="canned MOCK responses (not a real model)")
    parser.add_argument("--items", default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--out-dir", default=None, help="write JSON+Markdown delta report here")
    args = parser.parse_args(argv)

    if not args.mock:
        parser.error("only --mock is wired in the CLI; use compare(before_fn, after_fn) "
                     "from Python (e.g. with bhashabench.runner.endpoint_model) for real models")
        return 2

    print(MOCK_BANNER)
    items = load_items(args.items)
    report = run_mock_comparison(items)
    report["threshold"] = args.threshold
    print(to_markdown(report))
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "forgetting_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "forgetting_report.md").write_text(to_markdown(report), encoding="utf-8")
        print(f"Wrote reports to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
