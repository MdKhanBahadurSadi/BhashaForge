"""Corpus preparation pipeline: load -> quality -> PII -> dedup -> report.

Usage (from repo root):
    PYTHONPATH=src python -m data_forge.pipeline --sample
    PYTHONPATH=src python -m data_forge.pipeline --input corpus.jsonl \
        --benchmark bhashabench.jsonl --output cleaned.jsonl
    PYTHONPATH=src python -m data_forge.pipeline --bornoboonon

``--bornoboonon`` reads the BornoBoonon processed-corpus path from
config (data.bornoboonon_processed_path, a PC path string). On any
machine where that path does not exist it fails with a clear message
instead of pretending to have processed the real corpus.
Sample mode is always labelled "sample" in its output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .contamination import contamination_report
from .dedup import deduplicate
from .license_ledger import sample_ledger
from .pii import scrub_pii
from .quality import filter_quality

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_corpus(path: str | Path) -> list[dict[str, Any]]:
    """Load docs from a .jsonl / .json / .txt file or a directory of them.

    JSONL/JSON docs need a ``text`` field. A .txt file becomes one doc
    per blank-line-separated paragraph.
    """
    path = Path(path)
    if path.is_dir():
        docs: list[dict[str, Any]] = []
        for child in sorted(path.rglob("*")):
            if child.suffix.lower() in (".jsonl", ".json", ".txt"):
                docs.extend(load_corpus(child))
        return docs
    if not path.exists():
        raise FileNotFoundError(f"Corpus path not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        docs = []
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row.setdefault("id", f"{path.stem}-{i}")
            docs.append(row)
        return docs
    if suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("documents", [])
        for i, row in enumerate(rows):
            row.setdefault("id", f"{path.stem}-{i}")
        return rows
    if suffix == ".txt":
        paragraphs = [
            p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip()
        ]
        return [{"id": f"{path.stem}-{i}", "text": p} for i, p in enumerate(paragraphs)]
    raise ValueError(f"Unsupported corpus format: {path.suffix} (use .jsonl, .json or .txt)")


def prepare_corpus(
    docs: list[dict[str, Any]],
    *,
    min_chars: int = 40,
    max_repetition_ratio: float = 0.6,
    near_threshold: float = 0.85,
    benchmark_items: list[dict[str, Any] | str] | None = None,
    contamination_ngram: int = 8,
    sample: bool = False,
) -> dict[str, Any]:
    """Run quality -> PII scrub -> dedup (+ optional contamination)."""
    quality_kept, quality_rejected = filter_quality(
        docs, min_chars=min_chars, max_repetition_ratio=max_repetition_ratio
    )

    pii_totals: dict[str, int] = {}
    scrubbed: list[dict[str, Any]] = []
    for doc in quality_kept:
        clean, counts = scrub_pii(doc.get("text", ""))
        for kind, n in counts.items():
            pii_totals[kind] = pii_totals.get(kind, 0) + n
        scrubbed.append({**doc, "text": clean, "pii_scrubbed": counts})

    kept, duplicates = deduplicate(scrubbed, near_threshold=near_threshold)

    result: dict[str, Any] = {
        "mode": "sample" if sample else "real",
        "input_docs": len(docs),
        "quality_rejected": [
            {"id": d.get("id"), "reasons": d["quality"]["reasons"]}
            for d in quality_rejected
        ],
        "pii_scrubbed_totals": pii_totals,
        "duplicates_removed": [
            {"id": d.get("id"), "duplicate_of": d["duplicate_of"],
             "kind": d["kind"], "similarity": d["similarity"]}
            for d in duplicates
        ],
        "kept_docs": len(kept),
        "documents": kept,
    }
    if benchmark_items is not None:
        result["contamination"] = contamination_report(
            kept, benchmark_items, n=contamination_ngram
        )
    return result


def _load_config_values(config_path: str | None) -> dict[str, Any]:
    try:
        from bhashaforge.config import load_config

        return load_config(config_path) if config_path else load_config()
    except Exception:
        return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BhashaForge data-forge pipeline")
    parser.add_argument("--sample", action="store_true",
                        help="run on data/sample/sample_corpus.jsonl (demo, labelled sample)")
    parser.add_argument("--input", help="corpus path (.jsonl/.json/.txt or directory)")
    parser.add_argument("--bornoboonon", action="store_true",
                        help="use data.bornoboonon_processed_path from config")
    parser.add_argument("--benchmark", help="benchmark file for contamination check")
    parser.add_argument("--output", help="write kept docs as JSONL here")
    parser.add_argument("--config", help="config YAML path (default configs/default.yaml)")
    args = parser.parse_args(argv)

    config = _load_config_values(args.config)
    data_cfg = config.get("data") or {}
    quality_cfg = data_cfg.get("quality") or {}

    sample = bool(args.sample)
    if sample:
        input_path = REPO_ROOT / data_cfg.get(
            "sample_corpus_path", "data/sample/sample_corpus.jsonl")
    elif args.bornoboonon:
        input_path = Path(data_cfg.get("bornoboonon_processed_path", ""))
        if not input_path.exists():
            print(
                "ERROR: BornoBoonon processed corpus not found at "
                f"{input_path} — that path lives on Sadi's PC. "
                "Run with --sample for the demo corpus instead.",
                file=sys.stderr,
            )
            return 2
    elif args.input:
        input_path = Path(args.input)
    else:
        parser.error("one of --sample, --input or --bornoboonon is required")

    docs = load_corpus(input_path)
    benchmark_items = load_corpus(args.benchmark) if args.benchmark else None
    result = prepare_corpus(
        docs,
        min_chars=quality_cfg.get("min_chars", 40),
        max_repetition_ratio=quality_cfg.get("max_repetition_ratio", 0.6),
        near_threshold=data_cfg.get("dedup_near_threshold", 0.85),
        benchmark_items=benchmark_items,
        contamination_ngram=data_cfg.get("contamination_ngram", 8),
        sample=sample,
    )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for doc in result["documents"]:
                fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    summary = {k: v for k, v in result.items() if k != "documents"}
    summary["kept_ids"] = [d.get("id") for d in result["documents"]]
    if sample:
        summary["license_ledger_problems"] = sample_ledger().validate()
        summary["note"] = "SAMPLE/demo run on hand-written sample data — not real corpus stats."
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
