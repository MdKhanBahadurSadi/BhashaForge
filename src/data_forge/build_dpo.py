"""Build ``data/dpo.jsonl`` (SEED) for the Colab smoke / first DPO run.

Two seed sources, both labelled — this is **seed data, not a full
preference dataset**:

1. Shakkho sample verdict -> ``shakkho_bridge.verdict_to_dpo`` converter
   (the real closed-loop path, exercised on the bundled sample report).
2. Hand-written seed pairs in ``data/sample/dpo_seed_handwritten.jsonl``
   (evidence-cautious chosen vs fabricated/overconfident rejected).

Real DPO data comes from running Shakkho on real questions and converting
its verdict reports — see ``docs/shakkho_integration.md``. Every output row
keeps a ``meta.source`` label so seed rows can be dropped later; TRL's
DPOTrainer reads prompt/chosen/rejected and ignores the extra column.

Usage (from repo root):
    PYTHONPATH=src python -m data_forge.build_dpo
    PYTHONPATH=src python -m data_forge.build_dpo \
        --verdict-dir path/to/shakkho/reports   # add real verdict reports
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from shakkho_bridge.verdict_to_dpo import convert_report  # noqa: E402

SAMPLE_VERDICT = REPO_ROOT / "src" / "shakkho_bridge" / "sample_verdict.json"
HANDWRITTEN = REPO_ROOT / "data" / "sample" / "dpo_seed_handwritten.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build(output_path: Path, verdict_dir: Path | None = None) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    sample_report = json.loads(SAMPLE_VERDICT.read_text(encoding="utf-8"))
    sample_pairs = convert_report(sample_report)
    for pair in sample_pairs:
        pair.setdefault("meta", {})["source"] = "shakkho-sample-verdict (seed)"
    pairs.extend(sample_pairs)
    counts["shakkho_sample_verdict_seed"] = len(sample_pairs)

    if HANDWRITTEN.exists():
        handwritten = _load_jsonl(HANDWRITTEN)
        for pair in handwritten:
            pair.setdefault("meta", {})["source"] = "seed-handwritten"
        pairs.extend(handwritten)
        counts["seed_handwritten"] = len(handwritten)

    if verdict_dir is not None:
        real = 0
        for report_path in sorted(verdict_dir.glob("*.json")):
            report = json.loads(report_path.read_text(encoding="utf-8"))
            converted = convert_report(report)
            for pair in converted:
                pair.setdefault("meta", {})["source"] = f"shakkho-verdict:{report_path.name}"
            pairs.extend(converted)
            real += len(converted)
        counts["shakkho_real_verdicts"] = real

    # Exact dedup on prompt+chosen.
    seen: set[tuple[str, str]] = set()
    unique = []
    for pair in pairs:
        key = (pair["prompt"].strip(), pair["chosen"].strip())
        if key in seen:
            continue
        seen.add(key)
        unique.append(pair)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written_bytes = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for pair in unique:
            line = json.dumps(pair, ensure_ascii=False) + "\n"
            fh.write(line)
            written_bytes += len(line.encode("utf-8"))

    report = {
        "label": "SEED — not a full preference dataset",
        "counts_by_source": counts,
        "duplicates_removed": len(pairs) - len(unique),
        "rows_written": len(unique),
        "bytes_written": written_bytes,
        "output": str(output_path),
    }
    report_path = output_path.with_suffix(output_path.suffix + ".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(REPO_ROOT / "data" / "dpo.jsonl"))
    parser.add_argument("--verdict-dir", default=None,
                        help="directory of real Shakkho verdict report JSONs")
    args = parser.parse_args(argv)
    report = build(Path(args.output),
                   Path(args.verdict_dir) if args.verdict_dir else None)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
