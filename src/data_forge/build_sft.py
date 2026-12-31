"""Build ``data/sft.jsonl`` from md-nishat-008/Bangla-Instruct (MIT).

Verified 2026-12-30: Hugging Face dataset ``md-nishat-008/Bangla-Instruct``
(TigerLLM, Raihan & Zampieri, ACL 2025), license **MIT** on the dataset
card, 342,391 instruction/response rows (867 MB CSV). Teacher models were
GPT-4o / Claude-3.5-Sonnet per the paper — recorded in the license ledger
(``docs/dataset_card.md``) so the provenance is never hidden.

Instead of downloading the whole 867 MB CSV, this script pulls a strided
sample through the HF datasets-server rows API (blocks of 100 rows spread
across the full dataset, so the subset is not just the first task type),
then filters: non-empty, length bounds, Bengali script ratio, exact dedup,
and contamination vs BhashaBench prompts. Output rows are chat format:
``{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}`` —
exactly what the Colab notebook / TRL SFTTrainer expects.

Usage (from repo root):
    PYTHONPATH=src python -m data_forge.build_sft               # ~8k rows
    PYTHONPATH=src python -m data_forge.build_sft --rows 50000  # bigger run

Writes ``<output>.report.json`` with counts at every stage. Needs internet;
fails loudly (non-zero exit) if the API is unreachable — it never fabricates
rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .contamination import contamination_report
from .dedup import exact_hash
from .quality import script_ratios

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_ID = "md-nishat-008/Bangla-Instruct"
TOTAL_ROWS = 342_391  # verified via datasets-server /info, 2026-12-30
ROWS_API = "https://datasets-server.huggingface.co/rows"
DEFAULT_BENCH = REPO_ROOT / "data" / "bhashabench_seed.jsonl"


def fetch_block(offset: int, length: int = 100) -> list[dict[str, str]]:
    params = urllib.parse.urlencode({
        "dataset": DATASET_ID, "config": "default", "split": "train",
        "offset": offset, "length": length,
    })
    url = f"{ROWS_API}?{params}"
    last_exc: Exception | None = None
    for _attempt in range(3):
        try:
            # Prefer curl when present: some proxied networks stall Python's
            # urllib/requests on this host while curl goes through fine
            # (measured 2026-12-30). Fall back to urllib otherwise.
            import shutil
            import subprocess

            if shutil.which("curl"):
                proc = subprocess.run(
                    ["curl", "-s", "--max-time", "60", url],
                    capture_output=True, timeout=90, check=True,
                )
                payload = json.loads(proc.stdout.decode("utf-8"))
            else:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "BhashaForge-data-forge"}
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            return [r["row"] for r in payload.get("rows", [])]
        except Exception as exc:  # transient timeouts are common on this API
            last_exc = exc
    raise RuntimeError(f"rows API failed at offset {offset}: {last_exc}")


def fetch_strided(target_rows: int) -> list[dict[str, str]]:
    """Fetch blocks of 100 spread evenly across the whole dataset."""
    from concurrent.futures import ThreadPoolExecutor

    blocks_needed = (target_rows + 99) // 100
    stride = max(100, TOTAL_ROWS // blocks_needed)
    offsets = [i * stride for i in range(blocks_needed)
               if i * stride < TOTAL_ROWS]
    rows: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for block in pool.map(fetch_block, offsets):
            rows.extend(block)
    return rows[:target_rows]


def build(output_path: Path, *, target_rows: int = 8000,
          bench_path: Path | None = DEFAULT_BENCH) -> dict[str, Any]:
    # Fetch extra to survive filtering.
    raw = fetch_strided(int(target_rows * 1.25))

    stats = {"fetched": len(raw), "empty_or_short": 0, "too_long": 0,
             "low_bengali_ratio": 0, "exact_duplicates": 0}
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, row in enumerate(raw):
        instruction = (row.get("instruction") or "").strip()
        response = (row.get("response") or "").strip()
        if len(instruction) < 5 or len(response) < 10:
            stats["empty_or_short"] += 1
            continue
        if len(instruction) + len(response) > 6000:
            stats["too_long"] += 1
            continue
        ratios = script_ratios(instruction + " " + response)
        if ratios["bengali"] < 0.4:
            stats["low_bengali_ratio"] += 1
            continue
        h = exact_hash(instruction)
        if h in seen:
            stats["exact_duplicates"] += 1
            continue
        seen.add(h)
        kept.append({"id": f"sft-{i}", "instruction": instruction,
                     "response": response})

    contamination_flagged = 0
    if bench_path is not None and bench_path.exists():
        prompts = []
        for line in bench_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                bench_row = json.loads(line)
                if bench_row.get("prompt") and len(bench_row["prompt"].split()) >= 8:
                    prompts.append(bench_row["prompt"])
        docs = [{"id": d["id"], "text": d["instruction"]} for d in kept]
        report = contamination_report(docs, prompts, n=8)
        flagged = {f["id"] for f in report["flagged"]}
        contamination_flagged = len(flagged)
        kept = [d for d in kept if d["id"] not in flagged]

    kept = kept[:target_rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written_bytes = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for doc in kept:
            line = json.dumps({"messages": [
                {"role": "user", "content": doc["instruction"]},
                {"role": "assistant", "content": doc["response"]},
            ]}, ensure_ascii=False) + "\n"
            fh.write(line)
            written_bytes += len(line.encode("utf-8"))

    report = {
        "source": f"Hugging Face {DATASET_ID} (TigerLLM Bangla-Instruct)",
        "source_license": "MIT (dataset card, verified 2026-12-30)",
        "source_total_rows": TOTAL_ROWS,
        "sampling": "strided blocks of 100 via datasets-server rows API",
        **stats,
        "contamination_flagged_dropped": contamination_flagged,
        "rows_written": len(kept),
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
    parser.add_argument("--output", default=str(REPO_ROOT / "data" / "sft.jsonl"))
    parser.add_argument("--rows", type=int, default=8000,
                        help="target rows after filtering (default 8000)")
    args = parser.parse_args(argv)
    try:
        report = build(Path(args.output), target_rows=args.rows)
    except Exception as exc:  # network/API failure must be loud, not faked
        print(f"SFT build failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
