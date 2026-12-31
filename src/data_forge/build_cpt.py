"""Build ``data/cpt.jsonl`` from the BornoBoonon Bangla Wikipedia corpus.

Chunking: paragraphs (blank-line separated) are accumulated into chunks of
about ``--chunk-chars`` characters (default 3000). That is a character-based
approximation of the notebook's 1024-token ``max_length`` — Bangla averages
roughly 2.5-3 characters per token in multilingual tokenizers, so a 3000-char
chunk is close to, and usually under, 1024 tokens. The trainer truncates
anything longer, so the approximation is safe, just not exact.

Cleaning (Data Forge): quality filter (min length, repetition, Bengali
script ratio) -> PII scrub -> exact dedup (normalized-text hash) ->
near-dedup via shared 8-word shingles (candidate pairs only, so it scales;
the O(n^2) ``deduplicate`` in ``dedup.py`` is for sample corpora) ->
contamination check against BhashaBench prompts (8-gram overlap; flagged
chunks are dropped).

By default the output is capped (``--max-mb 25``) with a deterministic
shuffle (seed 42) so the file is small enough to upload to Colab and still
samples the whole corpus. ``--full`` writes every kept chunk (the full
corpus version for a bigger run; expect ~150 MB, do not upload that to
Colab by hand — put it on Drive instead).

Usage (from repo root):
    PYTHONPATH=src python -m data_forge.build_cpt \
        --input ../bornoboonon/data/processed/train.txt
    PYTHONPATH=src python -m data_forge.build_cpt \
        --input C:\\BornoBoonon\\data\\processed\\train.txt --full \
        --output data/cpt_full.jsonl

Writes a JSON report next to the output (``<output>.report.json``) with
row counts at every stage. Source: Bengali Wikipedia, CC BY-SA — see
``docs/dataset_card.md`` license ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .contamination import contamination_report
from .dedup import exact_hash, normalize_text
from .pii import scrub_pii
from .quality import filter_quality

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH = REPO_ROOT / "data" / "bhashabench_seed.jsonl"


def chunk_paragraphs(text: str, chunk_chars: int) -> list[str]:
    """Accumulate blank-line paragraphs into ~chunk_chars chunks."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if buf and buf_len + len(para) > chunk_chars:
            chunks.append("\n\n".join(buf))
            buf, buf_len = [], 0
        # A single paragraph longer than the chunk size is hard-split.
        while len(para) > chunk_chars:
            chunks.append(para[:chunk_chars])
            para = para[chunk_chars:]
        if para:
            buf.append(para)
            buf_len += len(para) + 2
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def near_dedup(docs: list[dict[str, Any]], threshold: float = 0.85,
               shingle_n: int = 8) -> tuple[list[dict[str, Any]], int]:
    """Drop near-duplicates using an inverted index on hashed shingles.

    Only docs sharing at least one 8-word shingle are compared, so this is
    near-linear on real corpora. Similarity = Jaccard over shingle sets.
    """
    def shingle_hashes(text: str) -> set[int]:
        words = normalize_text(text).split()
        if len(words) < shingle_n:
            return {hash(tuple(words))} if words else set()
        # Built-in hash is fine here: shingles are only compared within
        # this single run, never persisted.
        return {
            hash(tuple(words[i:i + shingle_n]))
            for i in range(len(words) - shingle_n + 1)
        }

    kept: list[dict[str, Any]] = []
    kept_shingles: list[set[int]] = []
    index: dict[int, list[int]] = defaultdict(list)
    removed = 0
    for doc in docs:
        sh = shingle_hashes(doc["text"])
        # Bottom-k sketch: index/compare candidates only via the 32
        # smallest shingle hashes. Two docs with Jaccard >= 0.85 share
        # most of their sketch with overwhelming probability, and this
        # keeps candidate sets tiny (full-shingle indexing measured
        # ~37s per 3k chunks; sketch indexing is near-linear).
        sketch = sorted(sh)[:32]
        candidates: set[int] = set()
        for h in sketch:
            hits = index.get(h, ())
            if len(hits) <= 50:  # boilerplate guard
                candidates.update(hits)
        duplicate = False
        for ci in candidates:
            other = kept_shingles[ci]
            if not sh or not other:
                continue
            jaccard = len(sh & other) / len(sh | other)
            if jaccard >= threshold:
                duplicate = True
                break
        if duplicate:
            removed += 1
            continue
        idx = len(kept)
        kept.append(doc)
        kept_shingles.append(sh)
        for h in sketch:
            index[h].append(idx)
    return kept, removed


def build(input_path: Path, output_path: Path, *, chunk_chars: int = 3000,
          max_mb: float | None = 25.0, seed: int = 42,
          bench_path: Path | None = DEFAULT_BENCH) -> dict[str, Any]:
    text = input_path.read_text(encoding="utf-8")
    chunks = chunk_paragraphs(text, chunk_chars)
    docs = [{"id": f"cpt-{i}", "text": c} for i, c in enumerate(chunks)]

    # Repetition threshold: at 3000-char chunk length, natural Bangla prose
    # scores ~0.61-0.89 on 1-(unique/total words) (measured on this corpus),
    # so the sample-corpus default 0.6 would reject nearly everything.
    # 0.92 only catches genuinely degenerate/repetitive chunks.
    quality_kept, quality_rejected = filter_quality(
        docs, min_chars=200, max_repetition_ratio=0.92, min_bengali_ratio=0.5
    )

    pii_totals: dict[str, int] = {}
    scrubbed = []
    for doc in quality_kept:
        clean, counts = scrub_pii(doc["text"])
        for kind, n in counts.items():
            pii_totals[kind] = pii_totals.get(kind, 0) + n
        scrubbed.append({"id": doc["id"], "text": clean})

    seen: set[str] = set()
    exact_kept, exact_removed = [], 0
    for doc in scrubbed:
        h = exact_hash(doc["text"])
        if h in seen:
            exact_removed += 1
            continue
        seen.add(h)
        exact_kept.append(doc)

    near_kept, near_removed = near_dedup(exact_kept)

    contamination = None
    final = near_kept
    if bench_path is not None and bench_path.exists():
        prompts = []
        for line in bench_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                # Only prompts with >=8 words: shorter items shrink the
                # n-gram in contamination_report and flag common phrases
                # everywhere (measured: 1,499 false flags on this corpus).
                if row.get("prompt") and len(row["prompt"].split()) >= 8:
                    prompts.append(row["prompt"])
        contamination = contamination_report(final, prompts, n=8)
        flagged = {f["id"] for f in contamination["flagged"]}
        final = [d for d in final if d["id"] not in flagged]
    else:
        flagged = set()

    rng = random.Random(seed)
    rng.shuffle(final)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written, written_bytes = 0, 0
    cap = None if max_mb is None else int(max_mb * 1024 * 1024)
    with output_path.open("w", encoding="utf-8") as fh:
        for doc in final:
            line = json.dumps({"text": doc["text"]}, ensure_ascii=False) + "\n"
            size = len(line.encode("utf-8"))
            if cap is not None and written_bytes + size > cap:
                continue
            fh.write(line)
            written += 1
            written_bytes += size

    report = {
        "source": str(input_path),
        "source_license": "CC BY-SA (Bengali Wikipedia via BornoBoonon pipeline)",
        "chunk_chars": chunk_chars,
        "chunks_total": len(chunks),
        "quality_rejected": len(quality_rejected),
        "pii_scrubbed_totals": pii_totals,
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "contamination_flagged_dropped": len(flagged),
        "kept_after_cleaning": len(near_kept) - len(flagged),
        "rows_written": written,
        "bytes_written": written_bytes,
        "cap_mb": max_mb,
        "seed": seed,
        "output": str(output_path),
    }
    report_path = output_path.with_suffix(output_path.suffix + ".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True,
                        help="BornoBoonon processed train.txt path")
    parser.add_argument("--output", default=str(REPO_ROOT / "data" / "cpt.jsonl"))
    parser.add_argument("--chunk-chars", type=int, default=3000)
    parser.add_argument("--max-mb", type=float, default=25.0,
                        help="cap output size (Colab-uploadable); ignored with --full")
    parser.add_argument("--full", action="store_true",
                        help="write every kept chunk, no cap (full-corpus version)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"input not found: {input_path}", file=sys.stderr)
        return 2
    report = build(
        input_path, Path(args.output), chunk_chars=args.chunk_chars,
        max_mb=None if args.full else args.max_mb, seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
