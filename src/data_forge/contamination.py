"""Benchmark contamination check via word n-gram overlap.

A training document that shares a long word n-gram with a benchmark
item (BhashaBench / lm-eval Bangla tasks) is flagged so it can be
removed before training — otherwise eval scores would be inflated.
Short benchmark items use their full text as the n-gram.
"""

from __future__ import annotations

from typing import Any

from .dedup import normalize_text


def word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = normalize_text(text).split()
    if not words:
        return set()
    if len(words) <= n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def contamination_report(
    docs: list[dict[str, Any]],
    benchmark_items: list[dict[str, Any] | str],
    n: int = 8,
) -> dict[str, Any]:
    """Flag docs sharing any word n-gram with any benchmark item.

    Benchmark items may be plain strings or dicts with a ``text`` /
    ``question`` field. Returns per-doc flags plus summary counts.
    """
    # Group benchmark n-grams by their effective n (short items shrink n).
    bench_by_n: dict[int, set[tuple[str, ...]]] = {}
    for item in benchmark_items:
        text = item if isinstance(item, str) else str(
            item.get("text") or item.get("question") or ""
        )
        words = normalize_text(text).split()
        if not words:
            continue
        eff_n = min(n, len(words))
        bench_by_n.setdefault(eff_n, set()).update(word_ngrams(text, eff_n))

    flagged: list[dict[str, Any]] = []
    clean_ids: list[str] = []
    for doc in docs:
        doc_id = str(doc.get("id", ""))
        text = doc.get("text", "")
        overlaps = 0
        for eff_n, bench_grams in bench_by_n.items():
            overlaps += len(word_ngrams(text, eff_n) & bench_grams)
        if overlaps:
            flagged.append({"id": doc_id, "shared_ngrams": overlaps, "ngram_size": n})
        else:
            clean_ids.append(doc_id)

    return {
        "ngram_size": n,
        "benchmark_items": len(benchmark_items),
        "docs_checked": len(docs),
        "flagged": flagged,
        "clean_ids": clean_ids,
        "contamination_rate": round(len(flagged) / len(docs), 4) if docs else 0.0,
    }
