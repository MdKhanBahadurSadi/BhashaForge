"""Exact and near-duplicate detection.

Exact duplicates are found by hashing normalized text. Near-duplicates
use word-shingle Jaccard similarity against already-kept documents.
This is O(n^2) in the number of documents, which is fine for sample /
small corpora; a MinHash/LSH step is the scale-up path for the full
BornoBoonon corpus and is deliberately not faked here.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    """NFC-normalize, lowercase, drop punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).lower()
    words = _WORD_RE.findall(text)
    return " ".join(words)


def exact_hash(text: str) -> str:
    """SHA-256 of the normalized text (exact-duplicate key)."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Word n-gram shingles; short texts fall back to single words."""
    words = normalize_text(text).split()
    if len(words) < n:
        return {(w,) for w in words}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def deduplicate(
    docs: list[dict[str, Any]],
    near_threshold: float = 0.85,
    shingle_size: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split docs into (kept, removed). First occurrence wins.

    Each removed entry records ``duplicate_of`` (kept doc id),
    ``kind`` ("exact" or "near") and ``similarity``.
    """
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    kept_shingles: list[tuple[str, set]] = []

    for doc in docs:
        doc_id = str(doc.get("id", f"doc-{len(kept) + len(removed)}"))
        text = doc.get("text", "")
        digest = exact_hash(text)
        if digest in seen_hashes:
            removed.append({**doc, "duplicate_of": seen_hashes[digest],
                            "kind": "exact", "similarity": 1.0})
            continue
        doc_shingles = shingles(text, shingle_size)
        near_match: tuple[str, float] | None = None
        for kept_id, other in kept_shingles:
            sim = jaccard(doc_shingles, other)
            if sim >= near_threshold and (near_match is None or sim > near_match[1]):
                near_match = (kept_id, sim)
        if near_match is not None:
            removed.append({**doc, "duplicate_of": near_match[0],
                            "kind": "near", "similarity": round(near_match[1], 4)})
            continue
        seen_hashes[digest] = doc_id
        kept_shingles.append((doc_id, doc_shingles))
        kept.append(doc)
    return kept, removed
