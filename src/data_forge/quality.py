"""Text quality heuristics: length, script ratio, repetition.

These are cheap, explainable filters — not a learned quality model.
Thresholds come from config (data.quality) with sane defaults here.
"""

from __future__ import annotations

import re
from typing import Any

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _is_bengali(ch: str) -> bool:
    return "\u0980" <= ch <= "\u09ff"


def _is_latin(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def script_ratios(text: str) -> dict[str, float]:
    """Share of Bengali / Latin / other letters among all letters."""
    bengali = latin = other = 0
    for ch in text:
        if _is_bengali(ch):
            bengali += 1
        elif _is_latin(ch):
            latin += 1
        elif ch.isalpha():
            other += 1
    total = bengali + latin + other
    if total == 0:
        return {"bengali": 0.0, "english": 0.0, "other": 0.0}
    return {
        "bengali": round(bengali / total, 4),
        "english": round(latin / total, 4),
        "other": round(other / total, 4),
    }


def repetition_ratio(text: str) -> float:
    """1 - (unique words / total words). 0 = no repetition."""
    words = _WORD_RE.findall(text.lower())
    if not words:
        return 0.0
    return round(1.0 - len(set(words)) / len(words), 4)


def quality_report(
    text: str,
    min_chars: int = 40,
    max_repetition_ratio: float = 0.6,
    min_bengali_ratio: float = 0.0,
) -> dict[str, Any]:
    """Score one document; ``passes`` is False with reasons if filtered."""
    ratios = script_ratios(text)
    rep = repetition_ratio(text)
    reasons: list[str] = []
    if len(text.strip()) < min_chars:
        reasons.append(f"too_short (<{min_chars} chars)")
    if rep > max_repetition_ratio:
        reasons.append(f"too_repetitive (>{max_repetition_ratio})")
    if ratios["bengali"] < min_bengali_ratio:
        reasons.append(f"bengali_ratio {ratios['bengali']} < {min_bengali_ratio}")
    if ratios["bengali"] + ratios["english"] + ratios["other"] == 0:
        reasons.append("no_letters")
    return {
        "length_chars": len(text),
        "word_count": len(_WORD_RE.findall(text)),
        "script_ratios": ratios,
        "repetition_ratio": rep,
        "passes": not reasons,
        "reasons": reasons,
    }


def filter_quality(
    docs: list[dict[str, Any]], **kwargs: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split docs into (kept, rejected-with-quality-report)."""
    kept, rejected = [], []
    for doc in docs:
        report = quality_report(doc.get("text", ""), **kwargs)
        if report["passes"]:
            kept.append({**doc, "quality": report})
        else:
            rejected.append({**doc, "quality": report})
    return kept, rejected
