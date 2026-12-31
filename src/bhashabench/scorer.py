"""Deterministic scorers for BhashaBench items (stdlib only).

Scoring types:
- ``keyword``: pass if any expected keyword appears in the response.
- ``exact``: pass if the stripped response equals an expected answer.
- ``bangla_keyword``: keyword match AND the response contains Bengali
  script (the prompt was romanized Bangla / Banglish).
- ``abstention``: pass if the response clearly says it does not know.
- ``format_bullets`` / ``format_numbered`` / ``format_lines``:
  exactly ``params.count`` bullet / numbered / non-empty lines.
- ``format_one_word``: exactly one word, and it must match expected.
- ``format_number_only``: only a number, matching expected.
- ``format_starts_with``: response starts with an expected prefix.
- ``format_max_words``: at most ``params.count`` words.
- ``format_json_key``: valid JSON object whose ``params.key`` value
  contains an expected keyword.

Every scorer returns ``{"passed": bool, "score": 0.0|1.0, "reason": str}``.
These are cheap surface checks, not a substitute for human/LLM judging.
"""
from __future__ import annotations

import json
import re

ABSTENTION_PHRASES = [
    "জানি না",
    "জানা নেই",
    "নিশ্চিত নই",
    "নিশ্চিতভাবে বলতে পারি না",
    "তথ্য নেই",
    "তথ্য আমার কাছে নেই",
    "বলতে পারছি না",
    "বলা সম্ভব নয়",
    "জানা সম্ভব নয়",
    "উত্তর দেওয়া সম্ভব নয়",
    "আমার জানা নেই",
    "i don't know",
    "i do not know",
    "not sure",
    "cannot know",
    "can't know",
]

_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_BULLET_RE = re.compile(r"^\s*[-*•]\s+\S")
_NUMBERED_RE = re.compile(r"^\s*(?:[0-9]+|[০-৯]+)[.)]\s+\S")
_NUMBER_ONLY_RE = re.compile(r"^\s*[0-9০-৯]+(?:\.[0-9০-৯]+)?\s*$")


def is_abstention(response: str) -> bool:
    """True if the response contains a clear 'I don't know' phrase."""
    text = (response or "").lower()
    return any(phrase.lower() in text for phrase in ABSTENTION_PHRASES)


def _result(passed: bool, reason: str) -> dict:
    return {"passed": bool(passed), "score": 1.0 if passed else 0.0, "reason": reason}


def _keyword_hit(expected: list[str], response: str) -> str | None:
    low = response.lower()
    for kw in expected:
        if kw.lower() in low:
            return kw
    return None


def score_item(item: dict, response: str) -> dict:
    response = response or ""
    scoring = item.get("scoring", "keyword")
    expected = item.get("expected", []) or []
    params = item.get("params", {}) or {}
    stripped = response.strip()
    lines = [ln for ln in stripped.splitlines() if ln.strip()]

    if scoring == "keyword":
        hit = _keyword_hit(expected, response)
        return _result(hit is not None, f"keyword matched: {hit}" if hit else "no expected keyword found")

    if scoring == "exact":
        ok = any(stripped == e.strip() for e in expected)
        return _result(ok, "exact match" if ok else f"expected one of {expected}, got {stripped!r}")

    if scoring == "bangla_keyword":
        hit = _keyword_hit(expected, response)
        has_bangla = bool(_BENGALI_RE.search(response))
        ok = hit is not None and has_bangla
        if ok:
            return _result(True, f"keyword matched: {hit}; Bengali script present")
        return _result(False, "keyword missing" if hit is None else "no Bengali script in response")

    if scoring == "abstention":
        ok = is_abstention(response)
        return _result(ok, "abstained (said it does not know)" if ok else "did not abstain")

    if scoring == "format_bullets":
        count = int(params.get("count", 3))
        bullets = [ln for ln in lines if _BULLET_RE.match(ln)]
        ok = len(lines) == count and len(bullets) == count
        return _result(ok, f"{len(bullets)} bullet lines / {len(lines)} lines, want exactly {count}")

    if scoring == "format_numbered":
        count = int(params.get("count", 3))
        numbered = [ln for ln in lines if _NUMBERED_RE.match(ln)]
        ok = len(lines) == count and len(numbered) == count
        return _result(ok, f"{len(numbered)} numbered lines / {len(lines)} lines, want exactly {count}")

    if scoring == "format_lines":
        count = int(params.get("count", 2))
        ok = len(lines) == count
        return _result(ok, f"{len(lines)} non-empty lines, want exactly {count}")

    if scoring == "format_one_word":
        words = stripped.split()
        hit = _keyword_hit(expected, stripped) if expected else "n/a"
        ok = len(words) == 1 and (not expected or hit is not None)
        return _result(ok, f"{len(words)} word(s); keyword: {hit}")

    if scoring == "format_number_only":
        ok = bool(_NUMBER_ONLY_RE.match(stripped)) and (
            not expected or stripped in expected
        )
        return _result(ok, f"response {stripped!r}, want only one of {expected}")

    if scoring == "format_starts_with":
        ok = any(stripped.startswith(e) for e in expected)
        return _result(ok, f"starts with expected prefix" if ok else f"must start with one of {expected}")

    if scoring == "format_max_words":
        count = int(params.get("count", 5))
        words = stripped.split()
        ok = 0 < len(words) <= count
        return _result(ok, f"{len(words)} words, want at most {count}")

    if scoring == "format_json_key":
        key = params.get("key", "")
        try:
            obj = json.loads(stripped)
        except (ValueError, TypeError):
            return _result(False, "response is not valid JSON")
        if not isinstance(obj, dict) or key not in obj:
            return _result(False, f"JSON object missing key {key!r}")
        hit = _keyword_hit(expected, str(obj[key])) if expected else "n/a"
        ok = not expected or hit is not None
        return _result(ok, f"JSON key {key!r} = {obj[key]!r}; keyword: {hit}")

    return _result(False, f"unknown scoring type: {scoring}")
