"""PII scrubbing for Bangladeshi text.

Covers BD mobile numbers (01XXXXXXXXX, optionally +880-prefixed),
email addresses, and NID-like digit sequences (10/13/17 digits).
This is pattern-based scrubbing, not a guarantee: names, addresses
and other identifiers need human review before any real release.
"""

from __future__ import annotations

import re
from typing import Any

# Order matters: email first, then phone, then NID-like digits, so a
# phone number is never half-eaten by the generic digit patterns.
_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("bd_phone", re.compile(r"(?<!\d)(?:\+?880|0)1[3-9]\d{8}(?!\d)"), "[PHONE]"),
    ("nid_like", re.compile(r"(?<!\d)(?:\d{17}|\d{13}|\d{10})(?!\d)"), "[NID]"),
]


def _mask(value: str) -> str:
    if len(value) <= 4:
        return "***"
    return value[:2] + "***" + value[-2:]


def find_pii(text: str) -> list[dict[str, Any]]:
    """Return masked findings (type, masked value, span). Never raw PII."""
    findings: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for kind, pattern, _ in _PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < o_end and end > o_start for o_start, o_end in occupied):
                continue
            occupied.append((start, end))
            findings.append({
                "type": kind,
                "masked": _mask(match.group()),
                "start": start,
                "end": end,
            })
    return sorted(findings, key=lambda f: f["start"])


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with placeholders; return (clean_text, counts_by_type)."""
    counts: dict[str, int] = {}
    clean = text
    for kind, pattern, placeholder in _PATTERNS:
        clean, n = pattern.subn(placeholder, clean)
        if n:
            counts[kind] = counts.get(kind, 0) + n
    return clean, counts
