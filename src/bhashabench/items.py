"""BhashaBench seed items loader.

Seed data lives in ``data/bhashabench_seed.jsonl`` at the repo root
(5 categories x 10 items = 50 items). Each item is a dict with:
``id``, ``category``, ``prompt``, ``expected`` (list of acceptable
keywords/answers; empty for pure format/abstention items),
``scoring`` (scoring type understood by :mod:`bhashabench.scorer`)
and optionally ``params``.
"""
from __future__ import annotations

import json
from pathlib import Path

CATEGORIES = [
    "grammar",
    "factuality",
    "instruction_following",
    "banglish",
    "abstention",
]


def default_seed_path() -> Path:
    # src/bhashabench/items.py -> repo root is two levels up from src/
    return Path(__file__).resolve().parents[2] / "data" / "bhashabench_seed.jsonl"


def load_items(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else default_seed_path()
    items = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items
