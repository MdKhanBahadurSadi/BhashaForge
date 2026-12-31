"""Validate the Colab training data pack (cpt/sft/dpo jsonl schemas).

Usage (from repo root):
    PYTHONPATH=src python -m data_forge.validate_pack
    PYTHONPATH=src python -m data_forge.validate_pack data/cpt.jsonl ...

Exits non-zero and prints every problem if any row is invalid JSON or
breaks its schema. Schemas match ``notebooks/bhashaforge_colab.ipynb``:
cpt = {"text": str}, sft = {"messages": [{role, content}, ...]} with at
least one user and one assistant turn, dpo = {"prompt", "chosen",
"rejected"} all non-empty and chosen != rejected.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _check_cpt(row: dict) -> str | None:
    if not isinstance(row.get("text"), str) or not row["text"].strip():
        return "cpt row needs non-empty 'text'"
    return None


def _check_sft(row: dict) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return "sft row needs 'messages' with >=2 turns"
    roles = []
    for msg in messages:
        if not isinstance(msg, dict):
            return "sft message is not an object"
        if msg.get("role") not in ("system", "user", "assistant"):
            return f"sft message bad role {msg.get('role')!r}"
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return "sft message empty content"
        roles.append(msg["role"])
    if "user" not in roles or "assistant" not in roles:
        return "sft row needs a user and an assistant turn"
    return None


def _check_dpo(row: dict) -> str | None:
    for field in ("prompt", "chosen", "rejected"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            return f"dpo row needs non-empty {field!r}"
    if row["chosen"].strip() == row["rejected"].strip():
        return "dpo chosen == rejected"
    return None


CHECKS = {"cpt": _check_cpt, "sft": _check_sft, "dpo": _check_dpo}


def validate_file(path: Path) -> dict:
    kind = path.name.split(".")[0].split("_")[0]
    check = CHECKS.get(kind)
    problems: list[str] = []
    rows = 0
    if check is None:
        return {"file": str(path), "rows": 0,
                "problems": [f"unknown pack file kind {kind!r}"]}
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {lineno}: invalid JSON ({exc.msg})")
                continue
            problem = check(row)
            if problem:
                problems.append(f"line {lineno}: {problem}")
            if len(problems) >= 20:
                problems.append("... (stopping after 20 problems)")
                break
    return {"file": str(path), "kind": kind, "rows": rows,
            "bytes": path.stat().st_size, "problems": problems}


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    paths = [Path(a) for a in args] or [
        REPO_ROOT / "data" / name
        for name in ("cpt.jsonl", "sft.jsonl", "dpo.jsonl")
    ]
    ok = True
    for path in paths:
        if not path.exists():
            print(f"MISSING {path}")
            ok = False
            continue
        result = validate_file(path)
        status = "OK " if not result["problems"] else "FAIL"
        if result["problems"]:
            ok = False
        print(f"{status} {path.name}: {result['rows']} rows, "
              f"{result['bytes'] / 1e6:.2f} MB")
        for problem in result["problems"]:
            print(f"     {problem}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
