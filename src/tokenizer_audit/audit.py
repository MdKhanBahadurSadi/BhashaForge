"""Bangla vs English tokenizer fertility / cost audit.

Three encoding backends, always labelled in the output so numbers are
never mistaken for each other:

1. ``hf:<model>``        — real Hugging Face tokenizer (needs the
                           optional ``transformers`` package + download).
2. ``bornoboonon-bpe``   — BornoBoonon's own BPE ``tokenizer.json``
                           (tokenizers format), greedy longest-match
                           over its vocab; stdlib only.
3. ``byte-fallback``     — no tokenizer available: 1 token per UTF-8
                           byte. This is a labelled fallback showing
                           the raw byte cost (Bengali chars are 3 bytes
                           in UTF-8, ASCII English 1 byte), NOT a real
                           tokenizer's behaviour.

Metrics per language: tokens, chars, words, fertility (tokens/word),
bytes/token. Cost: given a user-supplied price per 1M tokens, the
audit computes cost per pair and per language — the price is an
input assumption, never a hard-coded claim about any provider.

Usage (from repo root):
    PYTHONPATH=src python -m tokenizer_audit.audit
    PYTHONPATH=src python -m tokenizer_audit.audit --hf Qwen/Qwen2.5-1.5B-Instruct
    PYTHONPATH=src python -m tokenizer_audit.audit --bornoboonon-tokenizer path/to/tokenizer.json
    PYTHONPATH=src python -m tokenizer_audit.audit --price-per-1m 1.00
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

from .sample_texts import SAMPLE_PAIRS

EncodeFn = Callable[[str], list]


def byte_fallback_encode(text: str) -> list[int]:
    """Fallback encoding: one token per UTF-8 byte (labelled fallback)."""
    return list(text.encode("utf-8"))


def load_bornoboonon_bpe(path: str | Path) -> EncodeFn:
    """Load a tokenizers-format BPE tokenizer.json (BornoBoonon).

    Uses greedy longest-match over the vocab — an approximation of BPE
    merge order, labelled as such. Raises clearly if the file is
    missing or not in the expected format.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"BornoBoonon tokenizer.json not found: {path} "
            "(it lives with the BornoBoonon project on Sadi's PC)"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = (data.get("model") or {}).get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"No model.vocab found in {path} — not a tokenizers BPE file?")
    # Longest tokens first for greedy matching; skip special-token brackets.
    tokens = sorted((t for t in vocab if t), key=len, reverse=True)
    max_len = max(len(t) for t in tokens)

    def encode(text: str) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(text):
            matched = None
            for length in range(min(max_len, len(text) - i), 0, -1):
                piece = text[i : i + length]
                if piece in vocab:
                    matched = piece
                    break
            if matched is None:  # unknown char: count as one token
                matched = text[i]
            out.append(matched)
            i += len(matched)
        return out

    return encode


def load_hf_tokenizer(model_name: str) -> EncodeFn:
    """Load a real HF tokenizer; clear error if transformers is absent."""
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "transformers is not installed (it is a training dependency, "
            "not a core/demo one). Install it or use the byte fallback / "
            "BornoBoonon BPE options."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return lambda text: tokenizer.encode(text)


def _text_stats(text: str, encode: EncodeFn, price_per_1m: float | None) -> dict[str, Any]:
    tokens = len(encode(text))
    words = len(text.split())
    n_bytes = len(text.encode("utf-8"))
    stats: dict[str, Any] = {
        "tokens": tokens,
        "chars": len(text),
        "words": words,
        "bytes": n_bytes,
        "fertility_tokens_per_word": round(tokens / words, 4) if words else 0.0,
        "bytes_per_token": round(n_bytes / tokens, 4) if tokens else 0.0,
    }
    if price_per_1m is not None:
        stats["cost_at_price_per_1m"] = round(tokens / 1_000_000 * price_per_1m, 8)
    return stats


def audit_pairs(
    pairs: list[dict[str, Any]],
    encode: EncodeFn,
    tokenizer_label: str,
    price_per_1m: float | None = None,
) -> dict[str, Any]:
    """Audit parallel bn/en pairs; returns per-pair rows + aggregates."""
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        bn = _text_stats(pair["bn"], encode, price_per_1m)
        en = _text_stats(pair["en"], encode, price_per_1m)
        rows.append({
            "id": pair.get("id", ""),
            "sample": bool(pair.get("sample", False)),
            "bn": bn,
            "en": en,
            "bn_en_token_ratio": round(bn["tokens"] / en["tokens"], 4) if en["tokens"] else None,
        })

    def aggregate(lang: str) -> dict[str, Any]:
        total_tokens = sum(r[lang]["tokens"] for r in rows)
        total_words = sum(r[lang]["words"] for r in rows)
        total_bytes = sum(r[lang]["bytes"] for r in rows)
        agg: dict[str, Any] = {
            "total_tokens": total_tokens,
            "total_words": total_words,
            "fertility_tokens_per_word": round(total_tokens / total_words, 4) if total_words else 0.0,
            "bytes_per_token": round(total_bytes / total_tokens, 4) if total_tokens else 0.0,
        }
        if price_per_1m is not None:
            agg["cost_at_price_per_1m"] = round(total_tokens / 1_000_000 * price_per_1m, 8)
        return agg

    bn_agg, en_agg = aggregate("bn"), aggregate("en")
    return {
        "tokenizer": tokenizer_label,
        "pairs": len(rows),
        "sample_data": all(r["sample"] for r in rows) if rows else False,
        "price_per_1m_tokens_input": price_per_1m,
        "aggregate": {
            "bn": bn_agg,
            "en": en_agg,
            "bn_en_token_ratio": round(
                bn_agg["total_tokens"] / en_agg["total_tokens"], 4
            ) if en_agg["total_tokens"] else None,
        },
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BhashaForge tokenizer audit (sample pairs)")
    parser.add_argument("--hf", metavar="MODEL",
                        help="use a real HF tokenizer, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--bornoboonon-tokenizer", metavar="PATH",
                        help="path to BornoBoonon BPE tokenizer.json")
    parser.add_argument("--price-per-1m", type=float, default=None,
                        help="your assumed price per 1M tokens (input assumption, "
                             "used only to compute relative cost)")
    parser.add_argument("--json", action="store_true", help="print full JSON report")
    args = parser.parse_args(argv)

    if args.hf:
        try:
            encode = load_hf_tokenizer(args.hf)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        label = f"hf:{args.hf}"
    elif args.bornoboonon_tokenizer:
        try:
            encode = load_bornoboonon_bpe(args.bornoboonon_tokenizer)
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        label = "bornoboonon-bpe (greedy longest-match over vocab)"
    else:
        encode = byte_fallback_encode
        label = "byte-fallback (1 token = 1 UTF-8 byte; NOT a real tokenizer)"

    report = audit_pairs(SAMPLE_PAIRS, encode, label, price_per_1m=args.price_per_1m)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    agg = report["aggregate"]
    print("Tokenizer audit — SAMPLE parallel Bangla/English pairs "
          f"({report['pairs']} pairs, hand-written demo data)")
    print(f"Tokenizer: {label}")
    print(f"{'id':<16}{'bn tok':>8}{'en tok':>8}{'bn/en':>8}"
          f"{'bn fert':>10}{'en fert':>10}{'bn B/tok':>10}{'en B/tok':>10}")
    for row in report["rows"]:
        print(f"{row['id']:<16}{row['bn']['tokens']:>8}{row['en']['tokens']:>8}"
              f"{row['bn_en_token_ratio']:>8}"
              f"{row['bn']['fertility_tokens_per_word']:>10}"
              f"{row['en']['fertility_tokens_per_word']:>10}"
              f"{row['bn']['bytes_per_token']:>10}"
              f"{row['en']['bytes_per_token']:>10}")
    print(f"Aggregate: bn {agg['bn']['total_tokens']} tokens "
          f"(fertility {agg['bn']['fertility_tokens_per_word']}, "
          f"{agg['bn']['bytes_per_token']} bytes/token) vs "
          f"en {agg['en']['total_tokens']} tokens "
          f"(fertility {agg['en']['fertility_tokens_per_word']}, "
          f"{agg['en']['bytes_per_token']} bytes/token); "
          f"bn/en token ratio = {agg['bn_en_token_ratio']}")
    if args.price_per_1m is not None:
        print(f"At your assumed price of {args.price_per_1m} per 1M tokens: "
              f"bn cost {agg['bn']['cost_at_price_per_1m']}, "
              f"en cost {agg['en']['cost_at_price_per_1m']} "
              "(price is an input assumption, not a provider quote)")
    else:
        print("Cost: pass --price-per-1m <your assumed price> to compute "
              "cost per 1M tokens for each language.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
