"""Convert Shakkho (সাক্ষ্য) verdict reports into DPO preference pairs.

This is the closed loop at the heart of BhashaForge (Project 12/12):
Shakkho's evidence-courtroom verdicts teach BhashaForge to answer with
evidence, calibrated confidence, and abstention when evidence is lacking —
instead of ungrounded, overconfident assertion.

Input schema
------------
Primary schema = the real Shakkho report JSON (Project 11,
``backend/app/report.py`` + ``agents.py``)::

    {
      "question": "ঢাকার বায়ুদূষণের প্রধান কারণ কী?",
      "claims": [
        {
          "id": "claim-1",
          "text": "শীতকালে ঢাকার বায়ুদূষণ বর্ষার তুলনায় বেশি থাকে।",
          "verdict": "supported",          // supported | contradicted |
                                           // mixed | insufficient
          "verdict_bn": "সমর্থিত",
          "confidence": 82,                // 0-100
          "for_evidence": [
            {"source_id": "src-1", "quote": "...", "strength": 0.8}
          ],
          "against_evidence": [
            {"source_id": "src-2", "quote": "...", "strength": 0.4}
          ],
          "contradiction_note": "",
          "freshness_warning": ""
        }
      ],
      "sources": [{"id": "src-1", "title": "...", "url": "...", ...}]
    }

Optional explicit-answer schema (takes precedence when present, per claim)::

    {"claim": "...", "verdict": "supported",
     "evidence": [{"quote": "..."}],
     "answer_with_evidence": "প্রমাণসহ উত্তর ...",     // -> chosen
     "answer_without_evidence": "প্রমাণ ছাড়া উত্তর ..."}  // -> rejected

Field-name flexibility: claim text may be ``text``/``claim``/``statement``;
evidence may be ``for_evidence``+``against_evidence`` or a single
``evidence`` list (items may be dicts with ``quote``/``text``/``excerpt`` or
plain strings); verdict synonyms ``verified``/``unsupported``/``refuted``/
``unknown`` etc. are normalised; the report may be a dict with ``claims``
(or ``verdicts``/``results``), a bare list of claims, or ``{"report": {...}}``.

How a pair is built (when no explicit answers are given)
---------------------------------------------------------
* ``prompt``   — the report question + "verify this claim with evidence".
* ``chosen``   — a deterministic template rendering of the verdict itself:
  supported -> claim + cited evidence quotes + confidence;
  contradicted -> says the claim is not supported, cites counter-evidence;
  mixed -> presents both sides, no one-sided conclusion;
  insufficient -> abstains ("পর্যাপ্ত প্রমাণ নেই..."), asks for more evidence.
  Nothing is invented: every fact in ``chosen`` comes from the claim,
  its evidence quotes, and the verdict/confidence Shakkho computed.
* ``rejected`` — a synthetic ungrounded baseline built from the claim text
  alone ("<claim> এটা নিশ্চিতভাবেই সত্য, প্রমাণ দেখার দরকার নেই।"). It is
  NOT a real model output; it exists so DPO can penalise bare assertion.
  Every pair records ``meta.chosen_source`` / ``meta.rejected_source`` so
  template-built pairs are never mistaken for human/model-written ones.

Output: jsonl rows ``{"prompt", "chosen", "rejected", "meta": {...}}`` —
exactly the columns ``training.train_dpo`` consumes (it drops ``meta``).

CLI::

    PYTHONPATH=src python -m shakkho_bridge.verdict_to_dpo --sample
    PYTHONPATH=src python -m shakkho_bridge.verdict_to_dpo report.json -o data/dpo.jsonl
    PYTHONPATH=src python -m shakkho_bridge.verdict_to_dpo reports_dir/ -o data/dpo.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

SAMPLE_PATH = Path(__file__).with_name("sample_verdict.json")

_CLAIM_TEXT_FIELDS = ("text", "claim", "statement", "assertion")
_QUESTION_FIELDS = ("question", "prompt", "query", "topic", "title")
_CLAIMS_FIELDS = ("claims", "verdicts", "results", "claim_verdicts")
_CHOSEN_FIELDS = (
    "answer_with_evidence", "verified_answer", "supported_answer",
    "evidence_answer", "corrected_answer", "chosen", "chosen_answer",
)
_REJECTED_FIELDS = (
    "answer_without_evidence", "unverified_answer", "unsupported_answer",
    "original_answer", "draft_answer", "rejected", "rejected_answer",
)
_QUOTE_FIELDS = ("quote", "text", "excerpt", "content", "snippet")

_VERDICT_ALIASES = {
    "supported": "supported", "verified": "supported", "true": "supported",
    "সমর্থিত": "supported",
    "contradicted": "contradicted", "refuted": "contradicted",
    "unsupported": "contradicted", "false": "contradicted",
    "খণ্ডিত": "contradicted",
    "mixed": "mixed", "partially_supported": "mixed", "মিশ্র প্রমাণ": "mixed",
    "insufficient": "insufficient", "unknown": "insufficient",
    "unverified": "insufficient", "not_enough_evidence": "insufficient",
    "প্রমাণ অপর্যাপ্ত": "insufficient",
}

VERDICTS = ("supported", "contradicted", "mixed", "insufficient")


# --------------------------------------------------------------------------
# Field extraction helpers
# --------------------------------------------------------------------------

def _first_text(obj: dict, fields: Iterable[str]) -> str:
    for field in fields:
        value = obj.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def normalise_verdict(claim: dict) -> str:
    raw = str(claim.get("verdict") or claim.get("verdict_bn") or "").strip().lower()
    if raw in _VERDICT_ALIASES:
        return _VERDICT_ALIASES[raw]
    # No usable verdict: infer conservatively from evidence presence.
    if claim.get("for_evidence") and not claim.get("against_evidence"):
        return "supported"
    if claim.get("against_evidence") and not claim.get("for_evidence"):
        return "contradicted"
    if claim.get("for_evidence") and claim.get("against_evidence"):
        return "mixed"
    return "insufficient"


def _evidence_quotes(items: Any) -> list[dict[str, str]]:
    quotes: list[dict[str, str]] = []
    if not isinstance(items, list):
        return quotes
    for item in items:
        if isinstance(item, str) and item.strip():
            quotes.append({"quote": item.strip(), "source_id": ""})
        elif isinstance(item, dict):
            quote = _first_text(item, _QUOTE_FIELDS)
            if quote:
                quotes.append({
                    "quote": quote,
                    "source_id": str(item.get("source_id") or item.get("source") or ""),
                })
    return quotes


def _format_evidence(quotes: list[dict[str, str]], label: str) -> str:
    if not quotes:
        return ""
    parts = []
    for q in quotes:
        suffix = f" (সূত্র: {q['source_id']})" if q["source_id"] else ""
        parts.append(f"“{q['quote']}”{suffix}")
    return f"{label}: " + "; ".join(parts) + "।"


def extract_claims(report: Any) -> tuple[list[dict], dict]:
    """Return (claims, report_level_context) from any accepted report shape."""
    if isinstance(report, list):
        return [c for c in report if isinstance(c, dict)], {}
    if not isinstance(report, dict):
        raise ValueError(f"report must be a dict or list, got {type(report).__name__}")
    if isinstance(report.get("report"), dict):
        report = {**report, **report["report"]}
    for field in _CLAIMS_FIELDS:
        claims = report.get(field)
        if isinstance(claims, list):
            return [c for c in claims if isinstance(c, dict)], report
    # A single claim dict passed directly.
    if _first_text(report, _CLAIM_TEXT_FIELDS):
        return [report], {}
    return [], report


# --------------------------------------------------------------------------
# Pair construction
# --------------------------------------------------------------------------

def _chosen_from_verdict(claim: dict, claim_text: str, verdict: str) -> str:
    for_quotes = _evidence_quotes(claim.get("for_evidence") or claim.get("evidence"))
    against_quotes = _evidence_quotes(claim.get("against_evidence"))
    confidence = claim.get("confidence")
    conf_text = f" (আস্থা: {confidence}%)" if isinstance(confidence, (int, float)) else ""
    freshness = _first_text(claim, ("freshness_warning",))
    note = _first_text(claim, ("contradiction_note",))

    if verdict == "supported":
        body = f"দাবিটি প্রমাণ দ্বারা সমর্থিত{conf_text}: {claim_text}"
        ev = _format_evidence(for_quotes, "প্রমাণ")
        if ev:
            body += " " + ev
    elif verdict == "contradicted":
        body = (f"দাবিটি প্রমাণ দ্বারা সমর্থিত নয়{conf_text} — "
                f"“{claim_text}” এভাবে দাবি করা ঠিক হবে না।")
        ev = _format_evidence(against_quotes, "বিপক্ষের প্রমাণ")
        if ev:
            body += " " + ev
        if note:
            body += f" {note}"
    elif verdict == "mixed":
        body = f"এই দাবির প্রমাণ মিশ্র{conf_text}, তাই একপাক্ষিক সিদ্ধান্ত দেওয়া যাবে না: {claim_text}"
        for_ev = _format_evidence(for_quotes, "পক্ষের প্রমাণ")
        against_ev = _format_evidence(against_quotes, "বিপক্ষের প্রমাণ")
        if for_ev:
            body += " " + for_ev
        if against_ev:
            body += " " + against_ev
        if note:
            body += f" {note}"
    else:  # insufficient — abstain, do not guess
        body = (f"এই দাবির পক্ষে বা বিপক্ষে পর্যাপ্ত প্রমাণ নেই{conf_text}, "
                f"তাই নিশ্চিত উত্তর দেওয়া যাচ্ছে না: {claim_text} "
                "নির্ভরযোগ্য সূত্র থেকে আরও প্রমাণ পেলে তবেই সিদ্ধান্ত দেওয়া উচিত।")
        ev = _format_evidence(for_quotes + against_quotes, "যা প্রমাণ আছে")
        if ev:
            body += " " + ev
    if freshness:
        body += f" সতর্কতা: {freshness}"
    return body


def _rejected_ungrounded(claim_text: str) -> str:
    """Synthetic bare-assertion baseline. NOT a real model/human answer."""
    text = claim_text.rstrip("।. ")
    return f"{text}। এটা নিশ্চিতভাবেই সত্য — প্রমাণ বা সূত্র দেখার কোনো দরকার নেই।"


def claim_to_pair(
    claim: dict,
    report_context: dict | None = None,
    *,
    min_confidence: float | None = None,
) -> dict | None:
    """Build one DPO pair from one claim, or None if the claim is unusable."""
    report_context = report_context or {}
    claim_text = _first_text(claim, _CLAIM_TEXT_FIELDS)
    if not claim_text:
        return None
    verdict = normalise_verdict(claim)
    confidence = claim.get("confidence")
    if (
        min_confidence is not None
        and isinstance(confidence, (int, float))
        and confidence < min_confidence
        and verdict in ("supported", "contradicted")
    ):
        return None

    question = (
        _first_text(claim, _QUESTION_FIELDS)
        or _first_text(report_context, _QUESTION_FIELDS)
    )
    prompt = (
        f"{question}\n\nনিচের দাবিটি প্রমাণের ভিত্তিতে যাচাই করে উত্তর দাও: {claim_text}"
        if question
        else f"নিচের দাবিটি প্রমাণের ভিত্তিতে যাচাই করে উত্তর দাও: {claim_text}"
    )

    chosen = _first_text(claim, _CHOSEN_FIELDS)
    chosen_source = "explicit_answer_field"
    if not chosen:
        chosen = _chosen_from_verdict(claim, claim_text, verdict)
        chosen_source = "verdict_template"

    rejected = _first_text(claim, _REJECTED_FIELDS)
    rejected_source = "explicit_answer_field"
    if not rejected:
        rejected = _rejected_ungrounded(claim_text)
        rejected_source = "synthetic_ungrounded_template"

    if chosen.strip() == rejected.strip():
        return None
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "meta": {
            "source": "shakkho_verdict",
            "claim_id": claim.get("id") or claim.get("claim_id") or "",
            "verdict": verdict,
            "confidence": confidence if isinstance(confidence, (int, float)) else None,
            "chosen_source": chosen_source,
            "rejected_source": rejected_source,
            "sample": bool(report_context.get("_sample") or report_context.get("sample")),
        },
    }


def convert_report(
    report: Any,
    *,
    min_confidence: float | None = None,
) -> list[dict]:
    """Convert one Shakkho report (any accepted shape) to DPO pairs."""
    claims, context = extract_claims(report)
    pairs: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for claim in claims:
        pair = claim_to_pair(claim, context, min_confidence=min_confidence)
        if pair is None:
            continue
        key = (pair["prompt"], pair["chosen"], pair["rejected"])
        if key in seen:
            continue
        seen.add(key)
        pairs.append(pair)
    return pairs


def load_sample() -> dict:
    """Load the bundled, clearly-labelled sample verdict report."""
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


def write_jsonl(pairs: Iterable[dict], out) -> int:
    count = 0
    for pair in pairs:
        out.write(json.dumps(pair, ensure_ascii=False) + "\n")
        count += 1
    return count


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _iter_input_reports(path: Path) -> Iterable[tuple[str, Any]]:
    if path.is_dir():
        for file in sorted(path.glob("*.json")):
            yield file.name, json.loads(file.read_text(encoding="utf-8"))
    else:
        yield path.name, json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Shakkho verdict JSON -> DPO pairs (prompt/chosen/rejected jsonl)"
    )
    parser.add_argument("input", nargs="?", default=None,
                        help="verdict report .json file, or a directory of them")
    parser.add_argument("--sample", action="store_true",
                        help="convert the bundled sample_verdict.json (labelled sample data)")
    parser.add_argument("-o", "--output", default=None,
                        help="output .jsonl path (default: stdout)")
    parser.add_argument("--min-confidence", type=float, default=None,
                        help="skip supported/contradicted claims below this confidence (0-100)")
    args = parser.parse_args(argv)

    if args.sample:
        reports = [("sample_verdict.json (SAMPLE)", load_sample())]
    elif args.input:
        reports = list(_iter_input_reports(Path(args.input)))
    else:
        parser.error("give an input file/directory, or use --sample")

    pairs: list[dict] = []
    for _name, report in reports:
        pairs.extend(convert_report(report, min_confidence=args.min_confidence))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            count = write_jsonl(pairs, fh)
        print(f"wrote {count} DPO pairs to {out_path}", file=sys.stderr)
    else:
        write_jsonl(pairs, sys.stdout)
    if args.sample:
        print(
            f"# SAMPLE: {len(pairs)} pairs from bundled sample_verdict.json — "
            "sample data only, not real Shakkho output.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
