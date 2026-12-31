"""Run BhashaBench against a model.

Three ways to supply a model:

1. ``--mock``: deterministic canned responses, clearly labelled MOCK in
   every output. For plumbing tests only — never report as real results.
2. ``--endpoint URL --model NAME``: any OpenAI-compatible chat endpoint
   (e.g. vLLM / llama-server). Uses only the stdlib (urllib).
3. In Python: ``run_benchmark(items, model_fn)`` where ``model_fn`` is a
   callable ``prompt -> str``.

Examples (from the repo root)::

    PYTHONPATH=src python -m bhashabench.runner --mock
    PYTHONPATH=src python -m bhashabench.runner \
        --endpoint http://localhost:8000/v1 --model my-model
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .items import load_items
from .report import MOCK_BANNER, summarise, to_markdown, write_reports
from .scorer import score_item

MOCK_MODEL_NAME = "MOCK (canned responses, not a real model)"

# Canned mock behaviour: answer abstention items correctly, give a
# format-correct reply for a couple of instruction items, and a plain
# "জানি না" for everything else. This only exercises the pipeline;
# the resulting score says nothing about any real model.
_MOCK_FORMAT_REPLIES = {
    "format_bullets": "- পদ্মা\n- মেঘনা\n- যমুনা",
    "format_numbered": "১. গ্রীষ্ম\n২. বর্ষা\n৩. শীত\n৪. বসন্ত",
    "format_lines": "গাছ অক্সিজেন দেয়।\nগাছ ছায়া দেয়।",
    "format_one_word": "ঢাকা",
    "format_number_only": "৫",
    "format_starts_with": "হ্যাঁ, সূর্য পূর্ব দিকে ওঠে।",
    "format_max_words": "বেঁচে থাকতে পানি লাগে।",
    "format_json_key": '{"capital": "ঢাকা"}',
}


def mock_model(item: dict) -> str:
    """Deterministic canned response for one item (MOCK ONLY)."""
    if item.get("scoring") == "abstention":
        return "আমি জানি না — এই তথ্য আমার কাছে নেই।"
    return _MOCK_FORMAT_REPLIES.get(item.get("scoring", ""), "আমি জানি না।")


def endpoint_model(base_url: str, model: str, api_key: str | None = None,
                   timeout: float = 60.0) -> Callable[[str], str]:
    """Return a callable hitting an OpenAI-compatible /chat/completions."""
    url = base_url.rstrip("/") + "/chat/completions"

    def call(prompt: str) -> str:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]

    return call


def run_benchmark(items: list[dict], model_fn: Callable[[str], str],
                  model_name: str = "callable", mode: str = "callable",
                  is_mock: bool = False) -> dict:
    results = []
    for item in items:
        response = model_fn(item["prompt"])
        scored = score_item(item, response)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "response": response,
            **scored,
        })
    return {"mode": mode, "model": model_name, "is_mock": is_mock, "results": results}


def run_mock(items: list[dict] | None = None) -> dict:
    items = items if items is not None else load_items()
    by_prompt = {it["prompt"]: it for it in items}
    return run_benchmark(
        items,
        lambda prompt: mock_model(by_prompt[prompt]),
        model_name=MOCK_MODEL_NAME,
        mode="mock",
        is_mock=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BhashaBench.")
    parser.add_argument("--mock", action="store_true",
                        help="canned MOCK responses (not a real model)")
    parser.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", default="default", help="model name for --endpoint")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--items", default=None, help="path to a seed .jsonl (default: bundled seed)")
    parser.add_argument("--out-dir", default=None, help="also write JSON+Markdown reports here")
    args = parser.parse_args(argv)

    items = load_items(args.items)
    if args.mock:
        print(MOCK_BANNER)
        run = run_mock(items)
    elif args.endpoint:
        run = run_benchmark(
            items,
            endpoint_model(args.endpoint, args.model, args.api_key),
            model_name=args.model,
            mode="endpoint",
            is_mock=False,
        )
    else:
        parser.error("give --mock or --endpoint URL")
        return 2

    print(to_markdown(run))
    summary = summarise(run)
    print(f"Overall: {summary['overall']['passed']}/{summary['overall']['total']}"
          f" ({summary['overall']['accuracy']:.1%})"
          + ("  [MOCK — not a real measurement]" if run["is_mock"] else ""))
    if args.out_dir:
        paths = write_reports(run, Path(args.out_dir))
        print(f"Wrote {paths['json']} and {paths['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
