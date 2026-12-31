"""Latency / throughput benchmark for an OpenAI-compatible endpoint.

Works against vLLM, llama-server, or anything speaking
``POST /v1/chat/completions``. Stdlib only (urllib); ``httpx`` is not
required.

Measured per run:
- ``latency_s``: wall-clock time for the full response.
- ``ttft_s``: time to first streamed token (approx — first SSE chunk
  carrying content). ``None`` if streaming is unavailable.
- ``tokens_per_sec``: completion tokens / generation time. Token count
  comes from the API ``usage`` field when present, otherwise it is a
  whitespace-word approximation and is labelled as such
  (``token_count_source``).
- ``memory_mb``: NOT measured here — pass it in manually
  (``--memory-mb``) from e.g. ``nvidia-smi`` / Task Manager, because a
  client-side script cannot see server GPU memory.

``--mock`` prints clearly-labelled SAMPLE numbers for plumbing/demo
only. They are not measurements and must never be reported as such.

Examples::

    PYTHONPATH=src python -m serving.benchmark --mock
    PYTHONPATH=src python -m serving.benchmark \
        --endpoint http://localhost:8000/v1 --model my-model \
        --runs 5 --memory-mb 5200
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request

MOCK_BANNER = "⚠️ MOCK / SAMPLE NUMBERS — NOT measured. Do not report as results."
DEFAULT_PROMPT = "বাংলাদেশ সম্পর্কে দুই বাক্যে লেখো।"


def _stream_once(url: str, model: str, prompt: str, max_tokens: int,
                 api_key: str | None, timeout: float) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers)

    start = time.perf_counter()
    ttft = None
    text_parts: list[str] = []
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if chunk.get("usage") and chunk["usage"].get("completion_tokens"):
                usage_tokens = int(chunk["usage"]["completion_tokens"])
            for choice in chunk.get("choices", []):
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    text_parts.append(piece)
    latency = time.perf_counter() - start
    text = "".join(text_parts)
    if usage_tokens:
        tokens, source = usage_tokens, "api_usage"
    else:
        tokens, source = len(text.split()), "approx_word_count"
    gen_time = max(latency - (ttft or 0.0), 1e-9)
    return {
        "latency_s": round(latency, 4),
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "completion_tokens": tokens,
        "token_count_source": source,
        "tokens_per_sec": round(tokens / gen_time, 2) if tokens else 0.0,
        "response_chars": len(text),
    }


def benchmark_endpoint(base_url: str, model: str, prompt: str = DEFAULT_PROMPT,
                       runs: int = 3, max_tokens: int = 128,
                       memory_mb: float | None = None,
                       api_key: str | None = None, timeout: float = 120.0) -> dict:
    """Benchmark a real endpoint. Returns per-run + median summary."""
    url = base_url.rstrip("/") + "/chat/completions"
    per_run = [_stream_once(url, model, prompt, max_tokens, api_key, timeout)
               for _ in range(max(1, runs))]
    return {
        "is_mock": False,
        "endpoint": base_url,
        "model": model,
        "prompt": prompt,
        "memory_mb": memory_mb,  # manual input; None = not recorded
        "memory_source": "manual_input" if memory_mb is not None else "not_recorded",
        "runs": per_run,
        "summary": {
            "median_latency_s": round(statistics.median(r["latency_s"] for r in per_run), 4),
            "median_ttft_s": (
                round(statistics.median(r["ttft_s"] for r in per_run if r["ttft_s"] is not None), 4)
                if any(r["ttft_s"] is not None for r in per_run) else None
            ),
            "median_tokens_per_sec": round(
                statistics.median(r["tokens_per_sec"] for r in per_run), 2),
        },
    }


def mock_benchmark() -> dict:
    """Deterministic SAMPLE numbers, labelled mock. NOT a measurement."""
    per_run = [
        {"latency_s": 1.84, "ttft_s": 0.32, "completion_tokens": 96,
         "token_count_source": "sample", "tokens_per_sec": 63.2, "response_chars": 410},
        {"latency_s": 1.79, "ttft_s": 0.30, "completion_tokens": 94,
         "token_count_source": "sample", "tokens_per_sec": 63.1, "response_chars": 402},
        {"latency_s": 1.91, "ttft_s": 0.35, "completion_tokens": 98,
         "token_count_source": "sample", "tokens_per_sec": 62.8, "response_chars": 418},
    ]
    return {
        "is_mock": True,
        "label": MOCK_BANNER,
        "endpoint": "MOCK (no endpoint contacted)",
        "model": "MOCK (sample numbers, not a real model)",
        "prompt": DEFAULT_PROMPT,
        "memory_mb": 5200,
        "memory_source": "sample",
        "runs": per_run,
        "summary": {
            "median_latency_s": round(statistics.median(r["latency_s"] for r in per_run), 4),
            "median_ttft_s": round(statistics.median(r["ttft_s"] for r in per_run), 4),
            "median_tokens_per_sec": round(
                statistics.median(r["tokens_per_sec"] for r in per_run), 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible endpoint.")
    parser.add_argument("--mock", action="store_true",
                        help="print labelled SAMPLE numbers (not measured)")
    parser.add_argument("--endpoint", help="base URL, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", default="default")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--memory-mb", type=float, default=None,
                        help="server memory in MB, read manually (e.g. nvidia-smi)")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args(argv)

    if args.mock:
        print(MOCK_BANNER)
        result = mock_benchmark()
    elif args.endpoint:
        result = benchmark_endpoint(
            args.endpoint, args.model, prompt=args.prompt, runs=args.runs,
            max_tokens=args.max_tokens, memory_mb=args.memory_mb,
            api_key=args.api_key)
    else:
        parser.error("give --mock or --endpoint URL")
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["is_mock"]:
        print(MOCK_BANNER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
