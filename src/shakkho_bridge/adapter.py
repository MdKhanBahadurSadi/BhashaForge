"""Plug BhashaForge into Shakkho (সাক্ষ্য) as its local brain.

Shakkho (Project 11) currently uses Gemini as its brain, with a demo mode
when no API key is present. Once BhashaForge is trained and served behind an
OpenAI-compatible endpoint — vLLM (``vllm serve ...``) or llama.cpp
(``llama-server``) both speak that protocol — Shakkho can point at it
instead. This module builds that configuration; it does not train or serve
anything by itself, and no trained BhashaForge model exists yet.

Typical serving commands (on the GPU machine / a machine with the GGUF)::

    # vLLM (merged HF model or base + LoRA):
    vllm serve <merged-model-dir> --served-model-name bhashaforge --port 8000

    # llama.cpp (GGUF, CPU-friendly):
    llama-server -m bhashaforge-q4_k_m.gguf --alias bhashaforge --port 8080

Then, in Shakkho's environment::

    OPENAI_BASE_URL=http://localhost:8000/v1
    OPENAI_MODEL=bhashaforge
    OPENAI_API_KEY=local            # vLLM/llama.cpp usually ignore the key

Environment variables read here (first match wins):
``BHASHAFORGE_BASE_URL`` / ``SHAKKHO_LLM_BASE_URL`` / ``OPENAI_BASE_URL``,
the full chat-completions URL form used in the project docs
``BHASHAFORGE_ENDPOINT=http://127.0.0.1:8001/v1/chat/completions``
(the ``/chat/completions`` suffix is stripped to get the base URL), and
``BHASHAFORGE_MODEL`` / ``SHAKKHO_LLM_MODEL`` / ``OPENAI_MODEL``.
No real keys live in this file; the default key is the literal ``"local"``
placeholder that local servers accept.

CLI::

    PYTHONPATH=src python -m shakkho_bridge.adapter --print-env
    PYTHONPATH=src python -m shakkho_bridge.adapter --health
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "http://localhost:8000/v1"   # vLLM default port
DEFAULT_MODEL = "bhashaforge"                   # --served-model-name / --alias
DEFAULT_API_KEY = "local"                       # placeholder, not a secret

_BASE_URL_ENV = ("BHASHAFORGE_BASE_URL", "SHAKKHO_LLM_BASE_URL", "OPENAI_BASE_URL")
_MODEL_ENV = ("BHASHAFORGE_MODEL", "SHAKKHO_LLM_MODEL", "OPENAI_MODEL")
_API_KEY_ENV = ("BHASHAFORGE_API_KEY", "SHAKKHO_LLM_API_KEY", "OPENAI_API_KEY")


def _first_env(names: tuple[str, ...]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _base_url_from_env() -> str | None:
    base = _first_env(_BASE_URL_ENV)
    if base:
        return base
    endpoint = os.environ.get("BHASHAFORGE_ENDPOINT")
    if endpoint:
        # Docs use the full .../v1/chat/completions URL; strip the suffix.
        return endpoint.removesuffix("/chat/completions")
    return None


@dataclass
class ShakkhoLLMConfig:
    """OpenAI-compatible endpoint config for BhashaForge inside Shakkho."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = DEFAULT_API_KEY
    temperature: float = 0.2        # low: evidence work wants steadiness
    max_tokens: int = 1024
    timeout_seconds: float = 60.0
    extra_headers: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")

    @classmethod
    def from_env(cls) -> "ShakkhoLLMConfig":
        return cls(
            base_url=_base_url_from_env() or DEFAULT_BASE_URL,
            model=_first_env(_MODEL_ENV) or DEFAULT_MODEL,
            api_key=_first_env(_API_KEY_ENV) or DEFAULT_API_KEY,
        )

    def env_dict(self) -> dict[str, str]:
        """Env vars to drop into Shakkho's .env / process environment."""
        return {
            "BHASHAFORGE_ENDPOINT": f"{self.base_url}/chat/completions",
            "BHASHAFORGE_BASE_URL": self.base_url,
            "BHASHAFORGE_MODEL": self.model,
            "OPENAI_BASE_URL": self.base_url,
            "OPENAI_MODEL": self.model,
            "OPENAI_API_KEY": self.api_key,
        }

    def openai_client_kwargs(self) -> dict:
        """Kwargs for ``openai.OpenAI(**kwargs)`` or LangChain ``ChatOpenAI``."""
        kwargs: dict = {
            "base_url": self.base_url,
            "api_key": self.api_key,
            "timeout": self.timeout_seconds,
        }
        if self.extra_headers:
            kwargs["default_headers"] = dict(self.extra_headers)
        return kwargs

    def chat_kwargs(self) -> dict:
        """Per-request kwargs for a chat completion call."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def _http_json(method: str, url: str, config: ShakkhoLLMConfig,
               payload: dict | None = None, timeout: float | None = None):
    """Minimal JSON-over-HTTP via stdlib only (httpx/requests not required)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", f"Bearer {config.api_key}")
    request.add_header("Content-Type", "application/json")
    for key, value in config.extra_headers.items():
        request.add_header(key, value)
    with urllib.request.urlopen(
        request, timeout=timeout if timeout is not None else config.timeout_seconds
    ) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def health_check(config: ShakkhoLLMConfig | None = None,
                 timeout: float = 5.0) -> dict:
    """GET ``{base_url}/models``. Never raises; reports what it found.

    Returns ``{"ok": bool, "url": ..., "models": [...], "model_available":
    bool, "error": str | None}``. ``ok`` is False when nothing is serving
    yet — the expected state until BhashaForge is trained and served.
    """
    config = config or ShakkhoLLMConfig.from_env()
    url = f"{config.base_url}/models"
    try:
        status, body = _http_json("GET", url, config, timeout=timeout)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {
            "ok": False, "url": url, "models": [], "model_available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "hint": "Start vLLM (vllm serve ...) or llama.cpp (llama-server ...) "
                    "first; no trained BhashaForge model is being served yet.",
        }
    models = [m.get("id", "") for m in body.get("data", []) if isinstance(m, dict)]
    return {
        "ok": status == 200,
        "url": url,
        "models": models,
        "model_available": config.model in models,
        "error": None,
    }


def chat_completion(messages: list[dict],
                    config: ShakkhoLLMConfig | None = None) -> str:
    """One chat completion against the endpoint; returns the reply text.

    Raises on connection/HTTP errors — callers in Shakkho should fall back
    to demo mode, exactly as they do today when Gemini is unavailable.
    """
    config = config or ShakkhoLLMConfig.from_env()
    payload = {"messages": messages, **config.chat_kwargs()}
    _status, body = _http_json("POST", f"{config.base_url}/chat/completions",
                               config, payload=payload)
    return body["choices"][0]["message"]["content"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="BhashaForge -> Shakkho OpenAI-compatible endpoint config"
    )
    parser.add_argument("--print-env", action="store_true",
                        help="print env vars to put in Shakkho's .env")
    parser.add_argument("--health", action="store_true",
                        help="check GET {base_url}/models and report")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args(argv)

    config = ShakkhoLLMConfig.from_env()
    if args.base_url:
        config.base_url = args.base_url.rstrip("/")
    if args.model:
        config.model = args.model

    if args.health:
        print(json.dumps(health_check(config), ensure_ascii=False, indent=2))
        return 0
    # Default action: show the env block (also what --print-env does).
    for key, value in config.env_dict().items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
