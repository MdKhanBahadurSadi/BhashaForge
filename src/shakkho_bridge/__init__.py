"""Bridge between Shakkho (সাক্ষ্য, Project 11) and BhashaForge (Project 12).

Two directions:
* ``verdict_to_dpo`` — Shakkho verdict reports -> DPO preference pairs
  (evidence-grounded answers chosen, ungrounded assertions rejected).
* ``adapter`` — serve the trained BhashaForge behind an OpenAI-compatible
  endpoint (vLLM / llama.cpp) and plug it into Shakkho as its local brain.

Exports are lazy (PEP 562) so ``python -m shakkho_bridge.verdict_to_dpo``
does not double-import the submodule.
"""

__all__ = [
    "ShakkhoLLMConfig",
    "claim_to_pair",
    "convert_report",
    "health_check",
    "load_sample",
]


def __getattr__(name: str):
    if name in ("ShakkhoLLMConfig", "health_check"):
        from shakkho_bridge import adapter

        return getattr(adapter, name)
    if name in ("claim_to_pair", "convert_report", "load_sample"):
        from shakkho_bridge import verdict_to_dpo

        return getattr(verdict_to_dpo, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
