"""Catastrophic-forgetting guard: English + code before/after checks."""
from typing import Any

__all__ = ["compare", "load_items", "run_mock_comparison"]


def __getattr__(name: str) -> Any:  # lazy, so `python -m forgetting_guard.guard` stays clean
    if name in __all__:
        from . import guard
        return getattr(guard, name)
    raise AttributeError(name)
