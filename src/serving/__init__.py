"""Serving benchmark + quality/latency/memory Pareto analysis."""
from typing import Any

__all__ = ["benchmark_endpoint", "mock_benchmark", "pareto_frontier", "sample_points"]


def __getattr__(name: str) -> Any:  # lazy, so `python -m serving.benchmark` stays clean
    if name in ("benchmark_endpoint", "mock_benchmark"):
        from . import benchmark
        return getattr(benchmark, name)
    if name in ("pareto_frontier", "sample_points"):
        from . import pareto
        return getattr(pareto, name)
    raise AttributeError(name)
