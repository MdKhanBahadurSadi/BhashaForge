"""Serving benchmark + Pareto tests (stdlib + matplotlib + pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from serving.benchmark import mock_benchmark
from serving.pareto import make_chart, pareto_frontier, sample_points


def test_mock_benchmark_is_labelled_sample():
    result = mock_benchmark()
    assert result["is_mock"] is True
    assert "SAMPLE" in result["label"]
    assert "NOT measured" in result["label"]
    assert result["summary"]["median_tokens_per_sec"] > 0
    assert result["memory_source"] == "sample"


def test_pareto_frontier_excludes_dominated_point():
    points = [
        {"name": "fast-good", "quality": 0.60, "latency_s": 1.0, "memory_mb": 2000},
        {"name": "dominated", "quality": 0.55, "latency_s": 1.5, "memory_mb": 3000},
        {"name": "best-quality", "quality": 0.65, "latency_s": 2.5, "memory_mb": 6000},
    ]
    frontier = pareto_frontier(points)
    names = [p["name"] for p in frontier]
    assert "dominated" not in names
    assert names == ["fast-good", "best-quality"]  # sorted by latency


def test_pareto_frontier_keeps_tradeoff_points():
    # Lower memory but lower quality: neither dominates the other.
    points = [
        {"name": "small", "quality": 0.55, "latency_s": 1.0, "memory_mb": 1500},
        {"name": "big", "quality": 0.62, "latency_s": 1.0, "memory_mb": 6000},
    ]
    assert len(pareto_frontier(points)) == 2


def test_sample_points_are_labelled_and_chart_renders(tmp_path):
    points = sample_points()
    assert all(p["is_sample"] for p in points)
    assert all("sample" in p["name"] for p in points)
    out = make_chart(points, tmp_path / "pareto_demo.png")
    assert out.exists() and out.stat().st_size > 0
    # PNG magic bytes
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
