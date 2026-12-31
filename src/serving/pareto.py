"""Quality vs latency vs memory Pareto frontier.

A configuration (e.g. FP16 / AWQ / GGUF Q8_0 / GGUF Q4_K_M) is on the
Pareto frontier if no other configuration is at least as good on every
axis (quality ↑, latency ↓, memory ↓) and strictly better on one.

``sample_points()`` returns clearly-labelled SAMPLE/DEMO data so the
chart pipeline can be exercised before real measurements exist. The
demo chart carries "SAMPLE/DEMO DATA — not measured" inside the image
itself. Never present sample points as results.

Usage::

    PYTHONPATH=src python -m serving.pareto            # demo chart
    PYTHONPATH=src python -m serving.pareto --out docs/assets/pareto_demo.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

SAMPLE_LABEL = "SAMPLE/DEMO DATA — not measured"


def sample_points() -> list[dict]:
    """SAMPLE/DEMO configurations — invented for layout only, NOT measured."""
    return [
        {"name": "FP16 (sample)", "quality": 0.62, "latency_s": 2.40, "memory_mb": 6200, "is_sample": True},
        {"name": "AWQ int4 (sample)", "quality": 0.60, "latency_s": 1.35, "memory_mb": 2100, "is_sample": True},
        {"name": "GGUF Q8_0 (sample)", "quality": 0.61, "latency_s": 1.80, "memory_mb": 3300, "is_sample": True},
        {"name": "GGUF Q4_K_M (sample)", "quality": 0.57, "latency_s": 1.10, "memory_mb": 1900, "is_sample": True},
        {"name": "GGUF Q4_0 (sample)", "quality": 0.53, "latency_s": 1.15, "memory_mb": 1950, "is_sample": True},
    ]


def _dominates(a: dict, b: dict) -> bool:
    """True if a is >= b on all axes and > b on at least one."""
    no_worse = (a["quality"] >= b["quality"]
                and a["latency_s"] <= b["latency_s"]
                and a["memory_mb"] <= b["memory_mb"])
    strictly_better = (a["quality"] > b["quality"]
                       or a["latency_s"] < b["latency_s"]
                       or a["memory_mb"] < b["memory_mb"])
    return no_worse and strictly_better


def pareto_frontier(points: list[dict]) -> list[dict]:
    """Non-dominated points, sorted by latency ascending."""
    frontier = [p for p in points
                if not any(_dominates(other, p) for other in points if other is not p)]
    return sorted(frontier, key=lambda p: p["latency_s"])


def make_chart(points: list[dict], out_path: str | Path,
               title: str = "Quality vs latency (bubble size = memory)") -> Path:
    """Scatter chart: x=latency, y=quality, bubble size ~ memory.

    If any point is sample data, the SAMPLE label is drawn inside the
    chart so the image can never be mistaken for real results.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frontier = pareto_frontier(points)
    frontier_ids = {id(p) for p in frontier}
    is_sample = any(p.get("is_sample") for p in points)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for p in points:
        on_frontier = id(p) in frontier_ids
        ax.scatter(p["latency_s"], p["quality"],
                   s=max(60, p["memory_mb"] / 8),
                   alpha=0.75,
                   edgecolors="darkgreen" if on_frontier else "gray",
                   linewidths=2 if on_frontier else 1)
        ax.annotate(f"{p['name']}\n{p['memory_mb']:.0f} MB",
                    (p["latency_s"], p["quality"]),
                    textcoords="offset points", xytext=(8, 8), fontsize=8)
    if len(frontier) > 1:
        ax.plot([p["latency_s"] for p in frontier],
                [p["quality"] for p in frontier],
                color="darkgreen", linestyle="--", linewidth=1.2,
                label="Pareto frontier")
        ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("Latency per response (s) — lower is better")
    ax.set_ylabel("Quality score (0-1) — higher is better")
    full_title = title + (f"\n{SAMPLE_LABEL}" if is_sample else "")
    ax.set_title(full_title, fontsize=11,
                 color="darkred" if is_sample else "black")
    if is_sample:
        ax.text(0.5, 0.5, SAMPLE_LABEL, transform=ax.transAxes,
                fontsize=16, color="red", alpha=0.18, ha="center",
                va="center", rotation=24, weight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def default_demo_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "assets" / "pareto_demo.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pareto frontier chart (demo data).")
    parser.add_argument("--out", default=None, help="output PNG path")
    args = parser.parse_args(argv)
    points = sample_points()
    out = make_chart(points, args.out or default_demo_path())
    print(f"{SAMPLE_LABEL}: wrote demo chart to {out}")
    print("Frontier (sample):", ", ".join(p["name"] for p in pareto_frontier(points)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
