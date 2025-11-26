#!/usr/bin/env python3
"""
Plot per-emotion accuracy as a radar (polygon) chart for a given model id.
Usage: python3 add_perf_poly.py <model_id>

Assumes models/<model_id>/meta.json contains a benchmarks.accuracy section
with per-class accuracies (0..1) and an optional "overall" entry.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_accuracy(model_id: str) -> dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    acc = meta.get("benchmarks", {}).get("accuracy")
    if not acc:
        raise ValueError(f"No benchmarks.accuracy found in {meta_path}")
    return acc


def plot_radar(acc: dict, out_path: Path):
    # remove overall if present
    acc = {k: v for k, v in acc.items() if k != "overall"}
    labels = list(acc.keys())
    if not labels:
        raise ValueError("No class accuracies to plot")
    values = [float(acc[k]) for k in labels]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))

    # Styling
    palette = "#1f77b4"  # blue
    grid_color = "#d3d3d3"
    ax.set_facecolor("#f7f9fb")
    # Hide circular spine; draw polygon frame by connecting outer points
    ax.spines["polar"].set_visible(False)
    # Grid stays visible even under fill
    ax.grid(color=grid_color, linestyle="--", linewidth=0.8, alpha=0.9, zorder=5)

    ax.plot(angles, values, linewidth=2.6, linestyle="-", color=palette, zorder=6)
    ax.fill(angles, values, alpha=0.28, color=palette, zorder=2)
    ax.scatter(angles, values, s=45, color=palette, edgecolors="#0f1c2d", linewidth=0.6, zorder=7)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="#607080", fontsize=9)
    ax.tick_params(axis="y", colors="#607080")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 add_perf_poly.py <model_id>")
        sys.exit(1)
    model_id = sys.argv[1]
    acc = load_accuracy(model_id)
    out_path = MODELS_DIR / model_id / "accuracy_radar.png"
    plot_radar(acc, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
