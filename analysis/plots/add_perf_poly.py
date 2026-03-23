#!/usr/bin/env python3
"""
Plot per-emotion accuracy as a radar (polygon) chart for one or more models.
Usage: python3 analysis/plots/add_perf_poly.py <model_id> [<model_id> ...]

Reads benchmarks.accuracy from models/<model_id>/meta.json (after bench.py).
Saves a combined plot to models/accuracy_radar.png.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

# simple palette rotation
PALETTES = [
    "#1f77b4",
    "#e76f51",
    "#2a9d8f",
    "#f4a261",
    "#6a4c93",
    "#264653",
]


def load_accuracy(model_id: str) -> Dict[str, float]:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    acc = meta.get("benchmarks", {}).get("accuracy")
    if not acc:
        raise ValueError(f"No benchmarks.accuracy found in {meta_path}")
    return acc


def plot_radar(model_acc: Dict[str, Dict[str, float]], out_path: Path):
    # Determine label order from the first model (drop overall)
    first_acc = next(iter(model_acc.values()))
    labels = [k for k in first_acc.keys() if k != "overall"]
    if not labels:
        raise ValueError("No class accuracies to plot")

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    grid_color = "#d3d3d3"
    ax.set_facecolor("#f7f9fb")
    ax.spines["polar"].set_visible(False)
    ax.grid(color=grid_color, linestyle="--", linewidth=0.8, alpha=0.9, zorder=5)

    legend_handles = []
    for idx, (mid, acc) in enumerate(model_acc.items()):
        color = PALETTES[idx % len(PALETTES)]
        values = [float(acc.get(lbl, 0.0)) for lbl in labels]
        values += values[:1]
        line, = ax.plot(angles, values, linewidth=2.6, linestyle="-", color=color, zorder=6)
        ax.fill(angles, values, alpha=0.20, color=color, zorder=2)
        ax.scatter(angles, values, s=45, color=color, edgecolors="#0f1c2d", linewidth=0.6, zorder=7)
        legend_handles.append((line, mid))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="#607080", fontsize=9)
    ax.tick_params(axis="y", colors="#607080")
    # Place legend outside to avoid covering polygons/labels
    # Legend above center to avoid widening the plot
    fig.legend([h for h, _ in legend_handles], [lbl for _, lbl in legend_handles],
               loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=min(len(model_acc), 3),
               frameon=False, fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 analysis/plots/add_perf_poly.py <model_id> [<model_id> ...]")
        sys.exit(1)
    model_ids = sys.argv[1:]
    model_acc = {}
    for mid in model_ids:
        model_acc[mid] = load_accuracy(mid)
    if len(model_ids) == 1:
        out_path = MODELS_DIR / model_ids[0] / "accuracy_radar.png"
    else:
        out_path = MODELS_DIR / "accuracy_radar.png"
    plot_radar(model_acc, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
