#!/usr/bin/env python3
"""
Read project-root/human/meta.json, build a ROW-normalized confusion matrix
(P(predicted | true)) and save it to project-root/human/conf_matrix.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_meta(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8").strip()
    data = json.loads(raw)
    if isinstance(data, str):
        data = json.loads(data)
    return data


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    human_dir = project_root / "human"
    meta_path = human_dir / "meta.json"
    out_path = human_dir / "conf_matrix.png"

    meta = load_meta(meta_path)

    labels = meta["stats"]["labels"]
    confusion = meta["benchmarks"]["confusion"]

    # Build raw count matrix
    counts = np.array([
        [confusion[true].get(pred, 0) for pred in labels]
        for true in labels
    ], dtype=float)

    # Row-normalize
    row_sums = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(
        counts,
        row_sums,
        out=np.zeros_like(counts),
        where=row_sums != 0
    ) * 100.0

    vmax = percentages.max()

    # Plot
    fig_w = max(6, 0.9 * len(labels) + 2)
    fig_h = max(5, 0.9 * len(labels) + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(percentages, vmin=0, vmax=vmax)

    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title("Confusion Matrix (Row-normalized, %)")

    # Annotate cells
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                f"{percentages[i, j]:.1f}%",
                ha="center",
                va="center",
                fontsize=9
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Percentage")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Saved row-normalized confusion matrix to: {out_path}")
    print(f"Color scale max set to: {vmax:.2f}%")


if __name__ == "__main__":
    main()
