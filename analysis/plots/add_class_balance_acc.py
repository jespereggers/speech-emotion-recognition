#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from collections import Counter
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(model_id: str) -> Dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def count_true_labels(manifest_path: Path) -> Counter:
    import csv
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found at: {manifest_path}")
    counts = Counter()
    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = row.get("label")
            if lbl:
                counts[lbl] += 1
    return counts


def load_accuracy(meta: Dict) -> Dict[str, float]:
    acc = meta.get("benchmarks", {}).get("accuracy")
    if not acc:
        raise ValueError("No benchmarks.accuracy found in meta.json (run bench.py first).")
    return {k: float(v) for k, v in acc.items() if k != "overall"}


def plot_correlation(train_counts: Counter, acc: Dict[str, float], out_path: Path):
    labels = sorted(set(train_counts.keys()) | set(acc.keys()))
    x = np.array([train_counts.get(lbl, 0) for lbl in labels], dtype=float)
    y = np.array([acc.get(lbl, 0.0) for lbl in labels], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=140)
    ax.scatter(x, y, color="#2a9d8f")
    for xi, yi, lbl in zip(x, y, labels):
        ax.text(xi, yi, lbl, fontsize=9, ha="right", va="bottom")

    ax.set_xlabel("Training samples per class")
    ax.set_ylabel("Per-class accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Class frequency vs. accuracy")

    if len(x) > 1 and np.any(x):
        corr = np.corrcoef(x, y)[0, 1]
        ax.text(0.05, 0.95, f"Pearson r = {corr:.3f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=10, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot correlation between class frequency and per-class accuracy.")
    parser.add_argument("model_id", help="Model id (folder under models/)")
    args = parser.parse_args()

    meta = load_meta(args.model_id)
    manifest_path = Path(meta.get("artifact_dir", MODELS_DIR / args.model_id)) / "manifest.csv"
    if not manifest_path.exists():
        manifest_path = PROJECT_ROOT / "internal_data" / "manifest.csv"

    train_counts = count_true_labels(manifest_path)
    acc = load_accuracy(meta)

    out_path = MODELS_DIR / args.model_id / "class_balance_acc.png"
    plot_correlation(train_counts, acc, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
