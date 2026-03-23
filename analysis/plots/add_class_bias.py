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


def load_benchmarks(model_id: str) -> Dict:
    bench_path = MODELS_DIR / model_id / "benchmarks.json"
    if not bench_path.exists():
        raise FileNotFoundError(f"benchmarks.json not found for model {model_id}. Run bench.py first.")
    with bench_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def count_true_labels(manifest_path: Path) -> Counter:
    # count labels in training manifest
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


def compute_wrong_pred_counts(benchmarks: Dict, bench_rows: Dict[str, str]) -> Counter:
    # counts how often each class was predicted when wrong
    counts = Counter()
    for sid, preds in benchmarks.items():
        if "error" in preds:
            continue
        true_label = bench_rows.get(sid)
        if true_label is None:
            continue
        pred_label = max(preds, key=preds.get)
        if pred_label != true_label:
            counts[pred_label] += 1
    return counts


def load_bench_rows(model_id: str) -> Dict[str, str]:
    bench_csv = MODELS_DIR / model_id / "bench.csv"
    import csv
    rows = {}
    if not bench_csv.exists():
        raise FileNotFoundError(f"bench.csv not found for model {model_id}")
    with bench_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row.get("id")
            lbl = row.get("label")
            if rid is not None and lbl is not None:
                rows[rid] = lbl
    return rows


def plot_correlation(train_counts: Counter, wrong_pred_counts: Counter, out_path: Path):
    labels = sorted(set(train_counts.keys()) | set(wrong_pred_counts.keys()))
    x = np.array([train_counts.get(lbl, 0) for lbl in labels], dtype=float)
    y = np.array([wrong_pred_counts.get(lbl, 0) for lbl in labels], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=140)
    ax.scatter(x, y, color="#1f77b4")
    for xi, yi, lbl in zip(x, y, labels):
        ax.text(xi, yi, lbl, fontsize=9, ha="right", va="bottom")

    ax.set_xlabel("Training samples per class")
    ax.set_ylabel("Wrong predictions per class (bench)")
    ax.set_title("Class bias: frequency vs. wrong predictions")

    # correlation
    if len(x) > 1 and np.any(x) and np.any(y):
        corr = np.corrcoef(x, y)[0, 1]
        ax.text(0.05, 0.95, f"Pearson r = {corr:.3f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=10, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot correlation between training class frequency and wrong predictions.")
    parser.add_argument("model_id", help="Model id (folder under models/)")
    args = parser.parse_args()

    meta = load_meta(args.model_id)
    manifest_path = Path(meta.get("artifact_dir", MODELS_DIR / args.model_id)) / "manifest.csv"
    # Fall back to internal_data/manifest.csv if not copied
    if not manifest_path.exists():
        manifest_path = PROJECT_ROOT / "internal_data" / "manifest.csv"

    train_counts = count_true_labels(manifest_path)
    bench_rows = load_bench_rows(args.model_id)
    benchmarks = load_benchmarks(args.model_id)
    wrong_pred_counts = compute_wrong_pred_counts(benchmarks, bench_rows)

    out_path = MODELS_DIR / args.model_id / "class_bias.png"
    plot_correlation(train_counts, wrong_pred_counts, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
