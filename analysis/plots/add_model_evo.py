#!/usr/bin/env python3
"""
Plot UAR evolution across a sequence of models.
Usage: python3 analysis/plots/add_model_evo.py <model-id-1> <model-id-2> ... <model-id-n>
"""

import json
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_uar(model_id: str) -> float:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    acc = meta.get("benchmarks", {}).get("accuracy", {})
    if not acc:
        raise ValueError(f"No benchmarks.accuracy found in {meta_path}")

    # UAR = mean of per-class recall (exclude overall)
    vals = [float(v) for k, v in acc.items() if k != "overall"]
    if not vals:
        raise ValueError(f"No per-class accuracies for {model_id}")
    return float(np.mean(vals))


def plot_evolution(model_ids: List[str], uars: List[float], out_path: Path):
    n = max(3, len(model_ids))
    x = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    if uars:
        ax.plot(x[:len(uars)], uars, color="#e76f51", linewidth=2.5, marker="o", markersize=6)
    else:
        ax.scatter(x, [0.0] * len(x), color="#e76f51", s=36, zorder=3)

    for xi, yi, mid in zip(x, uars, model_ids):
        ax.text(xi, yi + 0.01, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    xticklabels = model_ids + [""] * (n - len(model_ids))
    ax.set_xticklabels(xticklabels, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("UAR (macro recall)")
    ax.set_xlabel("Model sequence")
    ax.set_title("UAR Evolution Across Model Iterations", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    model_ids = sys.argv[1:]
    uars = [load_uar(mid) for mid in model_ids] if model_ids else []
    out_path = MODELS_DIR / "model_evolution.png"
    plot_evolution(model_ids, uars, out_path)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
