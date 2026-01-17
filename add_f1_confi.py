#!/usr/bin/env python3
"""
Plot per-class F1-scores with 95% bootstrap CIs and macro-averaged F1.
Usage: python3 add_f1_confi.py <model_id>
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
BOOTSTRAP_SAMPLES = 1000
CI_ALPHA = 0.05


def load_meta(model_id: str) -> Dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _labels_from_confusion(confusion: Dict[str, Dict[str, int]]) -> List[str]:
    labels = sorted({
        *confusion.keys(),
        *(p for rows in confusion.values() for p in rows.keys()),
    })
    return labels


def _confusion_matrix(confusion: Dict[str, Dict[str, int]], labels: List[str]) -> np.ndarray:
    return np.array([[confusion.get(t, {}).get(p, 0) for p in labels] for t in labels], dtype=int)


def _f1_from_cm(cm: np.ndarray) -> np.ndarray:
    # cm: [C,C] true x pred
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1


def bootstrap_f1(confusion: Dict[str, Dict[str, int]], labels: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    cm = _confusion_matrix(confusion, labels)
    total = int(cm.sum())
    if total <= 0:
        raise ValueError("Confusion matrix is empty; cannot compute F1.")

    probs = (cm.flatten() / total).astype(float)
    f1_samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = np.random.multinomial(total, probs).reshape(cm.shape)
        f1_samples.append(_f1_from_cm(sample))
    f1_samples = np.stack(f1_samples, axis=0)

    f1_point = _f1_from_cm(cm)
    lo = np.percentile(f1_samples, 100 * (CI_ALPHA / 2.0), axis=0)
    hi = np.percentile(f1_samples, 100 * (1.0 - CI_ALPHA / 2.0), axis=0)
    return f1_point, lo, hi, total


def plot_f1(labels: List[str], values: np.ndarray, lo: np.ndarray, hi: np.ndarray, macro: float, n_total: int, out_path: Path):
    x = np.arange(len(labels))
    fig_w = max(6.0, 0.75 * len(labels) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, 4.6), dpi=160)
    bar_color = "#2a9d8f"
    err_low = values - lo
    err_high = hi - values
    bar_width = 0.55
    bars = ax.bar(x, values, width=bar_width, color=bar_color, edgecolor="#16302c", linewidth=0.6, zorder=3)
    ax.errorbar(x, values, yerr=[err_low, err_high], fmt="none",
                ecolor="#1f2937", elinewidth=0.9, capsize=3, capthick=0.9, alpha=0.85, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.margins(x=0.02)
    ax.set_ylabel("F1-score")
    ax.set_title(f"Per-class F1 with 95% CI (macro={macro:.3f}, n={n_total})", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)

    for rect, v, hi_v in zip(bars, values, hi):
        y = min(1.06, float(hi_v) + 0.015)
        ax.text(rect.get_x() + rect.get_width() / 2.0, y, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8, rotation=90, zorder=5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python3 add_f1_confi.py <model_id>")
        return 1
    model_id = sys.argv[1]
    meta = load_meta(model_id)
    confusion = meta.get("benchmarks", {}).get("confusion")
    if not isinstance(confusion, dict) or not confusion:
        raise SystemExit("No benchmarks.confusion found in meta.json (run bench.py first).")
    labels = _labels_from_confusion(confusion)
    f1_point, lo, hi, total = bootstrap_f1(confusion, labels)
    macro = float(np.mean(f1_point)) if len(f1_point) else 0.0
    out_path = MODELS_DIR / model_id / "f1_scores.png"
    plot_f1(labels, f1_point, lo, hi, macro, total, out_path)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
