#!/usr/bin/env python3
"""
Plot per-class F1-scores with 95% bootstrap CIs and macro-averaged F1.
Usage: python3 add_f1_confi.py <model_id> [<model_id> ...]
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


def _recall_from_cm(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    fn = cm.sum(axis=1).astype(float) - tp
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return recall


def bootstrap_f1(confusion: Dict[str, Dict[str, int]], labels: List[str]) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, int, float, float, float
]:
    cm = _confusion_matrix(confusion, labels)
    total = int(cm.sum())
    if total <= 0:
        raise ValueError("Confusion matrix is empty; cannot compute F1.")

    probs = (cm.flatten() / total).astype(float)
    f1_samples = []
    uar_samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = np.random.multinomial(total, probs).reshape(cm.shape)
        f1_samples.append(_f1_from_cm(sample))
        uar_samples.append(float(_recall_from_cm(sample).mean()))
    f1_samples = np.stack(f1_samples, axis=0)

    f1_point = _f1_from_cm(cm)
    lo = np.percentile(f1_samples, 100 * (CI_ALPHA / 2.0), axis=0)
    hi = np.percentile(f1_samples, 100 * (1.0 - CI_ALPHA / 2.0), axis=0)
    uar_point = float(_recall_from_cm(cm).mean())
    uar_lo = float(np.percentile(uar_samples, 100 * (CI_ALPHA / 2.0)))
    uar_hi = float(np.percentile(uar_samples, 100 * (1.0 - CI_ALPHA / 2.0)))
    return f1_point, lo, hi, total, uar_point, uar_lo, uar_hi


def plot_f1(
    labels: List[str],
    model_series: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
):
    x = np.arange(len(labels))
    fig_w = max(6.0, 0.7 * len(labels) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, 4.9), dpi=160)

    colors = ["#2a9d8f", "#4c78a8", "#e76f51", "#6a4c93", "#f4a261", "#264653"]
    n_models = max(1, len(model_series))
    width = 0.8 / n_models
    legend_labels = []
    summary_lines = []

    def short_label(s: str, max_len: int = 18) -> str:
        s = str(s)
        return s if len(s) <= max_len else s[: max_len - 1] + "…"

    for i, (mid, series) in enumerate(model_series.items()):
        values = series["values"]
        lo = series["lo"]
        hi = series["hi"]
        macro = series["macro"]
        n_total = series["n_total"]

        offset = (i - (n_models - 1) / 2.0) * width
        err_low = values - lo
        err_high = hi - values
        color = colors[i % len(colors)]

        bars = ax.bar(
            x + offset,
            values,
            width=width * 0.9,
            color=color,
            edgecolor="#16302c",
            linewidth=0.6,
            zorder=3,
            label=short_label(mid),
        )
        ax.errorbar(
            x + offset,
            values,
            yerr=[err_low, err_high],
            fmt="none",
            ecolor="#1f2937",
            elinewidth=0.9,
            capsize=3,
            capthick=0.9,
            alpha=0.85,
            zorder=4,
        )

        for rect, v, hi_v in zip(bars, values, hi):
            y = min(1.06, float(hi_v) + 0.015)
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                y,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
                zorder=5,
            )

        legend_labels.append(short_label(mid))
        summary_lines.append(f"{short_label(mid, 28)}  macro={macro:.3f}  n={n_total}")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.margins(x=0.02)
    ax.set_ylabel("F1-score")
    ax.set_title("Per-class F1 with 95% CI", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)

    if summary_lines:
        fig.text(0.01, 0.02, "\n".join(summary_lines), ha="left", va="bottom", fontsize=8, color="#233043")

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(3, n_models),
              frameon=False, fontsize=9)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python3 add_f1_confi.py <model_id> [<model_id> ...]")
        return 1
    model_ids = sys.argv[1:]
    model_series: Dict[str, Dict[str, np.ndarray]] = {}
    label_union: set[str] = set()

    for model_id in model_ids:
        meta = load_meta(model_id)
        confusion = meta.get("benchmarks", {}).get("confusion")
        if not isinstance(confusion, dict) or not confusion:
            raise SystemExit(f"No benchmarks.confusion found for {model_id} (run bench.py first).")
        labels = _labels_from_confusion(confusion)
        label_union.update(labels)

    labels = sorted(label_union)
    labels_with_overall = labels + ["overall"]
    for model_id in model_ids:
        meta = load_meta(model_id)
        confusion = meta.get("benchmarks", {}).get("confusion")
        f1_point, lo, hi, total, uar_point, uar_lo, uar_hi = bootstrap_f1(confusion, labels)
        values = np.concatenate([f1_point, [uar_point]])
        lo = np.concatenate([lo, [uar_lo]])
        hi = np.concatenate([hi, [uar_hi]])
        macro = float(np.mean(f1_point)) if len(f1_point) else 0.0
        model_series[model_id] = {
            "values": values,
            "lo": lo,
            "hi": hi,
            "macro": float(macro),
            "n_total": int(total),
        }

    if len(model_ids) == 1:
        out_path = MODELS_DIR / model_ids[0] / "f1_scores.png"
    else:
        out_path = MODELS_DIR / "f1_scores.png"
    plot_f1(labels_with_overall, model_series, out_path)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
