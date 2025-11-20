import argparse
import json
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_labels() -> List[str]:
    labels_path = PROJECT_ROOT / "config" / "labels.json"
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def load_accuracy(model_id: str) -> Dict[str, float] | None:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    acc = meta.get("benchmarks", {}).get("accuracy")
    if not acc:
        return None
    return {k: float(v) for k, v in acc.items()}


def plot_comparison(models: List[str], accuracies: Dict[str, Dict[str, float]], labels: List[str], out_path: Path):
    # labels + overall at end
    plot_labels = labels + ["overall"]
    x = np.arange(len(plot_labels))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(11, 6), dpi=140)

    for i, mid in enumerate(models):
        vals = [accuracies[mid].get(lbl, 0.0) for lbl in plot_labels]
        ax.bar(x + i * width, vals, width, label=mid)

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(plot_labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison (Accuracy)", fontsize=13, fontweight="bold")
    ax.legend()

    for i, mid in enumerate(models):
        vals = [accuracies[mid].get(lbl, 0.0) for lbl in plot_labels]
        for xi, v in zip(x, vals):
            ax.text(xi + i * width, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8, rotation=90)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare benchmark accuracies across models.")
    parser.add_argument("model_ids", nargs="+", help="One or more model ids (folders under models/)")
    args = parser.parse_args()

    models = args.model_ids
    labels = load_labels()
    accuracies = {}
    valid_models = []
    for mid in models:
        acc = load_accuracy(mid)
        if acc is None:
            print(f"[WARN] Skipping {mid}: no benchmarks accuracy in meta.json (run bench_model.py and add_model_acc.py first)")
            continue
        accuracies[mid] = acc
        valid_models.append(mid)
        if not labels:
            labels = sorted([k for k in acc.keys() if k != "overall"])

    if not valid_models:
        raise SystemExit("No valid models with benchmarks found.")

    out_path = MODELS_DIR / "model_comp.png"
    plot_comparison(valid_models, accuracies, labels, out_path)
    print(f"Wrote comparison plot to {out_path}")


if __name__ == "__main__":
    main()
