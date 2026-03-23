import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_labels() -> list[str]:
    labels_path = PROJECT_ROOT / "config" / "labels.json"
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def load_confusion(model_id: str) -> dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    cm = meta.get("benchmarks", {}).get("confusion")
    if not cm:
        raise ValueError("Confusion matrix not found in meta['benchmarks']['confusion']")
    return cm


def plot_confusion(cm: dict, labels: list[str], out_path: Path):
    mat = np.array([[cm.get(t, {}).get(p, 0) for p in labels] for t in labels], dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    mat_pct = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0)

    correct = np.trace(mat)
    total = mat.sum()
    overall = (correct / total) if total else 0.0

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=140)
    im = ax.imshow(mat_pct, aspect="equal", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"(overall={overall:.3f})", fontsize=13, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Percentage")

    n = len(labels)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat_pct[i, j]*100:.1f}%", ha="center", va="center", fontsize=9, color="black")

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", linestyle="-", linewidth=0.3, alpha=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Create confusion matrix plot for a single model.")
    parser.add_argument("model_id")
    args = parser.parse_args()

    cm = load_confusion(args.model_id)
    # Use all labels present in the confusion matrix (true or predicted) to match the bench run.
    labels = sorted({
        *cm.keys(),
        *(p for rows in cm.values() for p in rows.keys()),
    })
    out_path = MODELS_DIR / args.model_id / "confusion_plot.png"
    plot_confusion(cm, labels, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
