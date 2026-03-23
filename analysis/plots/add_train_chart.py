#!/usr/bin/env python3
"""
Plot training curves (train_loss and val_bal_acc) from models/<model_id>/meta.json.

Usage:
    python3 analysis/plots/add_train_chart.py <model_id>

Saves train_chart.png into the model's folder.
"""

import sys
import json
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_history(model_id: str):
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    hist = meta.get("training_metrics", {}).get("history")
    if not hist:
        raise ValueError(f"No training_metrics.history found in {meta_path}")
    return hist


def plot_history(model_id: str, history):
    epochs = [h.get("epoch") for h in history]
    train_loss = [h.get("train_loss") for h in history]
    val_bal = [h.get("val_bal_acc") for h in history]

    fig, ax1 = plt.subplots(figsize=(6.8, 4.5))

    color_loss = "#1f77b4"
    color_val = "#e76f51"

    ax1.plot(epochs, train_loss, label="train_loss", color=color_loss, linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color=color_loss)
    ax1.tick_params(axis="y", labelcolor=color_loss)

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_bal, label="val_bal_acc", color=color_val, linewidth=2, linestyle="--")
    ax2.set_ylabel("Val Balanced Accuracy", color=color_val)
    ax2.tick_params(axis="y", labelcolor=color_val)
    ax2.set_ylim(0, 1.0)

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [l.get_label() for l in lines]
    fig.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False)

    fig.tight_layout()
    out_path = MODELS_DIR / model_id / "train_chart.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    if len(sys.argv) != 2:
        print("Usage: python3 analysis/plots/add_train_chart.py <model_id>")
        sys.exit(1)
    model_id = sys.argv[1]
    history = load_history(model_id)
    out_path = plot_history(model_id, history)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
