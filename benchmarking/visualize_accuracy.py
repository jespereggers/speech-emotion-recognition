#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MultipleLocator


project_path = Path(__file__).resolve().parents[1]

CONFIG_LABELS = []
CONFIG_DATASETS = []


def load_json(fp: Path) -> dict:
    with fp.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model_meta(data_dir: Path, model_id: str) -> dict:
    candidates = [
        data_dir / "model" / model_id / "meta.json",
        project_path / "models" / model_id / "meta.json",
        project_path / "models" / f"{model_id}.json",
    ]
    for path in candidates:
        if path.exists():
            return load_json(path)
    return {}


def compute_accuracies_from_counts(cm: dict, labels: list[str]) -> dict:
    """cm[true][pred] -> count; return per-class and overall accuracies in [0..1]."""
    for t in labels:
        cm.setdefault(t, {})
        for p in labels:
            cm[t].setdefault(p, 0)

    per_class = {}
    diag = 0
    total = 0
    for t in labels:
        row_total = sum(cm[t][p] for p in labels)
        correct = cm[t][t]
        per_class[t] = (correct / row_total) if row_total else 0.0
        diag += correct
        total += row_total

    per_class["overall"] = (diag / total) if total else 0.0
    return per_class


def build_accuracy_df(raw: dict, labels: list[str]) -> pd.DataFrame:
    """Rows=models, cols=labels + overall. Prefer raw['meta'][model] if present."""
    meta = raw.get("meta", {})
    rows = {}
    for model_id, val in raw.items():
        if model_id == "meta":
            continue
        if model_id in meta:
            accs = dict(meta[model_id])
        else:
            accs = compute_accuracies_from_counts(val, labels)

        row = {lab: float(accs.get(lab, 0.0)) for lab in labels}
        row["overall"] = float(accs.get("overall", 0.0))
        rows[model_id] = row

    return pd.DataFrame.from_dict(rows, orient="index")


def plot_perclass_heatmap(df: pd.DataFrame, labels: list[str], save_path: Path, data_dir: Path):
    cols = [c for c in labels if c in df.columns]
    if "overall" in df.columns:
        cols += ["overall"]
    df = df[cols]

    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=140)
    im = ax.imshow(df.values, aspect="auto", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=20, ha="right")
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index)

    ax.set_title("Model Performance by Emotion (0-1)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Model")

    datasets = []
    ref_meta = None
    for model_id in df.index:
        meta = load_model_meta(data_dir, model_id)
        training = meta.get("training", {}) if meta else {}
        if ref_meta is None:
            ref_meta = training
        elif training != ref_meta:
            print("WARNING: Inconsistent model training")
        datasets.extend(ds for ds in training.keys() if ds != "overall")

    if not datasets:
        datasets = ["None"]

    subtitle = []
    if labels:
        subtitle.append("Labels: " + ", ".join(labels))
    if datasets:
        subtitle.append("Datasets: " + ", ".join(datasets))
    if subtitle:
        ax.set_title(ax.get_title() + "\n" + " | ".join(subtitle))

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Score")
    cbar.ax.yaxis.set_major_locator(MultipleLocator(0.2))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    cbar.minorticks_off()
    cbar.ax.tick_params(length=6, width=1)

    n_rows, n_cols = df.shape
    for i in range(n_rows):
        for j in range(n_cols):
            val = df.iat[i, j]
            ax.text(j, i, f"{val * 100:.1f}%", ha="center", va="center", fontsize=9, color="black")

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", linestyle="-", linewidth=0.3, alpha=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_heatmap(cm: dict, model_name: str, labels: list[str], save_path: Path, data_dir: Path):
    """Plot one model's confusion matrix as percentages (rows sum to 1)."""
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
    ax.set_title(f"Confusion Matrix - {model_name} (overall={overall:.3f})", fontsize=13, fontweight="bold")

    subtitle = []
    meta = load_model_meta(data_dir, model_name)
    datasets = [ds for ds in meta.get("training", {}).keys() if ds != "overall"] if meta else []
    if datasets:
        subtitle.append("Datasets: " + ", ".join(datasets))
    if subtitle:
        ax.set_title(ax.get_title() + "\n" + " ".join(subtitle))

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Percentage")
    cbar.ax.yaxis.set_major_locator(MultipleLocator(0.2))
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    cbar.minorticks_off()
    cbar.ax.tick_params(length=6, width=1)

    n = len(labels)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat_pct[i, j] * 100:.1f}%", ha="center", va="center", fontsize=9, color="black")

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", linestyle="-", linewidth=0.3, alpha=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize accuracies/confusion from models_accuracy.json (new format).")
    parser.add_argument("viz", choices=["perclass", "confusion"], help="Visualization type")
    parser.add_argument("snapshot", nargs="?", help="optional snapshot folder name")
    parser.add_argument("--model", help="Model id for confusion matrix (defaults to first model in JSON)")
    args = parser.parse_args()

    data_dir = project_path / ("snapshots" / args.snapshot if args.snapshot else "internal_data")
    raw = load_json(data_dir / "models_accuracy.json")

    if CONFIG_LABELS:
        labels = CONFIG_LABELS
    else:
        first_model = next(k for k in raw.keys() if k != "meta")
        labels = sorted(raw[first_model].keys())

    if args.viz == "perclass":
        df = build_accuracy_df(raw, labels)
        out = data_dir / "perclass_plot.png"
        plot_perclass_heatmap(df, labels, out, data_dir)
        print(f"Wrote {out}")
    else:
        model_id = args.model or next(k for k in raw.keys() if k != "meta")
        if model_id not in raw or model_id == "meta":
            raise SystemExit(f"Model '{model_id}' not found in JSON.")
        cm = raw[model_id]
        out = data_dir / "confusion_plot.png"
        plot_confusion_heatmap(cm, model_id, labels, out, data_dir)
        print(f"Wrote {out}")
