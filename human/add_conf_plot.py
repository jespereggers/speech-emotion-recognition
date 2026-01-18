#!/usr/bin/env python3
"""
Plot per-participant accuracies per class and dataset with mean + CI.
Usage: python3 human/add_conf_plot.py
"""

import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


HUMAN_DIR = Path(__file__).resolve().parent
CANONICAL_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]
BOOTSTRAP_SAMPLES = 1000
CI_ALPHA = 0.05


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def canonicalize_label(raw: str) -> Optional[str]:
    t = _norm_token(raw)
    if not t:
        return None
    if t.startswith("ang"):
        return "angry"
    if t.startswith("disgust"):
        return "disgust"
    if t.startswith("fear"):
        return "fearful"
    if t.startswith("hap"):
        return "happy"
    if t.startswith("neu"):
        return "neutral"
    if t.startswith("sad"):
        return "sad"
    return None


def canonicalize_dataset(raw: str) -> str:
    return _norm_token(raw)


def read_bench_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"bench.csv has no header: {path}")
        required = {"label", "dataset"}
        missing = sorted(required - set(fieldnames))
        if missing:
            raise ValueError(f"bench.csv missing columns {missing}: {path}")
        return list(reader)


def read_response_json(path: Path) -> Dict[str, List[int]]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blob, dict):
        raise ValueError(f"response.json is not an object: {path}")
    out: Dict[str, List[int]] = {}
    for k, v in blob.items():
        if not isinstance(v, list):
            continue
        idxs: List[int] = []
        for item in v:
            try:
                idxs.append(int(item))
            except Exception:
                continue
        out[str(k)] = idxs
    return out


def build_index_to_pred(response: Dict[str, List[int]]) -> Dict[int, str]:
    idx_to_pred: Dict[int, str] = {}
    for raw_emotion, idxs in response.items():
        pred = canonicalize_label(raw_emotion)
        if pred is None:
            continue
        for i in idxs:
            if i in idx_to_pred:
                continue
            idx_to_pred[i] = pred
    return idx_to_pred


def per_participant_acc(bench_rows: List[Dict[str, str]], idx_to_pred: Dict[int, str]) -> Dict[str, Dict[str, float]]:
    totals: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    correct: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for i, row in enumerate(bench_rows, start=1):
        ds = canonicalize_dataset(row.get("dataset", ""))
        if not ds:
            continue
        true = canonicalize_label(row.get("label", ""))
        if true is None:
            continue
        pred = idx_to_pred.get(i)
        if pred is None:
            continue
        totals[ds][true] += 1
        if pred == true:
            correct[ds][true] += 1

    acc: Dict[str, Dict[str, float]] = {}
    for ds, by_label in totals.items():
        acc[ds] = {}
        for lbl, tot in by_label.items():
            acc[ds][lbl] = (correct[ds][lbl] / tot) if tot else 0.0
    return acc


def bootstrap_ci(values: List[float]) -> Tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.array(values, dtype=float)
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    means = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = np.random.choice(arr, size=len(arr), replace=True)
        means.append(float(sample.mean()))
    lo = float(np.percentile(means, 100 * (CI_ALPHA / 2.0)))
    hi = float(np.percentile(means, 100 * (1.0 - CI_ALPHA / 2.0)))
    return mean, lo, hi


def main() -> int:
    participants = [
        p for p in HUMAN_DIR.iterdir()
        if p.is_dir() and (p / "bench.csv").exists() and (p / "response.json").exists()
    ]
    if not participants:
        raise SystemExit("No participant folders with bench.csv + response.json found.")

    per_participant: Dict[str, Dict[str, Dict[str, float]]] = {}
    datasets: set[str] = set()

    for part in sorted(participants):
        bench_rows = read_bench_csv(part / "bench.csv")
        response = read_response_json(part / "response.json")
        idx_to_pred = build_index_to_pred(response)
        acc = per_participant_acc(bench_rows, idx_to_pred)
        if not acc:
            continue
        per_participant[part.name] = acc
        datasets.update(acc.keys())

    if not per_participant:
        raise SystemExit("No usable participant accuracies found.")

    datasets = sorted(datasets)
    n = len(datasets)
    if n == 4:
        ncols = 2
    else:
        ncols = min(3, n)
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.6 * ncols, 4.0 * nrows), dpi=160)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    random.seed(42)
    np.random.seed(42)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // ncols, idx % ncols]
        xs = np.arange(len(CANONICAL_LABELS))

        for j, lbl in enumerate(CANONICAL_LABELS):
            vals = [
                per_participant[pid].get(ds, {}).get(lbl)
                for pid in per_participant
                if lbl in per_participant[pid].get(ds, {})
            ]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            jitter = np.random.normal(0, 0.04, size=len(vals))
            ax.scatter(xs[j] + jitter, vals, s=24, color="#4c78a8", alpha=0.7, zorder=3)

            mean, lo, hi = bootstrap_ci(vals)
            ax.errorbar(xs[j], mean, yerr=[[mean - lo], [hi - mean]], fmt="s",
                        color="#222222", ecolor="#222222", elinewidth=1.0, capsize=3,
                        markersize=4, zorder=4)

        ax.set_title(f"{ds.upper()}", fontsize=11, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(CANONICAL_LABELS, rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy (Recall)")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6, zorder=1)

    # Hide unused axes
    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")

    fig.tight_layout()
    out_path = HUMAN_DIR / "conf_plot.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
