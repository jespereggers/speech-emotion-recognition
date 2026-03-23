#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, Any
import statistics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(model_id: str) -> Dict[str, Any]:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_stats(acc: Dict[str, float]) -> Dict[str, Any]:
    cls_items = [(k, v) for k, v in acc.items() if k != "overall"]
    labels, vals = zip(*cls_items) if cls_items else ([], [])
    if not vals:
        raise ValueError("No per-class accuracies found.")

    mean_acc = statistics.mean(vals)
    std_acc = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    min_lab, min_val = min(cls_items, key=lambda x: x[1])
    max_lab, max_val = max(cls_items, key=lambda x: x[1])

    return {
        "overall": acc.get("overall", None),
        "mean": mean_acc,
        "std_from_mean": std_acc,
        "range": max_val - min_val,
        "best": {"label": max_lab, "accuracy": max_val},
        "worst": {"label": min_lab, "accuracy": min_val},
    }


def main():
    parser = argparse.ArgumentParser(description="Print relative stats for a model's benchmark accuracies.")
    parser.add_argument("model_id", help="Model id (folder under models/)")
    args = parser.parse_args()

    meta = load_meta(args.model_id)
    acc = meta.get("benchmarks", {}).get("accuracy")
    if not acc:
        raise SystemExit("No benchmarks.accuracy found. Run bench.py first.")

    stats = compute_stats(acc)

    print(f"Model: {args.model_id}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
