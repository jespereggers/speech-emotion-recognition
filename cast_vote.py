#!/usr/bin/env python3
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Filter models by id substring and show per-class precision.")
    parser.add_argument("filter", help="Substring to match in model_id (case-sensitive)")
    args = parser.parse_args()

    print("Models and per-class precision (TP / predicted counts) from confusion matrices:")
    for model_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        if args.filter not in model_dir.name:
            continue
        meta_path = model_dir / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = load_meta(meta_path)
        except Exception:
            continue
        cm = meta.get("benchmarks", {}).get("confusion", {})
        if not cm:
            continue
        # compute precision per predicted class: TP / total predicted for that class
        pred_totals = {}
        for true_lbl, preds in cm.items():
            for pred_lbl, count in preds.items():
                pred_totals[pred_lbl] = pred_totals.get(pred_lbl, 0) + count
        precisions = {}
        for cls in pred_totals:
            tp = cm.get(cls, {}).get(cls, 0)
            total_pred = pred_totals.get(cls, 0)
            precisions[cls] = (tp / total_pred) if total_pred > 0 else 0.0
        if any(v == 0.0 for v in precisions.values()):
            continue  # skip models with zero precision in any class
        model_id = meta.get("model_id", model_dir.name)
        print(f"- {model_id}:")
        for cls, val in sorted(precisions.items()):
            print(f"    {cls}: {val}")
    print("Done.")


if __name__ == "__main__":
    main()
