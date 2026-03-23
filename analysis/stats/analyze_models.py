#!/usr/bin/env python3
"""
Analyze models/*/meta.json to extract indicators of training fit, generalization, and class balance.
Heuristics (low scores = higher risk where noted):
  - val_test_gap: best_val_bal_acc - test_overall (positive gap suggests overfitting)
  - per_class_std / range: dispersion of per-class accuracies (high suggests class imbalance in performance)
  - weak_class_ratio: min_acc / mean_acc (low suggests a problematic class)
  - underfit_score: min(best_val_bal_acc, test_overall) (low suggests underfitting)
  - overfit_risk: max(val_test_gap, 0)  (larger gap => higher overfit risk)
"""
import json
import math
from pathlib import Path
from statistics import mean, pstdev

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_best_val(meta: dict):
    tm = meta.get("training_metrics", {})
    return tm.get("best_val_bal_acc")


def get_test_overall(meta: dict):
    tm = meta.get("training_metrics", {})
    test_acc = tm.get("test_balanced_accuracy")
    if test_acc is None:
        test_acc = meta.get("benchmarks", {}).get("accuracy", {}).get("overall")
    return test_acc


def get_per_class_acc(meta: dict):
    return {k: float(v) for k, v in meta.get("benchmarks", {}).get("accuracy", {}).items() if k != "overall"}


def compute_indicators(meta: dict):
    best_val = get_best_val(meta)
    test_acc = get_test_overall(meta)
    per_class = get_per_class_acc(meta)

    indicators = {}
    indicators["best_val_bal_acc"] = best_val
    indicators["test_overall"] = test_acc
    indicators["val_test_gap"] = None
    if best_val is not None and test_acc is not None:
        indicators["val_test_gap"] = best_val - test_acc

    if per_class:
        vals = list(per_class.values())
        indicators["per_class_mean"] = mean(vals)
        indicators["per_class_std"] = pstdev(vals) if len(vals) > 1 else 0.0
        indicators["per_class_range"] = max(vals) - min(vals) if len(vals) > 0 else 0.0
        indicators["weak_class_ratio"] = min(vals) / (mean(vals) if mean(vals) != 0 else math.inf)
    else:
        indicators["per_class_mean"] = None
        indicators["per_class_std"] = None
        indicators["per_class_range"] = None
        indicators["weak_class_ratio"] = None

    if best_val is not None or test_acc is not None:
        indicators["underfit_score"] = min(v for v in (best_val, test_acc) if v is not None)
    else:
        indicators["underfit_score"] = None

    if indicators["val_test_gap"] is not None:
        indicators["overfit_risk"] = max(indicators["val_test_gap"], 0.0)
    else:
        indicators["overfit_risk"] = None

    return indicators


def main():
    rows = []
    for model_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        meta_path = model_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = load_meta(meta_path)
        indicators = compute_indicators(meta)
        rows.append((model_dir.name, indicators))

    for mid, ind in rows:
        print(f"Model: {mid}")
        print(f"  best_val_bal_acc : {ind['best_val_bal_acc']:.4f}" if ind["best_val_bal_acc"] is not None else "  best_val_bal_acc : n/a")
        print(f"  test_overall     : {ind['test_overall']:.4f}" if ind["test_overall"] is not None else "  test_overall     : n/a")
        print(f"  val_test_gap     : {ind['val_test_gap']:+.4f}" if ind["val_test_gap"] is not None else "  val_test_gap     : n/a")
        if ind["per_class_mean"] is not None:
            print(f"  per_class_mean   : {ind['per_class_mean']:.4f}")
            print(f"  per_class_std    : {ind['per_class_std']:.4f}")
            print(f"  per_class_range  : {ind['per_class_range']:.4f}")
            print(f"  weak_class_ratio : {ind['weak_class_ratio']:.4f}")
        else:
            print("  per_class stats  : n/a")
        print(f"  underfit_score   : {ind['underfit_score']:.4f}" if ind["underfit_score"] is not None else "  underfit_score   : n/a")
        print(f"  overfit_risk     : {ind['overfit_risk']:.4f}" if ind["overfit_risk"] is not None else "  overfit_risk     : n/a")
        print()


if __name__ == "__main__":
    main()
