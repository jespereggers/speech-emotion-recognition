#!/usr/bin/env python3
"""
Report an underfitting indicator per model: lower values imply stronger underfitting.
We use min(best_val_bal_acc, test_overall) as the score (since true train accuracy isn't logged);
underfitting shows up when the model fails to achieve good performance even on validation/test.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_scores(meta: dict):
    tm = meta.get("training_metrics", {})
    best_val = tm.get("best_val_bal_acc")
    test_acc = tm.get("test_balanced_accuracy")
    if test_acc is None:
        test_acc = meta.get("benchmarks", {}).get("accuracy", {}).get("overall")
    return best_val, test_acc


def main():
    rows = []
    for model_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        meta_path = model_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = load_meta(meta_path)
        best_val, test_acc = extract_scores(meta)
        if best_val is None and test_acc is None:
            continue
        score = None
        if best_val is not None and test_acc is not None:
            score = min(best_val, test_acc)
        elif best_val is not None:
            score = best_val
        else:
            score = test_acc
        rows.append((score, model_dir.name, best_val, test_acc))

    # print sorted by underfitting severity (low score first)
    for score, mid, best_val, test_acc in sorted(rows, key=lambda x: x[0]):
        print(f"Model: {mid}")
        print(f"  best_val_bal_acc: {best_val:.4f}" if best_val is not None else "  best_val_bal_acc: n/a")
        print(f"  test_overall:     {test_acc:.4f}" if test_acc is not None else "  test_overall:     n/a")
        print(f"  underfit_score:   {score:.4f}")
        print()


if __name__ == "__main__":
    main()
