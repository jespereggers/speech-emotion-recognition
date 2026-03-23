#!/usr/bin/env python3
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_metrics(meta: dict):
    train_metrics = meta.get("training_metrics", {})
    best_val = train_metrics.get("best_val_bal_acc")
    test_acc = train_metrics.get("test_balanced_accuracy")
    # sometimes stored in benchmarks
    if test_acc is None:
        test_acc = meta.get("benchmarks", {}).get("accuracy", {}).get("overall")
    return best_val, test_acc


def main():
    for model_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        meta_path = model_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = load_meta(meta_path)
        best_val, test_acc = extract_metrics(meta)
        if best_val is None and test_acc is None:
            continue
        model_id = meta.get("model_id", model_dir.name)
        print(f"Model: {model_id}")
        if best_val is not None:
            print(f"  best_val_bal_acc: {best_val:.4f}")
        else:
            print("  best_val_bal_acc: n/a")
        if test_acc is not None:
            print(f"  test_overall:     {test_acc:.4f}")
        else:
            print("  test_overall:     n/a")
        if best_val is not None and test_acc is not None:
            gap = best_val - test_acc
            print(f"  val - test gap:   {gap:+.4f}")
        print()


if __name__ == "__main__":
    main()
