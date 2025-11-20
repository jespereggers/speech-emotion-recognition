import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_labels() -> list[str]:
    labels_path = PROJECT_ROOT / "config" / "labels.json"
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def load_meta(model_id: str) -> dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_bench_manifest(model_id: str) -> dict:
    bench_path = MODELS_DIR / model_id / "bench.csv"
    if not bench_path.exists():
        raise FileNotFoundError(f"bench.csv not found for model {model_id}")
    id_to_label = {}
    with bench_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            id_to_label[row["id"]] = row["label"]
    return id_to_label


def load_predictions(model_id: str) -> dict:
    preds_path = MODELS_DIR / model_id / "benchmarks.json"
    if not preds_path.exists():
        raise FileNotFoundError(f"benchmarks.json not found for model {model_id}")
    with preds_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def add_model_acc(model_id: str) -> dict:
    labels = load_labels()
    id_to_label = load_bench_manifest(model_id)
    preds = load_predictions(model_id)
    meta = load_meta(model_id)

    # init confusion matrix
    cm = {t: {p: 0 for p in labels} for t in labels}
    total = 0
    correct = 0

    for sample_id, probs in preds.items():
        if "error" in probs:
            continue
        true_label = id_to_label.get(sample_id)
        if true_label not in labels:
            continue
        pred_label = max(probs, key=probs.get)
        if pred_label not in labels:
            continue
        cm[true_label][pred_label] += 1
        total += 1
        if pred_label == true_label:
            correct += 1

    per_class = {}
    for t in labels:
        row_total = sum(cm[t].values())
        per_class[t] = (cm[t][t] / row_total) if row_total else 0.0
    per_class["overall"] = (correct / total) if total else 0.0

    meta.setdefault("benchmarks", {})
    meta["benchmarks"]["confusion"] = cm
    meta["benchmarks"]["accuracy"] = per_class

    meta_path = MODELS_DIR / model_id / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps({"confusion": cm, "accuracy": per_class}, indent=2))
    return meta


def main():
    parser = argparse.ArgumentParser(description="Compute accuracies on a model's bench.csv and update meta.json.")
    parser.add_argument("model_id")
    args = parser.parse_args()
    add_model_acc(args.model_id)


if __name__ == "__main__":
    main()
