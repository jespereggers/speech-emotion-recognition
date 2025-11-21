import argparse
import csv
import json
import os
from pathlib import Path
import importlib

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(model_id: str) -> dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_bench_rows(model_id: str):
    bench_path = MODELS_DIR / model_id / "bench.csv"
    if not bench_path.exists():
        raise FileNotFoundError(f"bench.csv not found for model {model_id}")
    rows = []
    with bench_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def resolve_predict_fn(model_name: str):
    mod_name = f"torch_routes.predict_{model_name}"
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "run"):
        raise AttributeError(f"{mod_name} has no run()")
    return mod.run


def bench(model_id: str):
    meta = load_meta(model_id)
    model_name = meta.get("model_name")
    if not model_name:
        raise ValueError("model_name missing in meta.json")

    bench_rows = load_bench_rows(model_id)
    labels = sorted({row["label"] for row in bench_rows})
    predict_fn = resolve_predict_fn(model_name)

    results = {}
    for row in bench_rows:
        wav_path = row["filepath"]
        file_id = row["id"]
        try:
            try:
                res = predict_fn(model_id, wav_path)
            except TypeError:
                res = predict_fn(wav_path)
            results[file_id] = res
        except Exception as e:
            results[file_id] = {"error": repr(e)}

    # save benchmarks.json
    out_path = MODELS_DIR / model_id / "benchmarks.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # compute confusion/accuracy
    id_to_label = {row["id"]: row["label"] for row in bench_rows}
    cm = {t: {p: 0 for p in labels} for t in labels}
    total = 0
    correct = 0
    for sid, preds in results.items():
        if "error" in preds:
            continue
        true_label = id_to_label.get(sid)
        if true_label not in labels:
            continue
        pred_label = max(preds, key=preds.get)
        if pred_label not in labels:
            continue
        cm[true_label][pred_label] += 1
        total += 1
        if pred_label == true_label:
            correct += 1

    acc = {}
    for t in labels:
        row_total = sum(cm[t].values())
        acc[t] = (cm[t][t] / row_total) if row_total else 0.0
    acc["overall"] = (correct / total) if total else 0.0

    # update meta
    meta.setdefault("benchmarks", {})
    meta["benchmarks"]["confusion"] = cm
    meta["benchmarks"]["accuracy"] = acc
    meta_path = MODELS_DIR / model_id / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote benchmarks to {out_path}")
    print(json.dumps({"accuracy": acc}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmarks for a single model (using its bench.csv).")
    parser.add_argument("model_id")
    args = parser.parse_args()
    bench(args.model_id)
