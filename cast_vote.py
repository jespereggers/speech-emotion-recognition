#!/usr/bin/env python3
import argparse
import csv
import importlib
import json
import re
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
MIN_OVERALL_ACC = 0.0         # minimum overall accuracy to include model
EPS_PRECISION = 1e-3          # floor to avoid zeroing classes
MODEL_WEIGHT_KEY = "overall"  # which accuracy to use for model weighting ("overall" from benchmarks)
USE_CLASS_STATS = True        # if False, ignore per-class stats and only weight by model performance
TOP_K = 2                     # blend only top-K classes per model
CLASS_SMOOTH = 0.1            # smoothing for class weights
MODEL_GAMMA = 1.5             # exponent for model weights to emphasize stronger models
USE_FULL_PROBS = True         # if True, aggregate full probability vector; if False, top-K
TOP_MODEL_COUNT = 5           # only use top-N models by weight (0 = all)


def load_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_predict_fn(model_name: str):
    mod_name = f"torch_routes.predict_{model_name}"
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "run"):
        raise AttributeError(f"{mod_name} has no run()")
    return mod.run


def find_embedding_path(base_id: str, emb_dir: Path, last_n: Optional[int]):
    candidates = sorted(emb_dir.glob(f"{base_id}*.pt"))
    for p in candidates:
        stem = p.stem
        stem_base = re.sub(r"_ln\\d+$", "", stem)
        stem_base = re.sub(r"_seg\\d+$", "", stem_base)
        if stem_base != base_id:
            continue
        if last_n is not None and re.search(r"_ln\\d+$", stem) and not stem.endswith(f"_ln{int(last_n)}"):
            continue
        return p
    return None


def compute_precisions(confusion: dict):
    pred_totals = {}
    for _, preds in confusion.items():
        for pred_lbl, count in preds.items():
            pred_totals[pred_lbl] = pred_totals.get(pred_lbl, 0) + count
    precisions = {}
    for cls in pred_totals:
        tp = confusion.get(cls, {}).get(cls, 0)
        total_pred = pred_totals.get(cls, 0)
        precisions[cls] = (tp / total_pred) if total_pred > 0 else 0.0
    return precisions


def compute_recalls(confusion: dict):
    recalls = {}
    for true_lbl, preds in confusion.items():
        total = sum(preds.values())
        tp = preds.get(true_lbl, 0)
        recalls[true_lbl] = (tp / total) if total > 0 else 0.0
    return recalls


def top_k_probs(prob_dict: dict, k: int):
    items = sorted(prob_dict.items(), key=lambda kv: kv[1], reverse=True)
    return items[:k] if k > 0 else items


def main():
    parser = argparse.ArgumentParser(description="Predict for a sample id and show per-class precision/probs for matching models.")
    parser.add_argument("sample_id", help="Sample id (must exist in bench.csv of the model)")
    parser.add_argument("filter", help="Substring to match in model_id (case-sensitive)")
    args = parser.parse_args()

    aggregated = {}
    all_classes = set()

    print("Models (filtered) with per-class precision and predicted probs for sample:")
    model_entries = []
    for model_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        if args.filter not in model_dir.name:
            continue
        meta_path = model_dir / "meta.json"
        bench_path = model_dir / "benchmarks.json"
        bench_csv = model_dir / "bench.csv"
        if not (meta_path.exists() and bench_path.exists() and bench_csv.exists()):
            continue
        try:
            meta = load_meta(meta_path)
        except Exception:
            continue
        # pick best available weight metric
        overall = meta.get("benchmarks", {}).get("accuracy", {}).get(MODEL_WEIGHT_KEY, None)
        if overall is None:
            overall = meta.get("training_metrics", {}).get("test_balanced_accuracy", None)
        if overall is None:
            overall = meta.get("training_metrics", {}).get("best_val_bal_acc", None)
        model_weight = (overall if overall is not None else 1.0) ** MODEL_GAMMA
        if overall is not None and overall < MIN_OVERALL_ACC:
            continue
        confusion = meta.get("benchmarks", {}).get("confusion", {})
        if not confusion:
            continue
        precisions = compute_precisions(confusion)
        recalls = compute_recalls(confusion)
        class_weights = {}
        for cls in set(list(precisions.keys()) + list(recalls.keys())):
            p = precisions.get(cls, 0.0)
            r = recalls.get(cls, 0.0)
            w = 0.5 * p + 0.5 * r
            class_weights[cls] = max(w, EPS_PRECISION) * (1.0 + CLASS_SMOOTH) - CLASS_SMOOTH

        model_entries.append((model_dir, meta, model_weight, class_weights, bench_csv))

    # keep top models by weight
    if TOP_MODEL_COUNT and len(model_entries) > TOP_MODEL_COUNT:
        model_entries = sorted(model_entries, key=lambda x: x[2], reverse=True)[:TOP_MODEL_COUNT]

    for model_dir, meta, model_weight, class_weights, bench_csv in model_entries:
        # find bench row
        target_row = None
        with bench_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("id") == args.sample_id:
                    target_row = row
                    break
        if target_row is None:
            continue

        model_name = meta.get("model_name")
        if not model_name:
            continue
        try:
            predict_fn = resolve_predict_fn(model_name)
        except Exception:
            continue

        # resolve input path
        inp_path = None
        if model_name == "1d_cnn_gaps_ft":
            inp_path = Path(target_row["filepath"]).resolve()
        else:
            emb_dir = meta.get("embeddings_dir") or (f"internal_data/embeddings/{meta['encoder_name']}" if meta.get("encoder_name") else None)
            if not emb_dir:
                continue
            emb_path = (PROJECT_ROOT / emb_dir).resolve()
            if not emb_path.exists():
                continue
            last_n = meta.get("encoder_config", {}).get("last_n")
            base_id = args.sample_id.split("_seg")[0]
            inp_path = find_embedding_path(base_id, emb_path, last_n)
            if inp_path is None:
                continue

        try:
            res = predict_fn(model_dir.name, str(inp_path))
        except Exception:
            continue

        print(f"- {model_dir.name}:")
        print(f"  model_weight (after gamma): {model_weight}")
        print("  per-class precision:")
        for cls, val in sorted(precisions.items()):
            print(f"    {cls}: {val}")
        print("  predicted probabilities:")
        for cls, val in sorted(res.items()):
            print(f"    {cls}: {val}")
            all_classes.add(cls)

        # contribution: probs weighted by class weight and model weight
        items = res.items() if USE_FULL_PROBS else top_k_probs(res, TOP_K)
        for cls, p in items:
            cls_w = class_weights.get(cls, EPS_PRECISION) if USE_CLASS_STATS else 1.0
            weight = model_weight * cls_w
            weighted = p * weight
            aggregated[cls] = aggregated.get(cls, 0.0) + weighted
        all_classes.update(res.keys())

    print("Done.")
    if aggregated:
        print("\nAggregated top-prediction * class-precision per class:")
        for cls in sorted(all_classes):
            val = aggregated.get(cls, 0.0)
            print(f"  {cls}: {val}")
        total = sum(aggregated.get(cls, 0.0) for cls in all_classes)
        if total > 0:
            print("\nNormalized aggregated probabilities:")
            for cls in sorted(all_classes):
                val = aggregated.get(cls, 0.0) / total
                print(f"  {cls}: {val}")


if __name__ == "__main__":
    main()

# ------------ Library API ------------
def vote(sample_id: str, filter_substr: str) -> dict:
    """
    Return normalized aggregated probabilities for a sample_id using models whose ids contain filter_substr.
    Skips models without confusion/benchmarks or below the overall accuracy threshold.
    """
    aggregated = {}
    all_classes = set()
    model_entries = []
    for model_dir in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        if filter_substr not in model_dir.name:
            continue
        meta_path = model_dir / "meta.json"
        bench_path = model_dir / "benchmarks.json"
        bench_csv = model_dir / "bench.csv"
        if not (meta_path.exists() and bench_path.exists() and bench_csv.exists()):
            continue
        try:
            meta = load_meta(meta_path)
        except Exception:
            continue
        overall = meta.get("benchmarks", {}).get("accuracy", {}).get(MODEL_WEIGHT_KEY, None)
        model_weight = (overall if overall is not None else 1.0) ** MODEL_GAMMA
        if overall is not None and overall < MIN_OVERALL_ACC:
            continue
        confusion = meta.get("benchmarks", {}).get("confusion", {})
        if not confusion:
            continue
        precisions = compute_precisions(confusion)
        recalls = compute_recalls(confusion)
        class_weights = {}
        for cls in set(list(precisions.keys()) + list(recalls.keys())):
            p = precisions.get(cls, 0.0)
            r = recalls.get(cls, 0.0)
            w = 0.5 * p + 0.5 * r
            class_weights[cls] = max(w, EPS_PRECISION) * (1.0 + CLASS_SMOOTH) - CLASS_SMOOTH
        model_entries.append((model_dir, meta, model_weight, class_weights, bench_csv))

    if TOP_MODEL_COUNT and len(model_entries) > TOP_MODEL_COUNT:
        model_entries = sorted(model_entries, key=lambda x: x[2], reverse=True)[:TOP_MODEL_COUNT]

    for model_dir, meta, model_weight, class_weights, bench_csv in model_entries:
        # find bench row
        target_row = None
        with bench_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("id") == sample_id:
                    target_row = row
                    break
        if target_row is None:
            continue
        model_name = meta.get("model_name")
        if not model_name:
            continue
        try:
            predict_fn = resolve_predict_fn(model_name)
        except Exception:
            continue
        # resolve input path
        if model_name == "1d_cnn_gaps_ft":
            inp_path = Path(target_row["filepath"]).resolve()
        else:
            emb_dir = meta.get("embeddings_dir") or (f"internal_data/embeddings/{meta['encoder_name']}" if meta.get("encoder_name") else None)
            if not emb_dir:
                continue
            emb_path = (PROJECT_ROOT / emb_dir).resolve()
            if not emb_path.exists():
                continue
            last_n = meta.get("encoder_config", {}).get("last_n")
            base_id = sample_id.split("_seg")[0]
            inp_path = find_embedding_path(base_id, emb_path, last_n)
            if inp_path is None:
                continue
        try:
            res = predict_fn(model_dir.name, str(inp_path))
        except Exception:
            continue

        # aggregate top-K probs weighted by class weight and model weight
        for cls, p in top_k_probs(res, TOP_K):
            cls_w = class_weights.get(cls, EPS_PRECISION) if USE_CLASS_STATS else 1.0
            weight = model_weight * cls_w
            weighted = p * weight
            aggregated[cls] = aggregated.get(cls, 0.0) + weighted
        all_classes.update(res.keys())
    # normalize
    probs = {cls: aggregated.get(cls, 0.0) for cls in all_classes}
    total = sum(probs.values())
    if total > 0:
        probs = {cls: val / total for cls, val in probs.items()}
    return probs
from typing import Optional
