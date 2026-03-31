#!/usr/bin/env python3
import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MODELS_DIR = PROJECT_ROOT / "models"
MIN_OVERALL_ACC = 0.0        # minimum overall/balanced accuracy to include model
EPS_PRECISION = 1e-3         # floor to avoid zeroing classes
USE_CLASS_PRECISION = True   # if False, ignore per-class precision and only weight by model performance


def load_meta(meta_path: Path):
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_predict_fn(model_name: str):
    mod_name = f"torch_pipelines.predict_{model_name}"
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


def main():
    parser = argparse.ArgumentParser(description="Predict for a sample id and show per-class precision/probs for matching models.")
    parser.add_argument("sample_id", help="Sample id (must exist in bench.csv of the model)")
    parser.add_argument("filter", help="Substring to match in model_id (case-sensitive)")
    args = parser.parse_args()

    aggregated = {}
    all_classes = set()

    print("Models (filtered) with per-class precision and predicted probs for sample:")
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
        tm = meta.get("training_metrics", {}) or {}
        overall = tm.get("test_balanced_accuracy")
        if overall is None:
            overall = tm.get("best_val_bal_acc")
        if overall is None:
            overall = meta.get("benchmarks", {}).get("accuracy", {}).get("overall")
        model_weight = overall if overall is not None else 1.0
        if overall is not None and overall < MIN_OVERALL_ACC:
            continue
        confusion = meta.get("benchmarks", {}).get("confusion", {})
        if not confusion:
            continue
        precisions = compute_precisions(confusion)
        precisions = {k: max(v, EPS_PRECISION) for k, v in precisions.items()}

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
        print("  per-class precision:")
        for cls, val in sorted(precisions.items()):
            print(f"    {cls}: {val}")
        print("  predicted probabilities:")
        for cls, val in sorted(res.items()):
            print(f"    {cls}: {val}")
            all_classes.add(cls)

        # contribution: full probability vector weighted by per-class precision (optional) and model weight
        for cls, p in res.items():
            cls_prec = precisions.get(cls, EPS_PRECISION)
            weight = model_weight * (cls_prec if USE_CLASS_PRECISION else 1.0)
            weighted = p * weight
            aggregated[cls] = aggregated.get(cls, 0.0) + weighted
            all_classes.add(cls)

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
        tm = meta.get("training_metrics", {}) or {}
        overall = tm.get("test_balanced_accuracy")
        if overall is None:
            overall = tm.get("best_val_bal_acc")
        if overall is None:
            overall = meta.get("benchmarks", {}).get("accuracy", {}).get("overall")
        model_weight = overall if overall is not None else 1.0
        if overall is not None and overall < MIN_OVERALL_ACC:
            continue
        confusion = meta.get("benchmarks", {}).get("confusion", {})
        if not confusion:
            continue
        precisions = compute_precisions(confusion)
        precisions = {k: max(v, EPS_PRECISION) for k, v in precisions.items()}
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

        # aggregate full probs weighted by class precision (optional) and model weight
        for cls, p in res.items():
            cls_prec = precisions.get(cls, EPS_PRECISION)
            weight = model_weight * (cls_prec if USE_CLASS_PRECISION else 1.0)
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
