import argparse
import csv
import importlib
import json
import os
import re
from pathlib import Path
from typing import Optional, List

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


def read_bench_csv(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Bench CSV not found: {csv_path}")
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in bench CSV: {csv_path}")
    return rows


def resolve_embedding_path(base_id: str, emb_dir: Path, last_n: Optional[int]) -> List[Path]:
    """
    Return embedding/spec paths whose base id matches bench id exactly.
    Accepts segment suffixes (_segX) and optional _ln{last_n}.
    """
    def base_of(path: Path) -> str:
        stem = path.stem
        stem = re.sub(r"_ln\d+$", "", stem)
        stem = re.sub(r"_seg\d+$", "", stem)
        return stem

    candidates = sorted(emb_dir.glob(f"{base_id}*.pt"))
    matched = []
    for p in candidates:
        if base_of(p) != base_id:
            continue
        if last_n is not None and not p.stem.endswith(f"_ln{last_n}") and re.search(r"_ln\d+$", p.stem):
            continue
        matched.append(p)
    return matched


def bench(model_id: str, bench_csv: Optional[str] = None):
    meta = load_meta(model_id)
    model_name = meta.get("model_name")
    if not model_name:
        raise ValueError("model_name missing in meta.json")

    external_bench = bench_csv is not None
    bench_source = Path(bench_csv) if bench_csv else (MODELS_DIR / model_id / "bench.csv")
    bench_rows = read_bench_csv(bench_source) if external_bench else load_bench_rows(model_id)
    bench_ids = {row["id"]: row["label"] for row in bench_rows}
    labels = sorted(set(bench_ids.values()))
    predict_fn = resolve_predict_fn(model_name)

    results = {}

    if model_name == "weighted_voter":
        # custom voting over bench.csv using cast_vote probabilities
        from cast_vote import vote
        bench_rows = load_bench_rows(model_id)
        bench_ids = {row["id"]: row["label"] for row in bench_rows}
        labels = sorted(set(bench_ids.values()))
        results = {}
        dataset_filter = meta.get("dataset", "")
        for row in bench_rows:
            sid = row["id"]
            probs = vote(sid, dataset_filter)
            if not probs:
                results[sid] = {"error": "no vote"}
                continue
            # ensure only labels considered
            filtered = {k: float(v) for k, v in probs.items() if k in labels}
            if not filtered:
                results[sid] = {"error": "no matching labels"}
                continue
            s = sum(filtered.values())
            if s > 0:
                for k in filtered:
                    filtered[k] /= s
            results[sid] = filtered
        # compute confusion/accuracy
        id_to_label = bench_ids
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
        out_path = MODELS_DIR / model_id / "benchmarks.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        meta.setdefault("benchmarks", {})
        meta["benchmarks"]["confusion"] = cm
        meta["benchmarks"]["accuracy"] = acc
        meta_path = MODELS_DIR / model_id / "meta.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"Wrote benchmarks to {out_path}")
        print(json.dumps({"accuracy": acc}, indent=2))
        return

    if model_name == "1d_cnn_gaps_ft":
        # end-to-end model: run directly on WAVs listed in bench.csv
        for row in bench_rows:
            wav_path = Path(row["filepath"])
            bid = row["id"]
            try:
                try:
                    res = predict_fn(model_id, str(wav_path))
                except TypeError:
                    res = predict_fn(str(wav_path))
            except Exception as e:
                results[bid] = {"error": repr(e)}
                continue
            if "error" in res:
                results[bid] = res
                continue
            results[bid] = res
    else:
        emb_dir = meta.get("embeddings_dir") or (f"internal_data/embeddings/{meta['encoder_name']}" if meta.get("encoder_name") else None)
        if not emb_dir:
            raise ValueError("embeddings_dir missing in meta.json")
        emb_path = (PROJECT_ROOT / emb_dir).resolve()
        if not emb_path.exists():
            raise FileNotFoundError(f"Embeddings folder not found: {emb_path}")

        last_n = meta.get("encoder_config", {}).get("last_n")
        seen_ids = set()

        for fp in sorted(emb_path.glob("*.pt")):
            base_id = re.sub(r"_ln\d+$", "", fp.stem)
            base_id = re.sub(r"_seg\d+$", "", base_id)
            if base_id not in bench_ids:
                continue

            if last_n is not None and not fp.stem.endswith(f"_ln{int(last_n)}") and re.search(r"_ln\d+$", fp.stem):
                continue

            try:
                try:
                    res = predict_fn(model_id, str(fp))
                except TypeError:
                    res = predict_fn(str(fp))
            except Exception as e:
                results.setdefault(base_id, {"error": repr(e)})
                continue

            seen_ids.add(base_id)
            if "error" in res:
                results[base_id] = res
                continue

            agg = results.get(base_id, {})
            if "error" in agg:
                continue
            if not agg:
                agg = {}
            for k, v in res.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            agg["_count"] = agg.get("_count", 0) + 1
            results[base_id] = agg

        for bid, agg in list(results.items()):
            if "error" in agg:
                continue
            cnt = agg.pop("_count", None)
            if not cnt:
                results[bid] = {"error": f"no usable embeddings for id {bid}"}
                continue
            for k in list(agg.keys()):
                agg[k] /= cnt
            s = sum(agg.values())
            if s > 0:
                for k in agg:
                    agg[k] /= s
            results[bid] = agg

        for bid in bench_ids:
            if bid not in results:
                results[bid] = {"error": f"no embeddings found for id {bid} in {emb_path}"}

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

    # save benchmarks.json
    out_path = MODELS_DIR / model_id / "benchmarks.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # update meta, flagging external bench source when used
    meta.setdefault("benchmarks", {})
    meta["benchmarks"]["confusion"] = cm
    meta["benchmarks"]["accuracy"] = acc
    if external_bench:
        meta["benchmarks"]["source"] = {
            "type": "external",
            "path": str(bench_source),
        }
    else:
        meta["benchmarks"].pop("source", None)
    meta_path = MODELS_DIR / model_id / "meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote benchmarks to {out_path}")
    print(json.dumps({"accuracy": acc}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmarks for a model. Usage: python3 bench.py <model_id> [path/to/custom_bench.csv]")
    parser.add_argument("model_id", help="Model id to evaluate (folder under models/)")
    parser.add_argument("bench_csv", nargs="?", help="Optional custom bench CSV path")
    args = parser.parse_args()
    bench(args.model_id, bench_csv=args.bench_csv)
