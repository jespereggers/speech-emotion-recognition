import argparse
import csv
import importlib
import json
import os
from pathlib import Path

import torch

from torch_routes.models_spec import SpecCNNGAP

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


def _load_checkpoint(model_id: str, device: torch.device):
    model_path = MODELS_DIR / model_id / "model.pth"
    if not model_path.exists():
        model_path = MODELS_DIR / f"{model_id}.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"model checkpoint not found for id {model_id}")
    checkpoint = torch.load(model_path, map_location=device)
    return checkpoint, model_path


def bench_spc(model_id: str, bench_rows: list[dict], embeddings_dir: Path) -> dict:
    """
    Run benchmarking for spectrogram-based CNN using precomputed specs (.pt) in embeddings_dir.
    Aggregates predictions across all segments per utterance by mean-probability.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, _ = _load_checkpoint(model_id, device)
    label_names = checkpoint.get("label_names") or sorted({row["label"] for row in bench_rows})
    model = SpecCNNGAP(n_classes=len(label_names), hidden=128, mlp_hidden=128, dropout=0.35).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results: dict[str, dict] = {}
    for row in bench_rows:
        base_id = row["id"]
        seg_files = sorted(embeddings_dir.glob(f"{base_id}*.pt"))
        if not seg_files:
            results[base_id] = {"error": f"no spectrograms found for id {base_id} in {embeddings_dir}"}
            continue

        seg_probs = []
        try:
            with torch.no_grad():
                for fp in seg_files:
                    blob = torch.load(fp, map_location=device)
                    spec = blob.get("spec")
                    if spec is None:
                        raise RuntimeError(f"{fp.name} missing 'spec'")
                    if spec.dim() == 2:
                        spec = spec.unsqueeze(0)
                    tensor = spec.unsqueeze(0).to(device)  # [1,1,H,W]
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
                    seg_probs.append(probs)
        except Exception as e:
            results[base_id] = {"error": repr(e)}
            continue

        if not seg_probs:
            results[base_id] = {"error": f"no usable spectrograms for id {base_id}"}
            continue

        mean_probs = torch.stack(seg_probs, dim=0).mean(dim=0)
        out = {lbl: float(p) for lbl, p in zip(label_names, mean_probs.tolist())}
        # normalize in case of numerical drift
        s = sum(out.values())
        if s > 0:
            for k in out:
                out[k] = out[k] / s
        results[base_id] = out
    return results


def bench(model_id: str):
    meta = load_meta(model_id)
    model_name = meta.get("model_name")
    if not model_name:
        raise ValueError("model_name missing in meta.json")

    bench_rows = load_bench_rows(model_id)
    labels = sorted({row["label"] for row in bench_rows})
    if model_name == "spc_cnn_gap":
        emb_dir = meta.get("embeddings_dir")
        if not emb_dir and meta.get("encoder_name"):
            emb_dir = f"internal_data/embeddings/{meta['encoder_name']}"
        if not emb_dir:
            raise ValueError("embeddings_dir missing in meta.json for spectrogram model")
        emb_path = (PROJECT_ROOT / emb_dir).resolve()
        if not emb_path.exists():
            raise FileNotFoundError(f"Embeddings folder not found: {emb_path}")
        results = bench_spc(model_id, bench_rows, emb_path)
    else:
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
