import argparse
import importlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(model_id: str) -> dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta not found: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_bench_csv(model_id: str):
    bench_path = MODELS_DIR / model_id / "bench.csv"
    if not bench_path.exists():
        raise FileNotFoundError(f"Bench CSV not found: {bench_path}")
    rows = []
    with bench_path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != len(header):
                continue
            rows.append(dict(zip(header, parts)))
    return rows


def resolve_predict_fn(model_name: str):
    mod_candidates = [
        f"predict_{model_name}",
        f"torch_routes.predict_{model_name}",
    ]
    last_exc = None
    for mod_name in mod_candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "run"):
                return mod.run
        except Exception as e:
            last_exc = e
            continue
    raise ImportError(f"Could not import run() for model '{model_name}'. Last error: {last_exc}")


def main(model_id: str):
    meta = load_meta(model_id)
    model_name = meta.get("model_name")
    if not model_name:
        raise ValueError("model_name missing in meta.json")

    bench_rows = load_bench_csv(model_id)
    predict_fn = resolve_predict_fn(model_name)

    results = {}
    for row in bench_rows:
        wav_path = row["filepath"]
        file_id = row["id"]
        try:
            res = predict_fn(model_id, wav_path) if model_name == "1d_cnn_gap" else predict_fn(wav_path)
            results[file_id] = res
        except Exception as e:
            results[file_id] = {"error": repr(e)}

    out_path = MODELS_DIR / model_id / "benchmarks.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Wrote benchmarks to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run bench samples for a single trained model.")
    parser.add_argument("model_id", help="Model id (folder under models/)")
    args = parser.parse_args()
    main(args.model_id)
