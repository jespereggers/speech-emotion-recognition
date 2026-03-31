import argparse
import importlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_meta(model_id: str) -> dict:
    meta_path = MODELS_DIR / model_id / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found for model {model_id}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_predict_fn(model_name: str):
    mod_name = f"torch_pipelines.predict_{model_name}"
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "run"):
        raise AttributeError(f"Module {mod_name} has no run()")
    return mod.run


def main():
    parser = argparse.ArgumentParser(description="Dispatch prediction based on model_name in meta.json")
    parser.add_argument("model_id", help="Model id (folder under models/)")
    parser.add_argument("wav_path", help="Path to audio file")
    args = parser.parse_args()

    meta = load_meta(args.model_id)
    model_name = meta.get("model_name")
    if not model_name:
        raise ValueError("model_name missing in meta.json")

    predict_fn = resolve_predict_fn(model_name)
    result = predict_fn(args.model_id, args.wav_path)
    print(result)


if __name__ == "__main__":
    main()
