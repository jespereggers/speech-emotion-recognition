import argparse
import importlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
PRECOMPUTED_W2V_MODELS = {
    "1d_cnn_gap",
    "1d_cnn_gaps",
    "1d_cnn_lstm_gaps",
    "1d_mlp_gap",
}
PRECOMPUTED_SPEC_MODELS = {
    "spc_cnn_gap",
    "spc_cnn_gaps",
    "spc_cnn_lstm_gaps",
    "spc_cnn_trns_gaps",
    "spc_cnndeep_gaps",
    "spc_cnnmid_gaps",
    "spc_cnnres_gaps",
    "spc_resnet_gaps",
    "spc_resnet_lstm_gaps",
    "spc_resnetsmall_gaps",
}
PRECOMPUTED_SMILE_MODELS = {
    "smile_mlp",
    "smile_svm",
}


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


def _find_existing_feature(features_dir: Path, stem: str, candidates: list[str]) -> Path | None:
    for name in candidates:
        path = features_dir / name
        if path.exists():
            return path

    fallback_matches = sorted(features_dir.glob(f"{stem}*.pt"))
    return fallback_matches[0] if len(fallback_matches) == 1 else None


def resolve_model_input(meta: dict, input_path: str) -> str:
    raw_path = Path(input_path)
    model_name = str(meta.get("model_name", "")).strip()

    if raw_path.suffix.lower() == ".pt":
        return str(raw_path)
    if model_name.endswith("_ft"):
        return str(raw_path)

    embeddings_dir = meta.get("embeddings_dir")
    if not embeddings_dir:
        return str(raw_path)

    features_dir = (PROJECT_ROOT / embeddings_dir).resolve()
    if not features_dir.exists():
        raise FileNotFoundError(f"Feature directory not found for model: {features_dir}")

    stem = raw_path.stem if raw_path.suffix else raw_path.name
    candidates: list[str]
    if model_name in PRECOMPUTED_W2V_MODELS:
        last_n = int((meta.get("encoder_config") or {}).get("last_n", 4))
        candidates = [f"{stem}_ln{last_n}.pt", f"{stem}.pt"]
    elif model_name in PRECOMPUTED_SPEC_MODELS or model_name in PRECOMPUTED_SMILE_MODELS:
        candidates = [f"{stem}.pt"]
    else:
        return str(raw_path)

    feature_path = _find_existing_feature(features_dir, stem, candidates)
    if feature_path is None:
        raise FileNotFoundError(
            f"Could not resolve cached features for {raw_path} in {features_dir}. "
            f"Pass the matching .pt file directly, or create cached features first."
        )
    return str(feature_path)


def main():
    parser = argparse.ArgumentParser(description="Dispatch prediction based on model_name in meta.json")
    parser.add_argument("model_id", help="Model id (folder under models/)")
    parser.add_argument(
        "input_path",
        help="Path to an audio file or a cached .pt feature file. For precomputed-feature models, WAV paths are resolved to cached features via model metadata.",
    )
    args = parser.parse_args()

    meta = load_meta(args.model_id)
    model_name = meta.get("model_name")
    if not model_name:
        raise ValueError("model_name missing in meta.json")

    predict_fn = resolve_predict_fn(model_name)
    model_input = resolve_model_input(meta, args.input_path)
    result = predict_fn(args.model_id, model_input)
    print(result)


if __name__ == "__main__":
    main()
