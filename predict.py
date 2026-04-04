import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
TMP_PREDICT_ROOT = PROJECT_ROOT / "internal_data" / "tmp" / "predict"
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


def _find_existing_features(features_dir: Path, stem: str, candidates: list[str]) -> list[Path]:
    for name in candidates:
        path = features_dir / name
        if path.exists():
            return [path]

    fallback_matches = sorted(features_dir.glob(f"{stem}*.pt"))
    return fallback_matches


def _sanitize_stem(stem: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem)
    safe = safe.strip("._")
    return safe or "sample"


def _infer_feature_family(meta: dict, features_dir: Path) -> str:
    model_name = str(meta.get("model_name", "")).strip()
    if model_name in PRECOMPUTED_SPEC_MODELS:
        return "spc"
    if model_name in PRECOMPUTED_SMILE_MODELS:
        return "smile"
    if model_name in PRECOMPUTED_W2V_MODELS:
        encoder_name = " ".join(
            part for part in [meta.get("encoder_name"), features_dir.name] if part
        ).lower()
        if "hbr" in encoder_name or "hubert" in encoder_name:
            return "hbr"
        if "w2v" in encoder_name or "wav2vec" in encoder_name:
            return "w2v"
        raise ValueError(
            f"Could not infer embedding family for model '{meta.get('model_id') or model_name}' "
            f"from encoder_name='{meta.get('encoder_name')}'"
        )
    return ""


def _make_temp_cache_dir(model_id: str, raw_path: Path) -> Path:
    target_root = TMP_PREDICT_ROOT / model_id
    target_root.mkdir(parents=True, exist_ok=True)
    prefix = f"{_sanitize_stem(raw_path.stem)}_"
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(target_root)))


def _generate_missing_features(model_id: str, meta: dict, raw_path: Path, features_dir: Path) -> tuple[list[str], Path | None]:
    if not raw_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {raw_path}")

    family = _infer_feature_family(meta, features_dir)
    if not family:
        return [str(raw_path)], None

    emb_id = features_dir.name
    base_id = _sanitize_stem(raw_path.stem)
    out_dir = _make_temp_cache_dir(model_id, raw_path)

    if family == "hbr":
        from encoders.create_hbr import create_single_file as create_feature_files
        paths = create_feature_files(emb_id, str(raw_path), out_dir=str(out_dir), base_id=base_id, skip_existing=True)
    elif family == "w2v":
        from encoders.create_w2v import create_single_file as create_feature_files
        paths = create_feature_files(emb_id, str(raw_path), out_dir=str(out_dir), base_id=base_id, skip_existing=True)
    elif family == "spc":
        from encoders.create_spc import create_single_file as create_feature_files
        paths = create_feature_files(emb_id, str(raw_path), out_dir=str(out_dir), base_id=base_id, skip_existing=True)
    elif family == "smile":
        from encoders.create_smile import create_single_file as create_feature_files
        paths = create_feature_files(emb_id, str(raw_path), out_dir=str(out_dir), base_id=base_id, skip_existing=True)
    else:
        raise ValueError(f"Unsupported feature family '{family}' for model '{model_id}'")

    if not paths:
        raise RuntimeError(f"No temporary features were created for {raw_path}")
    return [str(path) for path in paths], out_dir


def resolve_model_inputs(model_id: str, meta: dict, input_path: str) -> tuple[list[str], Path | None]:
    raw_path = Path(input_path)
    model_name = str(meta.get("model_name", "")).strip()

    if raw_path.suffix.lower() == ".pt":
        return [str(raw_path)], None
    if model_name.endswith("_ft"):
        return [str(raw_path)], None

    embeddings_dir = meta.get("embeddings_dir")
    if not embeddings_dir:
        return [str(raw_path)], None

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
        return [str(raw_path)], None

    feature_paths = _find_existing_features(features_dir, stem, candidates)
    if feature_paths:
        return [str(path) for path in feature_paths], None
    return _generate_missing_features(model_id, meta, raw_path, features_dir)


def average_probabilities(results: list[dict]) -> dict:
    if not results:
        raise ValueError("No prediction results to aggregate")
    if len(results) == 1:
        return results[0]

    labels = list(results[0].keys())
    for result in results[1:]:
        for label in result:
            if label not in labels:
                labels.append(label)

    averaged = {label: 0.0 for label in labels}
    for result in results:
        for label in labels:
            averaged[label] += float(result.get(label, 0.0))

    count = float(len(results))
    for label in averaged:
        averaged[label] /= count

    total = sum(averaged.values())
    if total > 0:
        for label in averaged:
            averaged[label] /= total
    return averaged


def cleanup_temp_dir(temp_dir: Path | None) -> None:
    if temp_dir is None:
        return
    shutil.rmtree(temp_dir, ignore_errors=True)

    current = temp_dir.parent
    root = TMP_PREDICT_ROOT.resolve()
    while True:
        try:
            current_resolved = current.resolve()
        except FileNotFoundError:
            break
        if current_resolved == root.parent or root not in [current_resolved, *current_resolved.parents]:
            break
        try:
            current.rmdir()
        except OSError:
            break
        if current_resolved == root:
            break
        current = current.parent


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
    model_inputs, temp_dir = resolve_model_inputs(args.model_id, meta, args.input_path)
    try:
        results = [predict_fn(args.model_id, model_input) for model_input in model_inputs]
        result = average_probabilities(results)
        print(result)
    finally:
        cleanup_temp_dir(temp_dir)


if __name__ == "__main__":
    main()
