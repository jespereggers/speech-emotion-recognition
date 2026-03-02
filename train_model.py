#!/usr/bin/env python3
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from tools.training_meta import gen_meta
from tools.storage import save_json

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
EMB_ROOT = PROJECT_ROOT / "internal_data" / "embeddings"
INTERNAL_DATA = PROJECT_ROOT / "internal_data"


def unique_model_id() -> str:
    return uuid.uuid4().hex[:12]


TRAIN_MODULES = {
    # model_name: (python -m module, embedding_flag)
    "smile_mlp": ("torch_routes.train_smile_mlp", "--embeddings_dir"),
    "smile_svm": ("torch_routes.train_smile_svm", "--embeddings_dir"),
    "1d_cnn_gap": ("torch_routes.train_1d_cnn_gap", "--embeddings_dir"),
    "1d_cnn_gaps": ("torch_routes.train_1d_cnn_gaps", "--embeddings_dir"),
    "1d_cnn_gaps_ft": ("torch_routes.train_1d_cnn_gaps_ft", "--embeddings_dir"),
    "1d_cnn_trns_gaps_ft": ("torch_routes.train_1d_cnn_trns_gaps_ft", "--embeddings_dir"),
    "1d_cnn_lstm_gaps": ("torch_routes.train_1d_cnn_lstm_gaps", "--embeddings_dir"),
    "1d_mlp_gap": ("torch_routes.train_1d_mlp_gap", "--embeddings_dir"),
    "spc_cnn_gap": ("torch_routes.train_spc_cnn_gap", "--specs_dir"),
    "spc_cnn_gaps": ("torch_routes.train_spc_cnn_gaps", "--specs_dir"),
    "spc_cnnmid_gaps": ("torch_routes.train_spc_cnnmid_gaps", "--specs_dir"),
    "spc_cnnres_gaps": ("torch_routes.train_spc_cnnres_gaps", "--specs_dir"),
    "spc_cnn_lstm_gaps": ("torch_routes.train_spc_cnn_lstm_gaps", "--specs_dir"),
    "spc_cnn_trns_gaps": ("torch_routes.train_spc_cnn_trns_gaps", "--specs_dir"),
    "spc_resnet_gaps": ("torch_routes.train_spc_resnet_gaps", "--specs_dir"),
    "spc_resnet_lstm_gaps": ("torch_routes.train_spc_resnet_lstm_gaps", "--specs_dir"),
    "spc_cnndeep_gaps": ("torch_routes.train_spc_cnndeep_gaps", "--specs_dir"),
    "spc_resnetsmall_gaps": ("torch_routes.train_spc_resnetsmall_gaps", "--specs_dir"),
}


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 train_model.py <model_name> <embedding_folder-or-placeholder> [model_id]")
        sys.exit(1)

    model_name = sys.argv[1]
    embedding_folder = sys.argv[2]
    custom_model_id = sys.argv[3] if len(sys.argv) > 3 else None
    script_name = f"train_{model_name}.py"
    script_path = Path("scripts") / script_name

    if not script_path.exists():
        print(f"Error: {script_name} not found in scripts/.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_id = custom_model_id or unique_model_id()
    model_dir = MODELS_DIR / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    model_out = model_dir / "model.pth"
    metrics_path = model_dir / "metrics.json"

    emb_path = None
    emb_flag = TRAIN_MODULES.get(model_name, (None, None))[1]
    if emb_flag:
        emb_path = Path(embedding_folder)
        if not emb_path.is_absolute():
            emb_path = EMB_ROOT / emb_path
        if not emb_path.exists():
            print(f"Error: embeddings folder not found at {emb_path}")
            sys.exit(1)

    cmd: list[str]
    if model_name in TRAIN_MODULES:
        module, emb_flag = TRAIN_MODULES[model_name]
        print(f"Running training module: {module} (model_id={model_id})")
        cmd = [
            "python3", "-m", module,
        ]
        if emb_flag:
            cmd.extend([emb_flag, str(emb_path)])
        cmd.extend([
            "--model_out", str(model_out),
            "--metrics_out", str(metrics_path),
            "--num_workers", "0",
        ])
        # allow disabling pretrained for resnet variants
        if model_name in ["spc_resnet_gaps", "spc_resnet_lstm_gaps"] and "--no_pretrained" in sys.argv:
            cmd.append("--no_pretrained")
    else:
        print(f"Running training script: {script_name} (model_id={model_id})")
        # Pass through an explicit num_workers=0 to avoid multiprocessing issues in constrained envs
        cmd = [
            "python3", str(script_path),
            "--model-id", model_id,
            "--embeddings-dir", str(emb_path),
            "--metrics-out", str(metrics_path),
            "--model-out", str(model_out),
            "--num-workers", "0",
        ]

    subprocess.run(cmd, check=True)

    rel_artifact = model_out.relative_to(PROJECT_ROOT)
    print(f"Stored trained model at {rel_artifact}")

    training_meta = gen_meta()
    training_metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            training_metrics = json.load(f)
        metrics_path.unlink()
    else:
        print(f"Warning: metrics file {metrics_path.relative_to(PROJECT_ROOT)} not found.")

    # load encoder config + name
    encoder_cfg = {}
    encoder_name = None
    embeddings_dir = None
    if emb_path is not None:
        cfg_path = emb_path / "config.json"
        if cfg_path.exists():
            try:
                with cfg_path.open("r", encoding="utf-8") as f:
                    encoder_cfg = json.load(f)
            except Exception as e:
                print(f"Warning: failed to read encoder config at {cfg_path}: {e}")
        encoder_name = emb_path.name
        embeddings_dir = str(emb_path.relative_to(PROJECT_ROOT))
    else:
        encoder_name = "waveform"

    # copy manifest/bench for traceability
    for fname in ["manifest.csv", "bench.csv"]:
        src = INTERNAL_DATA / fname
        if src.exists():
            shutil.copy2(src, model_dir / fname)

    meta = {
        "model_id": model_id,
        "model_name": model_name,
        "artifact": str(rel_artifact),
        "artifact_dir": str(model_dir.relative_to(PROJECT_ROOT)),
        "script": str(script_path),
        "encoder_name": encoder_name,
        "encoder_config": encoder_cfg,
        "embeddings_dir": embeddings_dir,
        "training": training_meta,
        "training_metrics": training_metrics,
    }
    meta_path = model_dir / "meta.json"
    save_json(meta, meta_path.relative_to(PROJECT_ROOT))
    print(f"Wrote metadata to {meta_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
