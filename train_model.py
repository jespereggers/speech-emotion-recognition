#!/usr/bin/env python3
import json
import subprocess
import sys
import uuid
from pathlib import Path

from tools.training_meta import gen_meta
from tools.storage import save_json

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
EMB_ROOT = PROJECT_ROOT / "internal_data" / "embeddings"


def unique_model_id() -> str:
    return uuid.uuid4().hex[:12]


def find_artifact(model_id: str) -> Path:
    pattern = f"{model_id}.*"
    matches = list(MODELS_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No artifact named {pattern} was written to {MODELS_DIR}. "
            "Ensure the training script uses TRAIN_MODEL_ID for its output filename."
        )
    if len(matches) > 1:
        print(f"Warning: multiple artifacts match {pattern}; selecting the first.")
    return matches[0]


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 train_model.py <model_name> <embedding_folder>")
        sys.exit(1)

    model_name = sys.argv[1]
    embedding_folder = sys.argv[2]
    script_name = f"train_{model_name}.py"
    script_path = Path("scripts") / script_name

    if not script_path.exists():
        print(f"Error: {script_name} not found in scripts/.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_id = unique_model_id()

    metrics_path = MODELS_DIR / f"{model_id}_metrics.json"

    print(f"Running training script: {script_name} (model_id={model_id})")
    emb_path = Path(embedding_folder)
    if not emb_path.is_absolute():
        emb_path = EMB_ROOT / emb_path
    if not emb_path.exists():
        print(f"Error: embeddings folder not found at {emb_path}")
        sys.exit(1)
    # Pass through an explicit num_workers=0 to avoid multiprocessing issues in constrained envs
    subprocess.run(
        [
            "python3", str(script_path),
            "--model-id", model_id,
            "--embeddings-dir", str(emb_path),
            "--metrics-out", str(metrics_path),
            "--num-workers", "0",
        ],
        check=True,
    )

    artifact_path = find_artifact(model_id)
    rel_artifact = artifact_path.relative_to(PROJECT_ROOT)
    print(f"Stored trained model at {rel_artifact}")

    training_meta = gen_meta()
    training_metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            training_metrics = json.load(f)
        metrics_path.unlink()
    else:
        print(f"Warning: metrics file {metrics_path.relative_to(PROJECT_ROOT)} not found.")
    meta = {
        "model_id": model_id,
        "model_name": model_name,
        "artifact": str(rel_artifact),
        "script": str(script_path),
        "training": training_meta,
        "training_metrics": training_metrics,
    }
    meta_path = MODELS_DIR / f"{model_id}.json"
    save_json(meta, meta_path.relative_to(PROJECT_ROOT))
    print(f"Wrote metadata to {meta_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
