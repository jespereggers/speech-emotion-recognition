#!/usr/bin/env python3
import subprocess
import sys
import uuid
from pathlib import Path

from tools.training_meta import gen_meta
from tools.storage import save_json

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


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
    if len(sys.argv) < 2:
        print("Usage: python3 train_model.py <model_name>")
        sys.exit(1)

    model_name = sys.argv[1]
    script_name = f"train_{model_name}.py"
    script_path = Path("scripts") / script_name

    if not script_path.exists():
        print(f"Error: {script_name} not found in scripts/.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_id = unique_model_id()

    print(f"Running training script: {script_name} (model_id={model_id})")
    subprocess.run(
        ["python3", str(script_path), "--model-id", model_id],
        check=True,
    )

    artifact_path = find_artifact(model_id)
    rel_artifact = artifact_path.relative_to(PROJECT_ROOT)
    print(f"Stored trained model at {rel_artifact}")

    training_meta = gen_meta()
    meta = {
        "model_id": model_id,
        "model_name": model_name,
        "artifact": str(rel_artifact),
        "script": str(script_path),
        "training": training_meta,
    }
    meta_path = MODELS_DIR / f"{model_id}.json"
    save_json(meta, meta_path.relative_to(PROJECT_ROOT))
    print(f"Wrote metadata to {meta_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
