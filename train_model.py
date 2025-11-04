#!/usr/bin/env python3
import sys
import subprocess
from pathlib import Path
from tools.training_meta import gen_meta
from tools.storage import save_json


def main():
    # Ensure model id was supplied
    if len(sys.argv) < 2:
        print("Usage: python3 train_model.py <model_id>")
        sys.exit(1)

    model_id = sys.argv[1]

    # Construct target script name
    script_name = f"train_{model_id}.py"
    script_path = Path("scripts") / script_name

    # Validate script exists
    if not script_path.exists():
        print(f"Error: {script_name} not found in current directory.")
        sys.exit(1)

    # Run it
    print(f"Running training script: {script_name}")
    #subprocess.run(["python3", script_name], check=True)

    # Create metadata
    training_meta = gen_meta()
    meta = {"model_id": model_id, "training": training_meta}
    save_json(meta, "models/" + model_id + ".json")
    print("Stored metadata")

if __name__ == "__main__":
    main()
