import argparse
import json
import os
import subprocess
import sys


def run(cmd: list[str]):
    p = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    p.communicate()
    if p.returncode != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()

    model_id = args.model_id
    metrics_out = args.metrics_out
    out_model = f"models/{model_id}.joblib" if model_id else "models/rf_model.joblib"

    print(f"\n=== STEP: Training OpenSMILE → Default Classifier (out → {out_model}) ===\n")
    run([
        "python3",
        "scikit_routes/train_default.py",
        "--out_model",
        out_model,
    ])

    if metrics_out:
        os.makedirs(os.path.dirname(metrics_out), exist_ok=True)
        with open(metrics_out, "w", encoding="utf-8") as f:
            json.dump({"note": "Metrics not available for this classical route."}, f, indent=2)

    print("\nOpenSMILE training completed successfully!\n")


if __name__ == "__main__":
    main()
