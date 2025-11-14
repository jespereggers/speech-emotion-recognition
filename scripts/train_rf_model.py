import argparse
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
    args = parser.parse_args()

    model_id = args.model_id
    out_model = f"models/{model_id}.joblib" if model_id else "models/rf_model.joblib"

    print(f"\n=== STEP: Training OpenSMILE → Default Classifier (out → {out_model}) ===\n")
    run([
        "python3",
        "scikit_routes/train_default.py",
        "--out_model",
        out_model,
    ])

    print("\nOpenSMILE training completed successfully!\n")


if __name__ == "__main__":
    main()
