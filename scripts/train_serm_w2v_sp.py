import argparse
import subprocess
import sys

def run_command(command: list[str]):
    process = subprocess.Popen(
        command,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    process.communicate()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()

    model_id = args.model_id
    metrics_out = args.metrics_out
    model_out = f"models/{model_id}.pth" if model_id else "models/serm_w2v_sp.pth"

    print("\n=== STEP 1: Precomputing wav2vec2 embeddings ===\n")
    run_command([
        "python3", "-m", "torch_routes.precompute_w2v",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir", "internal_data/w2v_cache",
        "--workers", "4",
        "--w2v_last_n", "4",
    ])

    cmd = [
        "python3", "-m", "torch_routes.train_w2v_sp",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir", "internal_data/w2v_cache",
        "--model_out", model_out,
        "--epochs", "25",
        "--batch_size", "32",
    ]
    if metrics_out:
        cmd.extend(["--metrics_out", metrics_out])

    print(f"\n=== STEP 2: Training CNN head on precomputed embeddings (out → {model_out}) ===\n")
    run_command(cmd)

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
