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
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()

    model_id = args.model_id
    metrics_out = args.metrics_out
    model_out = f"models/{model_id}.pth" if model_id else "models/serm_w2v_aap.pth"

    print("\n=== STEP 1: Precompute wav2vec2 embeddings (var-length) ===\n")
    run([
        "python3", "-m", "torch_routes.precompute_w2v",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir", "internal_data/w2v_cache",
        "--workers", "4", "--w2v_last_n", "4"
    ])

    print(f"\n=== STEP 2: Train CNN head with masked avg pooling (out → {model_out}) ===\n")
    cmd = [
        "python3", "-m", "torch_routes.train_w2v_aap",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir", "internal_data/w2v_cache",
        "--model_out", model_out,
        "--epochs", "25", "--batch_size", "32", "--last_n", "4"
    ]
    if metrics_out:
        cmd.extend(["--metrics_out", metrics_out])
    run(cmd)

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
