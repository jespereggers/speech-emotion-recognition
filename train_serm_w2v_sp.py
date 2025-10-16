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
    print("\n=== STEP 1: Precomputing wav2vec2 embeddings ===\n")
    run_command([
        "python3", "-m", "torch_routes.precompute_w2v",
        "--labels_csv", "internal_data/labels.csv",
        "--cache_dir", "internal_data/w2v_cache",
        "--target_frames", "320",
        "--workers", "4",
        "--w2v_last_n", "4",
    ])

    print("\n=== STEP 2: Training CNN head on precomputed embeddings ===\n")
    run_command([
        "python3", "-m", "torch_routes.train_w2v_fast",
        "--labels_csv", "internal_data/labels.csv",
        "--cache_dir", "internal_data/w2v_cache",
        "--model_out", "torch_routes/models/w2v_cnn_fast.pth",
        "--epochs", "25",
        "--batch_size", "32",
        "--target_frames", "320",
    ])

    print("\nTERM-C2 training completed successfully!")


if __name__ == "__main__":
    main()
