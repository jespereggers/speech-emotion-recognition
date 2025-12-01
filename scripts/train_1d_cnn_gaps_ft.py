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
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--embeddings-dir", required=True)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--epochs", default=None)
    parser.add_argument("--batch-size", default=None)
    parser.add_argument("--lr", default=None)
    parser.add_argument("--num-workers", default="0")
    args = parser.parse_args()

    model_out = args.model_out or f"models/{args.model_id}.pth"

    cmd = [
        "python3", "-m", "torch_routes.train_1d_cnn_gaps_ft",
        "--embeddings_dir", args.embeddings_dir,
        "--model_out", model_out,
        "--num_workers", args.num_workers,
    ]
    if args.metrics_out:
        cmd.extend(["--metrics_out", args.metrics_out])
    if args.epochs:
        cmd.extend(["--epochs", args.epochs])
    if args.batch_size:
        cmd.extend(["--batch_size", args.batch_size])
    if args.lr:
        cmd.extend(["--lr", args.lr])

    print(f"\n=== Fine-tuning 1d_cnn_gaps_ft (waveforms) → {model_out} ===\n")
    run(cmd)
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
