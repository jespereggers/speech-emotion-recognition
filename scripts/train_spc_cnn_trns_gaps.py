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
    parser.add_argument("--specs-dir", required=False)
    parser.add_argument("--embeddings-dir", required=False, dest="specs_dir")
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--num-workers", default="0")
    args = parser.parse_args()

    model_out = args.model_out or f"models/{args.model_id}.pth"

    cmd = [
        "python3", "-m", "torch_routes.train_spc_cnn_trns_gaps",
        "--specs_dir", args.specs_dir,
        "--model_out", model_out,
        "--num_workers", args.num_workers,
    ]
    if args.metrics_out:
        cmd.extend(["--metrics_out", args.metrics_out])

    print(f"\n=== Training spc_cnn_trns_gaps (spectrograms: {args.specs_dir}) -> {model_out} ===\n")
    run(cmd)
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
