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
    parser.add_argument("--specs-dir", required=True)
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--num-workers", default="0")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    model_out = args.model_out or f"models/{args.model_id}.pth"

    cmd = [
        "python3", "-m", "torch_routes.train_spc_resnet_lstm_gaps",
        "--specs_dir", args.specs_dir,
        "--model_out", model_out,
        "--num_workers", args.num_workers,
    ]
    if args.metrics_out:
        cmd.extend(["--metrics_out", args.metrics_out])
    if args.no_pretrained:
        cmd.append("--no_pretrained")

    print(f\"\n=== Training spc_resnet_lstm_gaps (specs: {args.specs_dir}, pretrained={not args.no_pretrained}) → {model_out} ===\n\")
    run(cmd)
    print(\"\\nTraining completed successfully!\")


if __name__ == \"__main__\":
    main()

