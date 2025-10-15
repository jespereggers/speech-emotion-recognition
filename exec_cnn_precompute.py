import os
import sys
import time
import argparse
import subprocess


def project_root() -> str:
    return os.path.abspath(__file__).split("/exec_cnn_precompute.py")[0]


def ensure_labels(labels_csv: str) -> None:
    if os.path.isfile(labels_csv) and os.path.getsize(labels_csv) > 0:
        print(f"Found labels: {labels_csv}")
        return
    print("labels.csv not found. Running auto_labeling.py ...")
    cmd = [sys.executable, os.path.join(project_root(), "auto_labeling.py")]
    result = subprocess.run(cmd, cwd=project_root())
    if result.returncode != 0:
        raise RuntimeError("auto_labeling.py failed. Please ensure training datasets are present under ./training/")
    if not os.path.isfile(labels_csv) or os.path.getsize(labels_csv) == 0:
        raise RuntimeError("labels.csv is missing or empty after auto labeling.")


def run_precompute(labels_csv: str, cache_dir: str, target_frames: int, workers: int, w2v_last_n: int) -> None:
    from torch_routes import precompute_w2v as pc
    print(f"Precomputing wav2vec2 embeddings -> {cache_dir} (workers={workers}, frames={target_frames}, last_n={w2v_last_n})")
    t0 = time.time()
    try:
        pc.main(labels_csv=labels_csv, cache_dir=cache_dir, target_frames=target_frames, workers=workers, w2v_last_n=w2v_last_n)
    except Exception as e:
        # Fallback to single-process if multiprocessing has issues on the host
        print(f"Precompute with workers={workers} failed: {e}. Falling back to workers=0.")
        pc.main(labels_csv=labels_csv, cache_dir=cache_dir, target_frames=target_frames, workers=0, w2v_last_n=w2v_last_n)
    dt = time.time() - t0
    print(f"Precompute done in {dt/60:.1f} min")


def run_train_fast(labels_csv: str, cache_dir: str, model_out: str, epochs: int, batch_size: int, lr: float, target_frames: int, num_workers: int) -> None:
    from torch_routes import train_w2v_fast as trainer
    print(f"Training fast CNN -> {model_out} (epochs={epochs}, bs={batch_size})")
    t0 = time.time()
    trainer.main(labels_csv=labels_csv,
                 cache_dir=cache_dir,
                 model_out=model_out,
                 epochs=epochs,
                 batch_size=batch_size,
                 lr=lr,
                 target_frames=target_frames,
                 num_workers=num_workers)
    dt = time.time() - t0
    print(f"Training done in {dt/60:.1f} min")


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end driver for Route C-fast (precompute + train)")
    pr = project_root()
    parser.add_argument("--labels_csv", default=os.path.join(pr, "internal_data/labels.csv"))
    parser.add_argument("--cache_dir", default=os.path.join(pr, "internal_data/w2v_cache"))
    parser.add_argument("--model_out", default=os.path.join(pr, "torch_routes/models/w2v_cnn_fast.pth"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target_frames", type=int, default=320)
    parser.add_argument("--precompute_workers", type=int, default=min(2, os.cpu_count() or 2))
    parser.add_argument("--w2v_last_n", type=int, default=4)
    parser.add_argument("--train_workers", type=int, default=min(4, os.cpu_count() or 2))
    return parser.parse_args()


def main():
    args = parse_args()
    pr = project_root()

    # Ensure output dirs exist
    os.makedirs(os.path.join(pr, "internal_data"), exist_ok=True)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    print("Route C-fast: start")
    ensure_labels(args.labels_csv)
    run_precompute(args.labels_csv, args.cache_dir, target_frames=args.target_frames, workers=args.precompute_workers, w2v_last_n=args.w2v_last_n)
    run_train_fast(args.labels_csv, args.cache_dir, args.model_out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, target_frames=args.target_frames, num_workers=args.train_workers)

    print("All done.")
    print(f"Model: {args.model_out}")
    print(f"Label encoder: {args.model_out}.label_encoder.joblib")


if __name__ == "__main__":
    main()
