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
    final_out = f"models/{model_id}.joblib" if model_id else "models/serm_w2v_attn_nca_rf.joblib"

    # Step 1: precompute embeddings
    print("\n=== STEP 1: Precompute wav2vec2 embeddings (var-length) ===\n")
    run([
        "python3", "-m", "torch_routes.precompute_w2v",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir",  "internal_data/w2v_cache",
        "--workers",    "4",
        "--w2v_last_n", "4",
    ])

    # Step 2: train attention model (feature extractor)
    print("\n=== STEP 2: Train CNN head with attention pooling (feature extractor) ===\n")
    cmd = [
        "python3", "-m", "torch_routes.train_w2v_attn",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir",  "internal_data/w2v_cache",
        "--model_out",  "models/serm_w2v_attn.pth",
        "--epochs",     "25",
        "--batch_size", "32",
        "--last_n",     "4",
        "--attn_hidden","128",
    ]
    if metrics_out:
        cmd.extend(["--metrics_out", metrics_out])
    run(cmd)

    # Step 3: export pooled features
    print("\n=== STEP 3: Export pooled features from attention model ===\n")
    run([
        "python3", "-m", "torch_routes.export_pooled_attn",
        "--labels_csv", "internal_data/manifest.csv",
        "--cache_dir",  "internal_data/w2v_cache",
        "--model_path", "models/serm_w2v_attn.pth",
        "--out_dir",    "internal_data/pooled_attn",
    ])

    # Step 4: train NCA + RF head on pooled features
    print(f"\n=== STEP 4: Train NCA + RF head on pooled features (out → {final_out}) ===\n")
    run([
        "python3", "-m", "scikit_routes.train_attn_nca_rf",
        "--pooled_dir", "internal_data/pooled_attn",
        "--out_path",   final_out,
        "--n_components","128",
    ])

    print("\nPipeline completed successfully!\n")


if __name__ == "__main__":
    main()
