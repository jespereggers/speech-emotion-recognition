import subprocess
import sys


def run(cmd: list[str]):
    p = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
    p.communicate()
    if p.returncode != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def main():
    print("\n=== STEP 1: Precompute wav2vec2 embeddings (var-length) ===\n")
    run(["python3","-m","torch_routes.precompute_w2v",
         "--labels_csv","internal_data/manifest.csv",
         "--cache_dir","internal_data/w2v_cache",
         "--workers","4","--w2v_last_n","4"])

    print("\n=== STEP 2: Train CNN head with attention pooling ===\n")
    run(["python3","-m","torch_routes.train_w2v_attn",
         "--labels_csv","internal_data/manifest.csv",
         "--cache_dir","internal_data/w2v_cache",
         "--model_out","models/serm_w2v_attn.pth",
         "--epochs","25","--batch_size","32","--last_n","4","--attn_hidden","128"])

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()

