import os
import argparse
import math
import pandas as pd
import torch
import torchaudio
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor, as_completed

from torch_pipelines.wav2vec_encoder import Wav2VecEncoder

project_path = os.path.abspath(__file__).split("/torch_pipelines")[0]

def _resolve_project_root():
    return os.path.abspath(__file__).split("/torch_pipelines")[0]

def _resolve_path(p: str) -> str:
    if os.path.isabs(p):
        return p if os.path.exists(p) else os.path.join(project_path, p.lstrip('/'))
    return os.path.join(project_path, p)

def _load_audio_fast(path: str, target_sr: int):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    wav = torch.from_numpy(y)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav

def _cache_name(wav_path: str, cache_dir: str, last_n: int) -> str:
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    name = f"{stem}_ln{last_n}.pt"
    return os.path.join(cache_dir, name)

def precompute_w2v(labels_csv: str,
                   cache_dir: str,
                   workers: int = 4,
                   w2v_last_n: int = 4,
                   device: str = "auto"):
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

    df = pd.read_csv(labels_csv)
    if "filepath" not in df.columns:
        df = df.rename(columns={df.columns[0]: "filepath"})
    files = [_resolve_path(p) for p in df["filepath"].tolist()]
    os.makedirs(cache_dir, exist_ok=True)

    encoder = Wav2VecEncoder(device=device, last_n=int(w2v_last_n))

    tasks = [(f, _cache_name(f, cache_dir, int(w2v_last_n))) for f in files]
    tasks = [(f, o) for (f, o) in tasks if not os.path.exists(o)]
    total, todo, done = len(files), len(tasks), len(files) - len(tasks)

    if todo == 0:
        print(f"All {total} files already precomputed in {cache_dir}")
        return

    print(f"Using device: {device}")
    print(f"Precomputing {todo}/{total} (skipped {done} cached)...")

    MIN_SAMPLES = 400  # enough for wav2vec2 conv receptive field

    def _work_one(inp):
        f, out_path = inp
        try:
            wav = _load_audio_fast(f, encoder.sample_rate)
            if wav.numel() < MIN_SAMPLES:
                wav = torch.cat([wav, torch.zeros(MIN_SAMPLES - wav.numel())])
            emb = encoder.extract(wav)
            torch.save({"emb": emb.cpu(), "T": emb.shape[1]}, out_path)
            return out_path
        except Exception as e:
            with open(os.path.join(cache_dir, "_failed.txt"), "a") as logf:
                logf.write(f"{f}\tFAILED\t{repr(e)}\n")
            return f"ERROR::{f}::{repr(e)}"

    max_workers = workers if workers and workers > 0 else max(1, min(8, os.cpu_count() or 2))
    done_print = done
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_work_one, t) for t in tasks]
        try:
            for fut in as_completed(futures):
                r = fut.result()
                done_print += 1
                if isinstance(r, str) and r.startswith("ERROR::"):
                    print(r)
                if done_print % 25 == 0 or done_print == total:
                    print(f"Precomputed {done_print}/{total}")
        except KeyboardInterrupt:
            print("\nInterrupted by user — shutting down gracefully...")
            ex.shutdown(cancel_futures=True)
            raise

    print(f"✅ Precomputed embeddings for {total} files into {cache_dir}")

def main(labels_csv, cache_dir, workers=4, w2v_last_n=4, device="auto"):
    precompute_w2v(labels_csv, cache_dir, workers, w2v_last_n, device)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", default=os.path.join(_resolve_project_root(), "internal_data/manifest.csv"))
    parser.add_argument("--cache_dir", default=os.path.join(_resolve_project_root(), "internal_data/w2v_cache"))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--w2v_last_n", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    args = parser.parse_args()
    main(args.labels_csv, args.cache_dir, args.workers, args.w2v_last_n, args.device)
