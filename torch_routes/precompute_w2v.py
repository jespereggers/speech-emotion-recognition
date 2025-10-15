import os
import argparse
import multiprocessing as mp
import pandas as pd
import torch
import torchaudio

from torch_routes.wav2vec_encoder import Wav2VecEncoder

project_path = os.path.abspath(__file__).split("/torch_routes")[0]


def _resolve_project_root():
    return os.path.abspath(__file__).split("/torch_routes")[0]


def _load_audio(path: str, target_sr: int):
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2 and wav.size(0) > 1:
        # convert to mono
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0)


def _process_one(args):
    filepath, cache_dir, target_frames, last_n = args
    try:
        try:
            encoder = _ENCODER_SINGLETON
        except NameError:
            # Per-process lazy init
            encoder = Wav2VecEncoder(device="cpu", last_n=last_n)
            globals()['_ENCODER_SINGLETON'] = encoder

        os.makedirs(cache_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(filepath))[0]
        out_path = os.path.join(cache_dir, stem + ".pt")
        if os.path.exists(out_path):
            return out_path

        wav = _load_audio(filepath, encoder.sample_rate)
        emb = encoder.extract(wav)

        # pad/truncate to fixed length to standardize
        if target_frames is not None:
            if emb.shape[1] < target_frames:
                pad = torch.zeros((emb.shape[0], target_frames - emb.shape[1]))
                emb = torch.cat([emb, pad], dim=1)
            elif emb.shape[1] > target_frames:
                emb = emb[:, :target_frames]

        torch.save(emb, out_path)
        return out_path
    except Exception as e:
        return f"ERROR::{filepath}::{repr(e)}"


def _resolve_path(p: str) -> str:
    # Treat leading-slash project-relative paths as relative to project root
    if os.path.isabs(p):
        return p if os.path.exists(p) else os.path.join(project_path, p.lstrip('/'))
    return os.path.join(project_path, p)


def main(labels_csv: str, cache_dir: str, target_frames: int = 320, workers: int = 4, w2v_last_n: int = 4):
    try:
        torch.set_num_threads(min(4, os.cpu_count() or 2))
    except Exception:
        pass

    df = pd.read_csv(labels_csv)
    if 'filepath' not in df.columns:
        df = df.rename(columns={df.columns[0]: 'filepath'})

    files = [ _resolve_path(p) for p in df['filepath'].tolist() ]
    os.makedirs(cache_dir, exist_ok=True)

    tasks = [(f, cache_dir, target_frames, int(w2v_last_n)) for f in files]
    total = len(tasks)

    if workers and workers > 0:
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass
        with mp.Pool(processes=workers) as pool:
            done = 0
            for r in pool.imap_unordered(_process_one, tasks, chunksize=8):
                if isinstance(r, str) and r.startswith("ERROR::"):
                    print(r)
                done += 1
                if done % 25 == 0 or done == total:
                    print(f"Precomputed {done}/{total}")
    else:
        for i, t in enumerate(tasks, 1):
            r = _process_one(t)
            if isinstance(r, str) and r.startswith("ERROR::"):
                print(r)
            if i % 25 == 0 or i == total:
                print(f"Precomputed {i}/{total}")

    print(f"Precomputed embeddings for {len(files)} files into {cache_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", default=os.path.join(_resolve_project_root(), "internal_data/labels.csv"))
    parser.add_argument("--cache_dir", default=os.path.join(_resolve_project_root(), "internal_data/w2v_cache"))
    parser.add_argument("--target_frames", type=int, default=320)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--w2v_last_n", type=int, default=4)
    args = parser.parse_args()
    main(args.labels_csv, args.cache_dir, target_frames=args.target_frames, workers=args.workers, w2v_last_n=args.w2v_last_n)
