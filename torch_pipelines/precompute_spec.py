import os
import argparse
import math
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
import torch

PROJECT_ROOT = os.path.abspath(__file__).split("/torch_pipelines")[0]


def resolve_path(p: str) -> str:
    if os.path.isabs(p):
        return p if os.path.exists(p) else os.path.join(PROJECT_ROOT, p.lstrip('/'))
    return os.path.join(PROJECT_ROOT, p)


def mel_spec(y: np.ndarray, sr: int, n_mels: int = 64, n_fft: int = 400, hop_length: int = 160) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db.astype(np.float32)


def _cache_name(wav_path: str, cache_dir: str) -> str:
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    return os.path.join(cache_dir, f"{stem}.pt")


def precompute_spec(labels_csv: str, cache_dir: str, n_mels: int = 64, n_fft: int = 400, hop_length: int = 160):
    os.makedirs(cache_dir, exist_ok=True)
    df = pd.read_csv(labels_csv)
    if "filepath" not in df.columns:
        df = df.rename(columns={df.columns[0]: "filepath"})
    files = [resolve_path(p) for p in df["filepath"].tolist()]

    # Expected fixed size for 655ms/16kHz with n_fft=400, hop=160 -> W ~ 64
    target_W = 64
    target_H = n_mels

    todo = 0
    for f in files:
        outp = _cache_name(f, cache_dir)
        if not os.path.exists(outp):
            todo += 1
    if todo == 0:
        print(f"All {len(files)} spectrograms already cached in {cache_dir}")
        return

    for i, f in enumerate(files, start=1):
        outp = _cache_name(f, cache_dir)
        if os.path.exists(outp):
            continue
        try:
            y, sr = sf.read(f, dtype="float32", always_2d=False)
            if y.ndim == 2:
                y = y.mean(axis=1)
            if sr != 16000:
                # librosa resample
                y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="kaiser_best")
                sr = 16000
            if y.size > 0:
                y = y - y.mean()
                y = np.clip(y, -1.0, 1.0)
            S = mel_spec(y, sr=sr, n_mels=target_H, n_fft=n_fft, hop_length=hop_length)  # [H, W]
            # pad/truncate to target_W
            if S.shape[1] < target_W:
                pad = np.full((S.shape[0], target_W - S.shape[1]), fill_value=S.min(), dtype=S.dtype)
                S = np.concatenate([S, pad], axis=1)
            elif S.shape[1] > target_W:
                S = S[:, :target_W]

            # normalize per-spec to 0..1
            S_min, S_max = float(S.min()), float(S.max())
            if S_max > S_min:
                S = (S - S_min) / (S_max - S_min)

            T = torch.from_numpy(S).unsqueeze(0)  # [1, H, W]
            torch.save({"spec": T, "H": T.shape[1], "W": T.shape[2]}, outp)
        except Exception as e:
            with open(os.path.join(cache_dir, "_failed.txt"), "a") as logf:
                logf.write(f"{f}\tFAILED\t{repr(e)}\n")
        if i % 100 == 0 or i == len(files):
            print(f"Cached {i}/{len(files)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels_csv", default=os.path.join(PROJECT_ROOT, "internal_data/manifest.csv"))
    p.add_argument("--cache_dir", default=os.path.join(PROJECT_ROOT, "internal_data/spec_cache"))
    p.add_argument("--n_mels", type=int, default=64)
    p.add_argument("--n_fft", type=int, default=400)
    p.add_argument("--hop_length", type=int, default=160)
    args = p.parse_args()
    precompute_spec(**vars(args))


if __name__ == "__main__":
    main()

