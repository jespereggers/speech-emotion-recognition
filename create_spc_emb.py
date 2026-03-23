import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict, Any

import os
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
EMB_ROOT = PROJECT_ROOT / "internal_data" / "embeddings"
DEFAULT_CFG_ROOT = PROJECT_ROOT / "config" / "embeddings"
INDEX_CSV = PROJECT_ROOT / "internal_data" / "index.csv"


def load_config(cfg_dir: Path) -> Dict[str, Any]:
    ensure_embedding_dir(cfg_dir)
    cfg_path = cfg_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    # defaults
    cfg.setdefault("sample_rate", 16000)
    cfg.setdefault("n_fft", 400)
    cfg.setdefault("hop_length", 160)
    cfg.setdefault("n_mels", 64)
    cfg.setdefault("segment_seconds", 0.64)
    cfg.setdefault("segment_hop_seconds", cfg["segment_seconds"])
    cfg.setdefault("power", 2.0)
    cfg.setdefault("ref", "max")
    cfg.setdefault("normalize_per_spec", True)
    cfg.setdefault("pad_mode", "min_fill")
    # optional augment settings (used downstream; stored for reference)
    cfg.setdefault("augment", {})
    return cfg


def ensure_embedding_dir(cfg_dir: Path) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.json"
    if cfg_path.exists():
        return
    template_path = DEFAULT_CFG_ROOT / f"{cfg_dir.name}.json"
    if not template_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {cfg_path} and no default template exists at {template_path}"
        )
    shutil.copy2(template_path, cfg_path)


def load_index() -> pd.DataFrame:
    if not INDEX_CSV.exists():
        raise FileNotFoundError(f"Index not found: {INDEX_CSV}")
    df = pd.read_csv(INDEX_CSV)
    if "filepath" not in df.columns:
        df = df.rename(columns={df.columns[0]: "filepath"})
    return df


def resolve_path(p: str) -> Path:
    if os.path.isabs(p):
        if Path(p).exists():
            return Path(p)
        return PROJECT_ROOT / p.lstrip("/")
    return PROJECT_ROOT / p


def to_mono_resampled(path: str, target_sr: int) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="kaiser_best")
    if y.size > 0:
        y = y - y.mean()
        y = np.clip(y, -1.0, 1.0)
    return y.astype(np.float32)


def segment_audio(wav: np.ndarray, sr: int, seg_s: float, hop_s: float) -> np.ndarray:
    seg_len = max(1, int(sr * seg_s))
    hop = max(1, int(sr * hop_s))
    if wav.size == 0:
        wav = np.zeros(seg_len, dtype=np.float32)
    segments = []
    for start in range(0, max(len(wav) - seg_len + 1, 1), hop):
        end = start + seg_len
        chunk = wav[start:end]
        if len(chunk) < seg_len:
            pad = np.zeros(seg_len - len(chunk), dtype=wav.dtype)
            chunk = np.concatenate([chunk, pad], axis=0)
        segments.append(chunk)
    if not segments:
        segments.append(np.zeros(seg_len, dtype=wav.dtype))
    return np.stack(segments, axis=0)


def mel_from_segment(seg: np.ndarray, sr: int, cfg: Dict[str, Any]) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=seg,
        sr=sr,
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop_length"]),
        n_mels=int(cfg["n_mels"]),
        power=float(cfg["power"]),
    )
    ref = np.max if str(cfg.get("ref", "max")).lower() == "max" else cfg.get("ref", 1.0)
    S_db = librosa.power_to_db(S, ref=ref).astype(np.float32)
    if cfg.get("normalize_per_spec", True):
        s_min, s_max = float(S_db.min()), float(S_db.max())
        if s_max > s_min:
            S_db = (S_db - s_min) / (s_max - s_min)
    return S_db


def pad_width(S: np.ndarray, target_W: int, pad_mode: str) -> np.ndarray:
    if S.shape[1] == target_W:
        return S
    if S.shape[1] > target_W:
        return S[:, :target_W]
    fill_val = S.min() if pad_mode == "min_fill" else 0.0
    pad = np.full((S.shape[0], target_W - S.shape[1]), fill_value=fill_val, dtype=S.dtype)
    return np.concatenate([S, pad], axis=1)


def create_embeddings(out_dir: Path) -> None:
    cfg = load_config(out_dir)
    df = load_index()
    out_dir.mkdir(parents=True, exist_ok=True)

    # persist config (including defaults) back to disk for traceability
    cfg_path = out_dir / "config.json"
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    target_sr = int(cfg["sample_rate"])
    seg_s = float(cfg["segment_seconds"])
    hop_s = float(cfg.get("segment_hop_seconds", seg_s))

    total_written = 0
    total_missing = 0
    for _, row in df.iterrows():
        wav_path = resolve_path(str(row["filepath"]))
        if not wav_path.exists():
            total_missing += 1
            print(f"[WARN] Missing audio, skipping: {wav_path}")
            continue
        label = row.get("label", "")
        base_id = row.get("id") or wav_path.stem
        dataset = row.get("dataset", "")
        origin = row.get("origin", "")

        wav = to_mono_resampled(str(wav_path), target_sr)
        segments = segment_audio(wav, target_sr, seg_s, hop_s)

        mel_list = []
        target_W = None
        for seg in segments:
            spec = mel_from_segment(seg, target_sr, cfg)
            if target_W is None:
                target_W = spec.shape[1]
            spec = pad_width(spec, target_W, cfg.get("pad_mode", "min_fill"))
            mel_list.append(spec)

        for i, spec in enumerate(mel_list):
            seg_id = f"{base_id}_seg{i}" if len(mel_list) > 1 else str(base_id)
            out_path = out_dir / f"{seg_id}.pt"
            if out_path.exists():
                continue  # caching: skip existing embeddings
            tensor = torch.from_numpy(spec).unsqueeze(0)  # [1, H, W]
            torch.save(
                {
                    "spec": tensor,
                    "H": tensor.shape[1],
                    "W": tensor.shape[2],
                    "label": label,
                    "dataset": dataset,
                    "origin": origin,
                    "id": seg_id,
                },
                out_path,
            )
            total_written += 1

    print(f"Saved {total_written} new spectrogram tensors to {out_dir} (missing_audio={total_missing})")


def parse_args():
    p = argparse.ArgumentParser(description="Create log-mel spectrogram embeddings for SER.")
    p.add_argument("folder", help="Subfolder under internal_data/embeddings containing config.json (e.g., spc_default)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target_dir = EMB_ROOT / args.folder
    create_embeddings(target_dir)
