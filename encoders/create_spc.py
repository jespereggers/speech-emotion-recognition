import argparse
import json
from pathlib import Path
from typing import Any, Dict

import librosa
import numpy as np
import soundfile as sf
import torch

from encoders.common import EMB_ROOT, ensure_embedding_dir, load_index, resolve_path


def load_config(cfg_dir: Path) -> Dict[str, Any]:
    ensure_embedding_dir(cfg_dir, template_name=cfg_dir.name)
    cfg_path = cfg_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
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
    cfg.setdefault("augment", {})
    return cfg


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
    spec = librosa.feature.melspectrogram(
        y=seg,
        sr=sr,
        n_fft=int(cfg["n_fft"]),
        hop_length=int(cfg["hop_length"]),
        n_mels=int(cfg["n_mels"]),
        power=float(cfg["power"]),
    )
    ref = np.max if str(cfg.get("ref", "max")).lower() == "max" else cfg.get("ref", 1.0)
    spec_db = librosa.power_to_db(spec, ref=ref).astype(np.float32)
    if cfg.get("normalize_per_spec", True):
        s_min, s_max = float(spec_db.min()), float(spec_db.max())
        if s_max > s_min:
            spec_db = (spec_db - s_min) / (s_max - s_min)
    return spec_db


def pad_width(spec: np.ndarray, target_w: int, pad_mode: str) -> np.ndarray:
    if spec.shape[1] == target_w:
        return spec
    if spec.shape[1] > target_w:
        return spec[:, :target_w]
    fill_val = spec.min() if pad_mode == "min_fill" else 0.0
    pad = np.full((spec.shape[0], target_w - spec.shape[1]), fill_value=fill_val, dtype=spec.dtype)
    return np.concatenate([spec, pad], axis=1)


def create_file_outputs(
    wav_path: str | Path,
    cfg: Dict[str, Any],
    out_dir: Path,
    *,
    base_id: str | None = None,
    label: str = "",
    dataset: str = "",
    origin: str = "",
    skip_existing: bool = False,
) -> tuple[list[Path], int]:
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target_sr = int(cfg["sample_rate"])
    seg_s = float(cfg["segment_seconds"])
    hop_s = float(cfg.get("segment_hop_seconds", seg_s))
    sample_id = str(base_id or wav_path.stem)

    wav = to_mono_resampled(str(wav_path), target_sr)
    segments = segment_audio(wav, target_sr, seg_s, hop_s)
    out_paths: list[Path] = []
    written_count = 0
    target_w = None

    for i, seg in enumerate(segments):
        seg_id = f"{sample_id}_seg{i}" if len(segments) > 1 else sample_id
        out_path = out_dir / f"{seg_id}.pt"
        out_paths.append(out_path)
        if skip_existing and out_path.exists():
            continue
        spec = mel_from_segment(seg, target_sr, cfg)
        if target_w is None:
            target_w = spec.shape[1]
        spec = pad_width(spec, target_w, cfg.get("pad_mode", "min_fill"))
        tensor = torch.from_numpy(spec).unsqueeze(0)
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
        written_count += 1

    return out_paths, written_count


def create_embeddings(out_dir: Path) -> None:
    cfg = load_config(out_dir)
    df = load_index()
    out_dir.mkdir(parents=True, exist_ok=True)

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
        _, written_count = create_file_outputs(
            wav_path,
            cfg,
            out_dir,
            base_id=str(base_id),
            label=label,
            dataset=dataset,
            origin=origin,
            skip_existing=True,
        )
        total_written += written_count

    print(f"Saved {total_written} new spectrogram tensors to {out_dir} (missing_audio={total_missing})")


def create_embeddings_for_folder(folder: str) -> None:
    create_embeddings(EMB_ROOT / folder)


def create_single_file(
    folder: str,
    wav_path: str,
    out_dir: str | Path | None = None,
    *,
    base_id: str | None = None,
    skip_existing: bool = False,
) -> list[Path]:
    cfg_dir = EMB_ROOT / folder
    cfg = load_config(cfg_dir)
    target_dir = Path(out_dir) if out_dir is not None else cfg_dir
    out_paths, _ = create_file_outputs(
        wav_path,
        cfg,
        target_dir,
        base_id=base_id,
        skip_existing=skip_existing,
    )
    return out_paths


def parse_args():
    p = argparse.ArgumentParser(description="Create log-mel spectrogram embeddings for SER.")
    p.add_argument("folder", help="Subfolder under internal_data/embeddings containing config.json (e.g., spc_default)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    create_embeddings_for_folder(args.folder)


if __name__ == "__main__":
    main()
