import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import os
import pandas as pd
import soundfile as sf
import torch
import torchaudio

PROJECT_ROOT = Path(__file__).resolve().parent
EMB_ROOT = PROJECT_ROOT / "internal_data" / "embeddings"
DEFAULT_CFG_ROOT = PROJECT_ROOT / "config" / "embeddings"
INDEX_CSV = PROJECT_ROOT / "internal_data" / "index.csv"


class HubertEncoder:
    """
    Wrapper around torchaudio HUBERT_BASE to mirror the wav2vec interface.
    """
    def __init__(self, device=None, last_n: int = 4):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bundle = torchaudio.pipelines.HUBERT_BASE
        self.model = self.bundle.get_model().to(self.device)
        self.model.eval()
        self.sample_rate = self.bundle.sample_rate
        self.last_n = max(1, int(last_n))

    @torch.no_grad()
    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        feats, _ = self.model.extract_features(waveform)
        if self.last_n <= 1:
            layer = feats[-1]
        else:
            stack = torch.stack(feats[-self.last_n:], dim=0)
            layer = stack.mean(dim=0)
        return layer.squeeze(0).transpose(0, 1).cpu()


def load_config(cfg_dir: Path) -> Dict[str, Any]:
    ensure_embedding_dir(cfg_dir)
    cfg_path = cfg_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg.setdefault("sample_rate", 16000)
    cfg.setdefault("last_n", 4)
    cfg.setdefault("trim_seconds", None)
    cfg.setdefault("segmentate", False)
    cfg.setdefault("segment_seconds", None)
    cfg.setdefault("segment_hop_seconds", None)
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


def to_mono_resampled(path: str, target_sr: int) -> torch.Tensor:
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


def trim_audio(wav: torch.Tensor, sr: int, trim_s: Optional[float]) -> torch.Tensor:
    if trim_s is None:
        return wav
    max_len = int(sr * trim_s)
    if wav.numel() <= max_len:
        return wav
    return wav[:max_len]


def segment_audio(wav: torch.Tensor, sr: int, seg_s: Optional[float], hop_s: Optional[float]) -> List[torch.Tensor]:
    if not seg_s or seg_s <= 0:
        return [wav]
    hop = hop_s if hop_s and hop_s > 0 else seg_s
    seg_len = max(1, int(sr * seg_s))
    hop_len = max(1, int(sr * hop))
    segments: List[torch.Tensor] = []
    if wav.numel() == 0:
        wav = torch.zeros(seg_len)
    for start in range(0, max(wav.numel() - seg_len + 1, 1), hop_len):
        end = start + seg_len
        chunk = wav[start:end]
        if chunk.numel() < seg_len:
            pad = torch.zeros(seg_len - chunk.numel(), dtype=chunk.dtype)
            chunk = torch.cat([chunk, pad], dim=0)
        segments.append(chunk)
    if not segments:
        segments.append(torch.zeros(seg_len))
    return segments


def cache_name(seg_id: str, last_n: int) -> str:
    return f"{seg_id}_ln{last_n}.pt"


def create_embeddings(out_dir: Path) -> None:
    cfg = load_config(out_dir)
    df = load_index()
    out_dir.mkdir(parents=True, exist_ok=True)

    last_n = int(cfg["last_n"])
    trim_s = cfg.get("trim_seconds", None)
    do_segment = bool(cfg.get("segmentate", False))
    seg_s = cfg.get("segment_seconds", None)
    hop_s = cfg.get("segment_hop_seconds", None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = HubertEncoder(device=device, last_n=last_n)
    target_sr = int(cfg.get("sample_rate", encoder.sample_rate))
    MIN_SAMPLES = 400

    total_written = 0
    total_skipped = 0
    total_missing = 0
    total_rows = len(df)
    print(f"[INFO] Creating HuBERT embeddings → {out_dir}")
    print(f"[INFO] Config: sample_rate={target_sr}, last_n={last_n}, trim={trim_s}, segmentate={do_segment}, "
          f"segment_seconds={seg_s}, segment_hop_seconds={hop_s}")

    for idx, row in df.iterrows():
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
        wav = trim_audio(wav, target_sr, trim_s)
        if wav.numel() < MIN_SAMPLES:
            pad = torch.zeros(MIN_SAMPLES - wav.numel(), dtype=wav.dtype)
            wav = torch.cat([wav, pad], dim=0)

        segments = segment_audio(wav, target_sr, seg_s if do_segment else None, hop_s if do_segment else None)

        for i, seg in enumerate(segments):
            seg_id = f"{base_id}_seg{i}" if len(segments) > 1 else str(base_id)
            out_path = out_dir / cache_name(seg_id, last_n)
            if out_path.exists():
                total_skipped += 1
                continue

            with torch.no_grad():
                emb = encoder.extract(seg)  # [C, T]
            torch.save(
                {
                    "emb": emb.cpu(),
                    "T": emb.shape[1],
                    "label": label,
                    "dataset": dataset,
                    "origin": origin,
                    "id": seg_id,
                },
                out_path,
            )
            total_written += 1

        if (idx + 1) % 25 == 0 or (idx + 1) == total_rows:
            print(f"[PROGRESS] {idx + 1}/{total_rows} files processed "
                  f"(written={total_written}, skipped_existing={total_skipped})")

    print(f"[DONE] Saved {total_written} new HuBERT embeddings to {out_dir} "
          f"(skipped_existing={total_skipped}, missing_audio={total_missing})")


def parse_args():
    p = argparse.ArgumentParser(description="Create HuBERT embeddings for SER.")
    p.add_argument("folder", help="Subfolder under internal_data/embeddings containing config.json (e.g., hbr_default)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target_dir = EMB_ROOT / args.folder
    create_embeddings(target_dir)
