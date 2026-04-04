import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf
import torch
import torchaudio

from encoders.common import EMB_ROOT, ensure_embedding_dir, load_index, resolve_path


class HubertEncoder:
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
    ensure_embedding_dir(cfg_dir, template_name=cfg_dir.name)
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


def create_file_outputs(
    wav_path: str | Path,
    cfg: Dict[str, Any],
    out_dir: Path,
    *,
    base_id: Optional[str] = None,
    label: str = "",
    dataset: str = "",
    origin: str = "",
    skip_existing: bool = False,
    encoder: Optional[HubertEncoder] = None,
) -> tuple[List[Path], int]:
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    last_n = int(cfg["last_n"])
    trim_s = cfg.get("trim_seconds", None)
    do_segment = bool(cfg.get("segmentate", False))
    seg_s = cfg.get("segment_seconds", None)
    hop_s = cfg.get("segment_hop_seconds", None)

    if encoder is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = HubertEncoder(device=device, last_n=last_n)
    target_sr = int(cfg.get("sample_rate", encoder.sample_rate))
    sample_id = str(base_id or wav_path.stem)

    wav = to_mono_resampled(str(wav_path), target_sr)
    wav = trim_audio(wav, target_sr, trim_s)
    min_samples = 400
    if wav.numel() < min_samples:
        pad = torch.zeros(min_samples - wav.numel(), dtype=wav.dtype)
        wav = torch.cat([wav, pad], dim=0)

    segments = segment_audio(wav, target_sr, seg_s if do_segment else None, hop_s if do_segment else None)
    out_paths: List[Path] = []
    written_count = 0

    for i, seg in enumerate(segments):
        seg_id = f"{sample_id}_seg{i}" if len(segments) > 1 else sample_id
        out_path = out_dir / cache_name(seg_id, last_n)
        out_paths.append(out_path)
        if skip_existing and out_path.exists():
            continue

        with torch.no_grad():
            emb = encoder.extract(seg)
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
        written_count += 1

    return out_paths, written_count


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

    total_written = 0
    total_skipped = 0
    total_missing = 0
    total_rows = len(df)
    print(f"[INFO] Creating HuBERT embeddings -> {out_dir}")
    print(
        f"[INFO] Config: sample_rate={target_sr}, last_n={last_n}, trim={trim_s}, "
        f"segmentate={do_segment}, segment_seconds={seg_s}, segment_hop_seconds={hop_s}"
    )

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
        out_paths, written_count = create_file_outputs(
            wav_path,
            cfg,
            out_dir,
            base_id=str(base_id),
            label=label,
            dataset=dataset,
            origin=origin,
            skip_existing=True,
            encoder=encoder,
        )
        total_written += written_count
        total_skipped += len(out_paths) - written_count

        if (idx + 1) % 25 == 0 or (idx + 1) == total_rows:
            print(
                f"[PROGRESS] {idx + 1}/{total_rows} files processed "
                f"(written={total_written}, skipped_existing={total_skipped})"
            )

    print(
        f"[DONE] Saved {total_written} new HuBERT embeddings to {out_dir} "
        f"(skipped_existing={total_skipped}, missing_audio={total_missing})"
    )


def create_embeddings_for_folder(folder: str) -> None:
    create_embeddings(EMB_ROOT / folder)


def create_single_file(
    folder: str,
    wav_path: str,
    out_dir: str | Path | None = None,
    *,
    base_id: Optional[str] = None,
    skip_existing: bool = False,
) -> List[Path]:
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
    p = argparse.ArgumentParser(description="Create HuBERT embeddings for SER.")
    p.add_argument("folder", help="Subfolder under internal_data/embeddings containing config.json (e.g., hbr_default)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    create_embeddings_for_folder(args.folder)


if __name__ == "__main__":
    main()
