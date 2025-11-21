import sys
import json
import os
from pathlib import Path

import math
import torch
import torchaudio

# avoid numba cache issues in restricted environments
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.home() / ".cache" / "numba"))

from torch_routes.models_spec import SpecCNNGAP


def load_default_labels() -> list[str]:
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def _load_audio(path: str, target_sr: int) -> torch.Tensor:
    y, sr = torchaudio.load(path)
    if y.dim() == 2 and y.size(0) > 1:
        y = y.mean(dim=0, keepdim=True)
    if sr != target_sr:
        y = torchaudio.functional.resample(y, sr, target_sr)
    wav = y.squeeze(0).contiguous()
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav


def _target_width(sr: int, segment_seconds: float, n_fft: int, hop_length: int) -> int:
    samples = max(1, int(sr * segment_seconds))
    if samples <= n_fft:
        return 1
    return 1 + math.floor((samples - n_fft) / hop_length)


def _mel_spec(
    wav: torch.Tensor,
    sr: int,
    n_mels: int,
    n_fft: int,
    hop_length: int,
    normalize: bool,
    target_w: int,
    pad_mode: str,
) -> torch.Tensor:
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0
    )(wav.unsqueeze(0))  # [1, H, W]
    mel = mel + 1e-10  # avoid log(0)
    ref = mel.max()
    mel_db = 10.0 * torch.log10(mel / ref)
    mel_db = mel_db.squeeze(0)  # [H, W]
    if mel_db.shape[1] > target_w:
        mel_db = mel_db[:, :target_w]
    elif mel_db.shape[1] < target_w:
        fill_val = mel_db.min() if pad_mode == "min_fill" else 0.0
        pad = torch.full((mel_db.shape[0], target_w - mel_db.shape[1]), fill_val, device=mel_db.device)
        mel_db = torch.cat([mel_db, pad], dim=1)

    if normalize:
        m_min, m_max = mel_db.min(), mel_db.max()
        if (m_max - m_min) > 0:
            mel_db = (mel_db - m_min) / (m_max - m_min)
    return mel_db


def run(model_id: str, wav_path: str, device: str = "auto") -> dict:
    model_dir = Path("models") / model_id
    model_path = model_dir / "model.pth"
    if not model_path.exists():
        # fallback to legacy flat layout
        model_path = Path("models") / f"{model_id}.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found for id {model_id}")

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    checkpoint = torch.load(model_path, map_location="cpu")
    label_names = checkpoint.get("label_names", load_default_labels())
    n_classes = len(label_names)

    model = SpecCNNGAP(n_classes=n_classes, hidden=128, mlp_hidden=128, dropout=0.35).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    encoder_cfg = checkpoint.get("encoder_config", {})
    sr = int(encoder_cfg.get("sample_rate", 16000))
    n_fft = int(encoder_cfg.get("n_fft", 400))
    hop_length = int(encoder_cfg.get("hop_length", 160))
    n_mels = int(encoder_cfg.get("n_mels", 64))
    seg_sec = float(encoder_cfg.get("segment_seconds", 3.0))
    pad_mode = str(encoder_cfg.get("pad_mode", "min_fill"))
    normalize = bool(encoder_cfg.get("normalize_per_spec", False))

    target_w = _target_width(sr, seg_sec, n_fft, hop_length)

    wav = _load_audio(wav_path, sr).to(device)
    spec = _mel_spec(
        wav,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        normalize=normalize,
        target_w=target_w,
        pad_mode=pad_mode,
    )  # [H, W]
    tensor = spec.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    out = {lbl: 0.0 for lbl in load_default_labels()}
    for lbl, p in zip(label_names, probs):
        out[lbl] = float(p)
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] /= s
    return out


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict_spc_cnn_gap.py <model_id> <path/to/audio.wav>")
        sys.exit(1)
    model_id = sys.argv[1]
    wav_path = sys.argv[2]
    if not Path(wav_path).exists():
        print(f"File not found: {wav_path}")
        sys.exit(1)
    result = run(model_id, wav_path)
    print(result)


if __name__ == "__main__":
    main()
