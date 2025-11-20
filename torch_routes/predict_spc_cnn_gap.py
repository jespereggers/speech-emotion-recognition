import sys
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio
import librosa

from torch_routes.models_spec import SpecCNNGAP


def load_default_labels() -> list[str]:
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def _load_audio(path: str, target_sr: int) -> np.ndarray:
    y, sr = torchaudio.load(path)
    if y.dim() == 2 and y.size(0) > 1:
        y = y.mean(dim=0, keepdim=True)
    wav = y.squeeze(0).contiguous().numpy()
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr, res_type="kaiser_best")
    if wav.size > 0:
        wav = wav - wav.mean()
        wav = np.clip(wav, -1.0, 1.0)
    return wav.astype(np.float32)


def _mel_spec(wav: np.ndarray, sr: int, n_mels: int = 64, n_fft: int = 400, hop_length: int = 160) -> np.ndarray:
    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0)
    S_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)
    # per-spec min-max normalize to 0..1
    s_min, s_max = float(S_db.min()), float(S_db.max())
    if s_max > s_min:
        S_db = (S_db - s_min) / (s_max - s_min)
    return S_db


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

    sr = 16000
    wav = _load_audio(wav_path, sr)
    spec = _mel_spec(wav, sr=sr)  # [H, W]
    tensor = torch.from_numpy(spec).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,H,W]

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
