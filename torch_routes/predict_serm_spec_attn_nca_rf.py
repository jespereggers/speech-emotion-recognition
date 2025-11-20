import os
import sys
import joblib
import torch
import torchaudio
import numpy as np
import librosa
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from config import LABELS
from torch_routes.models_spec import SpecResnetAttn

project_path = __file__.rsplit("/",1)[0]


def _load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav.squeeze(0), sr, target_sr).unsqueeze(0)
    wav = wav.squeeze(0).contiguous()
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav.cpu().numpy()


def _mel_spec(y: np.ndarray, sr: int = 16000, n_mels: int = 64, n_fft: int = 400, hop_length: int = 160, target_W: int = 64) -> torch.Tensor:
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0)
    S_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)  # [H,W]
    if S_db.shape[1] < target_W:
        pad = np.full((S_db.shape[0], target_W - S_db.shape[1]), fill_value=S_db.min(), dtype=S_db.dtype)
        S_db = np.concatenate([S_db, pad], axis=1)
    elif S_db.shape[1] > target_W:
        S_db = S_db[:, :target_W]
    S_min, S_max = float(S_db.min()), float(S_db.max())
    if S_max > S_min:
        S_db = (S_db - S_min) / (S_max - S_min)
    return torch.from_numpy(S_db).unsqueeze(0)  # [1,H,W]


def run(wav_path: str, device: str = "auto", attn_hidden: int = 128) -> dict:
    # Paths
    attn_ckpt = project_path + "/models/serm_spec_attn.pth"
    rnca_path = project_path + "/models/serm_spec_attn_nca_rf.joblib"
    wav_path = project_path + wav_path

    # device resolve
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # load attention trunk
    checkpoint = torch.load(attn_ckpt, map_location="cpu")
    le_classes = checkpoint.get("le_classes", checkpoint.get("label_names", None))
    n_classes = len(le_classes) if le_classes is not None else len(LABELS)
    model = SpecResnetAttn(n_classes=n_classes, attn_hidden=attn_hidden, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # load NCA+RF head
    meta = joblib.load(rnca_path)
    nca = meta['nca']
    clf = meta['model']
    head_labels = meta.get('label_names', list(LABELS))

    # audio -> spectrogram [1,H,W]
    y = _load_audio(wav_path, 16000)
    S = _mel_spec(y, sr=16000, n_mels=64, n_fft=400, hop_length=160, target_W=64).unsqueeze(0).to(device)  # [1,1,H,W]

    with torch.no_grad():
        z = model.pooled_forward(S)      # [1, C]
        z_np = z.cpu().numpy()
        z_nca = nca.transform(z_np)
        probs = clf.predict_proba(z_nca)[0]

    out = {lbl: 0.0 for lbl in LABELS}
    for idx, lbl in enumerate(head_labels):
        if idx < len(probs) and lbl in out:
            out[lbl] = float(probs[idx])
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] /= s
    return out


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python3 predict_serm_spec_attn_nca_rf.py <path/to/audio.wav>")
        sys.exit(1)
    wav_path = sys.argv[1]
    if not os.path.exists(wav_path):
        print(f"File not found: {wav_path}")
        sys.exit(1)
    print(run(wav_path))
