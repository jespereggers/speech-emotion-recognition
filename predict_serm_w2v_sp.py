# predict_serm_w2v_sp.py
import os
import sys
import torch
import torchaudio
from pathlib import Path

# allow imports from project root
sys.path.append(str(Path(__file__).resolve().parent))

from config import LABELS
from torch_routes.wav2vec_encoder import Wav2VecEncoder
from torch_routes.models_w2v import W2VTemporalCNNMasked  # masked mean+std pooling

project_path = os.path.abspath(__file__).split("/predict_serm_w2v_sp.py")[0]

def _load_audio(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav.squeeze(0), sr, target_sr).unsqueeze(0)
    wav = wav.squeeze(0).contiguous()
    # light sanity: remove DC + clamp
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav

def predict_one(wav_path: str,
                model_path: str = "/models/serm_w2v_sp.pth",
                last_n: int = 4,
                device: str = "auto") -> dict:
    # device resolve
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # load checkpoint (saved by SP training)
    checkpoint = torch.load(model_path, map_location="cpu")
    le_classes = checkpoint.get("le_classes", None)  # list or None

    n_classes = len(le_classes) if le_classes is not None else len(LABELS)
    model = W2VTemporalCNNMasked(in_channels=768, hidden=256, n_classes=n_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # wav2vec encoder (same last_n as training)
    encoder = Wav2VecEncoder(device=device, last_n=last_n)

    # audio -> embeddings [C, T]
    wav = _load_audio(wav_path, encoder.sample_rate).to(device)
    # ensure not too short for wav2vec initial convs
    MIN_SAMPLES = 400
    if wav.numel() < MIN_SAMPLES:
        pad = torch.zeros(MIN_SAMPLES - wav.numel(), dtype=wav.dtype, device=wav.device)
        wav = torch.cat([wav, pad], dim=0)

    with torch.no_grad():
        emb = encoder.extract(wav)        # [C, T] on device
        X = emb.unsqueeze(0)              # [1, C, T]
        mask = torch.ones(1, 1, emb.shape[1], device=emb.device)  # all frames valid
        logits = model(X, mask)           # [1, n_classes]
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    # preferred label order from checkpoint; else global LABELS
    model_labels = list(le_classes) if le_classes is not None else list(LABELS)

    # build project-wide dict with zeros for missing labels
    out = {lbl: 0.0 for lbl in LABELS}
    for lbl, p in zip(model_labels, probs):
        if lbl in out:
            out[lbl] = float(p)

    # renormalize to sum=1 (in case LABELS excludes something)
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] = out[k] / s

    return out

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 predict_serm_w2v_sp.py <path/to/audio.wav>")
        sys.exit(1)

    wav_path = sys.argv[1]
    if not os.path.exists(wav_path):
        print(f"File not found: {wav_path}")
        sys.exit(1)

    model_path = project_path + "/models/serm_w2v_sp.pth"
    result = predict_one(wav_path, model_path=model_path, last_n=4, device="auto")

    # print ONLY the dict (consistent with other predictors)
    print(result)

if __name__ == "__main__":
    main()
