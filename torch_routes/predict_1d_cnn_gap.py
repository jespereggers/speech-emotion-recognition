import sys
import json
from pathlib import Path
import torch
import torchaudio

from torch_routes.models_w2v import Temp1DCNNGAP
from torch_routes.wav2vec_encoder import Wav2VecEncoder


def _load_audio(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav.squeeze(0), sr, target_sr).unsqueeze(0)
    wav = wav.squeeze(0).contiguous()
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav


def load_default_labels() -> list[str]:
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    # fallback
    return []


def run(model_id: str, wav_path: str, last_n: int = 4, device: str = "auto") -> dict:
    model_dir = Path("models") / model_id
    candidate_paths = [
        model_dir / "model.pth",
        Path("models") / f"{model_id}.pth",
    ]
    model_path = next((p for p in candidate_paths if p.exists()), None)
    if model_path is None:
        raise FileNotFoundError(f"Model not found in: {candidate_paths}")

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # load checkpoint
    checkpoint = torch.load(model_path, map_location="cpu")
    label_names = checkpoint.get("label_names", load_default_labels())
    n_classes = len(label_names)

    # build model
    model = Temp1DCNNGAP(in_channels=768, hidden=256, mlp_hidden=128, n_classes=n_classes, dropout=0.3).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # encoder
    encoder = Wav2VecEncoder(device=device, last_n=last_n)

    # audio -> embeddings
    wav = _load_audio(wav_path, encoder.sample_rate).to(device)
    MIN_SAMPLES = 400
    if wav.numel() < MIN_SAMPLES:
        pad = torch.zeros(MIN_SAMPLES - wav.numel(), dtype=wav.dtype, device=wav.device)
        wav = torch.cat([wav, pad], dim=0)

    with torch.no_grad():
        emb = encoder.extract(wav)  # [C, T] on CPU
        X = emb.unsqueeze(0).to(device)  # [1, C, T]
        logits = model(X)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    base_labels = load_default_labels()
    out = {lbl: 0.0 for lbl in base_labels}
    for lbl, p in zip(label_names, probs):
        out[lbl] = float(p)
    # renorm in case LABELS contains fewer/more classes
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] /= s
    return out


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict_1d_cnn_gap.py <model_id> <path/to/audio.wav>")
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
