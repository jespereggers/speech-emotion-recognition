import sys
import json
from pathlib import Path

import torch
import torchaudio

from torch_pipelines.models_wav2vec_ft import Wav2Vec2CNNTransformerAttnClassifier


def load_default_labels():
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def load_wav(path: Path, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.squeeze(0)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav


def run(model_id: str, wav_path: str, device: str = "auto") -> dict:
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

    checkpoint = torch.load(model_path, map_location="cpu")
    label_names = checkpoint.get("label_names", load_default_labels())
    n_classes = len(label_names)
    meta = checkpoint.get("meta", {})
    encoder_name = meta.get("encoder_name", "hubert")
    model_cfg = meta.get("model_cfg", {})

    model = Wav2Vec2CNNTransformerAttnClassifier(
        n_classes=n_classes,
        encoder_name=encoder_name,
        **model_cfg,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    target_sr = model.bundle.sample_rate
    wav_file = Path(wav_path)
    if not wav_file.exists():
        raise FileNotFoundError(f"WAV not found: {wav_path}")
    wav = load_wav(wav_file, target_sr)

    with torch.no_grad():
        x = wav.unsqueeze(0).to(device)
        lengths = torch.tensor([wav.shape[0]], device=device)
        logits = model(x, lengths=lengths)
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
        print("Usage: python3 predict_1d_cnn_trns_gaps_ft.py <model_id> <path/to/audio.wav>")
        sys.exit(1)
    model_id = sys.argv[1]
    wav_path = sys.argv[2]
    result = run(model_id, wav_path)
    print(result)


if __name__ == "__main__":
    main()
