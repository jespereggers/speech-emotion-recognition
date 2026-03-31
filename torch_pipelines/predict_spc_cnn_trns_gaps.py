import sys
import json
import os
from pathlib import Path

import torch

# avoid numba cache issues in restricted environments
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path.home() / ".cache" / "numba"))

from torch_pipelines.models_spec import SpecCNNTRNSGAPS


def load_default_labels() -> list[str]:
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def run(model_id: str, spec_path: str, device: str = "auto") -> dict:
    model_dir = Path("models") / model_id
    model_path = model_dir / "model.pth"
    if not model_path.exists():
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

    model = SpecCNNTRNSGAPS(
        n_classes=n_classes,
        hidden=128,
        mlp_hidden=128,
        trns_dim=256,
        trns_heads=4,
        trns_layers=2,
        dropout=0.35,
        attn_hidden=128,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    spec_file = Path(spec_path)
    if not spec_file.exists():
        raise FileNotFoundError(f"Spectrogram file not found: {spec_path}")
    blob = torch.load(spec_file, map_location="cpu")
    spec = blob.get("spec")
    if spec is None:
        raise ValueError(f"'spec' not found in {spec_file}")
    if spec.dim() == 2:
        spec = spec.unsqueeze(0)
    tensor = spec.unsqueeze(0)  # [1,1,H,W]

    with torch.no_grad():
        logits = model(tensor.to(device))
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
        print("Usage: python3 predict_spc_cnn_trns_gaps.py <model_id> <path/to/spectrogram.pt>")
        sys.exit(1)
    model_id = sys.argv[1]
    spec_path = sys.argv[2]
    result = run(model_id, spec_path)
    print(result)


if __name__ == "__main__":
    main()
