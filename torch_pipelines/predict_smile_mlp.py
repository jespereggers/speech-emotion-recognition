import json
import sys
from pathlib import Path

import torch

from torch_pipelines.models_smile import SmileMLP


def load_default_labels() -> list[str]:
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    return []


def resolve_input_dim(model_id: str, emb_path: Path, checkpoint: dict) -> int:
    if "input_dim" in checkpoint:
        return int(checkpoint["input_dim"])
    meta_path = Path("models") / model_id / "meta.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        enc_cfg = meta.get("encoder_config", {}) or {}
        if "feature_dim" in enc_cfg:
            return int(enc_cfg["feature_dim"])
    blob = torch.load(emb_path, map_location="cpu")
    feat = blob.get("feat")
    if feat is None:
        feat = blob.get("emb")
    if feat is None:
        raise ValueError(f"Missing feature tensor in {emb_path}")
    return int(feat.numel())


def run(model_id: str, emb_path: str, device: str = "auto") -> dict:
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

    emb_file = Path(emb_path)
    if not emb_file.exists():
        raise FileNotFoundError(f"Feature file not found: {emb_path}")

    input_dim = resolve_input_dim(model_id, emb_file, checkpoint)
    model = SmileMLP(in_dim=input_dim, hidden=256, mlp_hidden=128, n_classes=n_classes, dropout=0.3).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    blob = torch.load(emb_file, map_location="cpu")
    feat = blob.get("feat")
    if feat is None:
        feat = blob.get("emb")
    if feat is None:
        raise ValueError(f"Missing feature tensor in {emb_file}")

    with torch.no_grad():
        X = feat.float().view(1, -1).to(device)
        logits = model(X)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    base_labels = load_default_labels()
    out = {lbl: 0.0 for lbl in base_labels}
    for lbl, p in zip(label_names, probs):
        out[lbl] = float(p)
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] /= s
    return out


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict_smile_mlp.py <model_id> <path/to/feature.pt>")
        sys.exit(1)
    model_id = sys.argv[1]
    emb_path = sys.argv[2]
    result = run(model_id, emb_path)
    print(result)


if __name__ == "__main__":
    main()
