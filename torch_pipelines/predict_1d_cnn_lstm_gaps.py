import sys
import json
from pathlib import Path
import torch

from torch_pipelines.models_w2v import Temp1DCNNLSTMGAPS


def load_default_labels() -> list[str]:
    labels_path = Path("config/labels.json")
    if labels_path.exists():
        with labels_path.open("r", encoding="utf-8") as f:
            blob = json.load(f)
            if isinstance(blob, dict) and "labels" in blob:
                return list(blob["labels"])
    # fallback
    return []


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

    # load checkpoint
    checkpoint = torch.load(model_path, map_location="cpu")
    label_names = checkpoint.get("label_names", load_default_labels())
    n_classes = len(label_names)

    # build model
    model = Temp1DCNNLSTMGAPS(in_channels=768, hidden=256, lstm_hidden=256, mlp_hidden=128, n_classes=n_classes, dropout=0.3).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    emb_file = Path(emb_path)
    if not emb_file.exists():
        raise FileNotFoundError(f"Embedding file not found: {emb_path}")
    blob = torch.load(emb_file, map_location="cpu")
    emb = blob.get("emb")
    if emb is None:
        raise ValueError(f"'emb' not found in {emb_file}")

    with torch.no_grad():
        X = emb.unsqueeze(0).to(device)  # [1, C, T]
        mask = torch.ones(1, 1, X.size(2), device=device, dtype=torch.bool)
        logits = model(X, mask=mask)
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
        print("Usage: python3 predict_1d_cnn_lstm_gaps.py <model_id> <path/to/embedding.pt>")
        sys.exit(1)
    model_id = sys.argv[1]
    emb_path = sys.argv[2]
    result = run(model_id, emb_path)
    print(result)


if __name__ == "__main__":
    main()
