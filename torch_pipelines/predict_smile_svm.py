import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import joblib

from torch_pipelines.common.predict_labels import resolve_label_names

def _load_feature(path: Path) -> np.ndarray:
    blob = torch.load(path, map_location="cpu")
    feat = blob.get("feat")
    if feat is None:
        feat = blob.get("emb")
    if feat is None:
        raise ValueError(f"Missing feature tensor in {path}")
    return feat.float().view(1, -1).numpy()


def run(model_id: str, emb_path: str) -> dict:
    model_dir = Path("models") / model_id
    candidate_paths = [
        model_dir / "model.pth",
        model_dir / "model.joblib",
        Path("models") / f"{model_id}.joblib",
        Path("models") / f"{model_id}.pth",
    ]
    model_path = next((p for p in candidate_paths if p.exists()), None)
    if model_path is None:
        raise FileNotFoundError(f"Model not found in: {candidate_paths}")

    obj = joblib.load(model_path)
    clf = obj["model"]
    label_names = resolve_label_names(model_id, obj)

    emb_file = Path(emb_path)
    if not emb_file.exists():
        raise FileNotFoundError(f"Feature file not found: {emb_path}")
    X = _load_feature(emb_file)

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[0]
    else:
        scores = clf.decision_function(X)
        scores = np.atleast_1d(scores).astype(np.float32)
        exp = np.exp(scores - np.max(scores))
        probs = exp / exp.sum()

    out = {lbl: 0.0 for lbl in label_names}
    for lbl, p in zip(label_names, probs):
        out[lbl] = float(p)
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] /= s
    return out


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict_smile_svm.py <model_id> <path/to/feature.pt>")
        sys.exit(1)
    model_id = sys.argv[1]
    emb_path = sys.argv[2]
    result = run(model_id, emb_path)
    print(result)


if __name__ == "__main__":
    main()
