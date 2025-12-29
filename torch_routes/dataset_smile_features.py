import torch
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Set
from torch.utils.data import Dataset


def _load_meta(path: Path) -> Dict[str, Any]:
    blob = torch.load(path, map_location="cpu")
    feat = blob.get("feat")
    if feat is None:
        feat = blob.get("emb")
    label = blob.get("label")
    return {
        "path": path,
        "label": label,
        "id": blob.get("id", path.stem),
        "dim": int(feat.numel()) if feat is not None else 0,
    }


def index_smile_features(folder: Path, allowed_ids: Optional[Set[str]] = None) -> pd.DataFrame:
    rows = []
    for p in sorted(folder.glob("*.pt")):
        try:
            meta = _load_meta(p)
        except Exception as e:
            print(f"[WARN] Skipping unreadable features {p}: {e}")
            continue
        base_id = meta["id"].split("_seg")[0] if meta.get("id") else None
        if allowed_ids is not None and base_id not in allowed_ids:
            continue
        meta["filepath"] = str(p)
        rows.append(meta)
    return pd.DataFrame(rows)


class SmileFeatureDataset(Dataset):
    """
    Dataset over openSMILE features saved as .pt with {"feat": Tensor [D], "label": str, ...}.
    """
    def __init__(self, df: pd.DataFrame, label2idx: Dict[str, int]):
        self.df = df.reset_index(drop=True)
        self.label2idx = label2idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        blob = torch.load(row["filepath"], map_location="cpu")
        feat = blob.get("feat")
        if feat is None:
            feat = blob.get("emb")
        if feat is None:
            raise ValueError(f"Missing feature tensor in {row['filepath']}")
        feat = feat.float().view(-1)
        y = self.label2idx[row["label"]]
        return feat, y
