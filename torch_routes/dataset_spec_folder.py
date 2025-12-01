import torch
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Set
from torch.utils.data import Dataset


def _load_meta(path: Path) -> Dict[str, Any]:
    blob = torch.load(path, map_location="cpu")
    label = blob.get("label")
    spec = blob.get("spec")
    return {
        "path": path,
        "label": label,
        "id": blob.get("id", path.stem),
        "H": int(blob.get("H", spec.shape[1] if spec is not None else 0)),
        "W": int(blob.get("W", spec.shape[2] if spec is not None else 0)),
    }


def index_specs(folder: Path, allowed_ids: Optional[Set[str]] = None) -> pd.DataFrame:
    """
    Scan a folder of precomputed spectrograms (.pt) and build
    a DataFrame with columns [filepath, label, id, H, W].
    If allowed_ids is provided, only keep specs whose base id matches.
    """
    pts = []
    for p in sorted(folder.glob("*.pt")):
        meta = _load_meta(p)
        base_id = meta["id"].split("_seg")[0] if meta.get("id") else None
        if allowed_ids is not None and base_id not in allowed_ids:
            continue
        meta["filepath"] = str(p)
        pts.append(meta)
    return pd.DataFrame(pts)


class SpecFolderDataset(Dataset):
    """
    Dataset over precomputed spectrograms saved as .pt
    Expect blob: {"spec": [1,H,W], "label": str, ...}
    Optionally applies a transform(spec) → spec.
    """
    def __init__(self, df: pd.DataFrame, label2idx: Dict[str, int], transform=None):
        self.df = df.reset_index(drop=True)
        self.label2idx = label2idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        blob = torch.load(row["filepath"], map_location="cpu")
        spec = blob["spec"]  # [1, H, W]
        if self.transform:
            spec = self.transform(spec)
        y = self.label2idx[row["label"]]
        return spec, y
