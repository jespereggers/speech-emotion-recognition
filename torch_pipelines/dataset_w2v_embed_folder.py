import torch
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from torch.utils.data import Dataset


def _load_meta(path: Path) -> Dict[str, Any]:
    blob = torch.load(path, map_location="cpu")
    label = blob.get("label")
    emb = blob.get("emb")
    length = int(blob.get("T", emb.shape[1] if emb is not None else 0))
    return {
        "path": path,
        "label": label,
        "id": blob.get("id", path.stem),
        "length": length,
    }


def index_embeddings(folder: Path, last_n: Optional[int] = None, allowed_ids: Optional[Set[str]] = None) -> pd.DataFrame:
    """
    Scan a folder of precomputed wav2vec/Hubert embeddings (.pt) and build
    a DataFrame with columns [filepath, label, id, length].
    Optionally filter by the last_n suffix (e.g., *_ln4.pt).
    If allowed_ids is provided, only embeddings whose base id matches are kept.
    """
    pts = []
    suffix = f"_ln{last_n}.pt" if last_n is not None else ".pt"
    for p in sorted(folder.glob("*.pt")):
        if last_n is not None and not p.name.endswith(suffix):
            continue
        try:
            meta = _load_meta(p)
        except Exception as e:
            print(f"[WARN] Skipping unreadable embedding {p}: {e}")
            continue
        base_id = meta["id"].split("_seg")[0] if meta.get("id") else None
        if allowed_ids is not None and base_id not in allowed_ids:
            continue
        meta["filepath"] = str(p)
        pts.append(meta)
    return pd.DataFrame(pts)


class W2VFolderDataset(Dataset):
    """
    Dataset over precomputed wav2vec/Hubert embeddings saved as .pt.
    Each .pt must store {"emb": Tensor [C,T], "T": int, "label": str, ...}.
    """
    def __init__(self, df: pd.DataFrame, label2idx: Dict[str, int]):
        self.df = df.reset_index(drop=True)
        self.label2idx = label2idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        blob = torch.load(row["filepath"], map_location="cpu")
        emb = blob["emb"]  # [C, T]
        y = self.label2idx[row["label"]]
        length = int(blob.get("T", emb.shape[1]))
        return emb, y, length
