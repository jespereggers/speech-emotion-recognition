import os
import torch
from torch.utils.data import Dataset


class PrecomputedSpecDataset(Dataset):
    """
    Reads cached spectrogram tensors saved as dicts:
      {"spec": tensor [1, H, W], "H": int, "W": int}
    df must have ['filepath','label'] and cache_dir contains <stem>.pt
    """
    def __init__(self, df, cache_dir):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        labels = sorted(self.df["label"].unique())
        self.label2idx = {l: i for i, l in enumerate(labels)}
        self.idx2label = {i: l for l, i in self.label2idx.items()}

    def __len__(self):
        return len(self.df)

    def _cache_path(self, wav_path: str) -> str:
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        return os.path.join(self.cache_dir, f"{stem}.pt")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pt_path = self._cache_path(row["filepath"])
        blob = torch.load(pt_path, map_location="cpu")
        spec = blob["spec"]  # [1, H, W]
        y = self.label2idx[row["label"]]
        return spec, y

