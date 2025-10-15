import os
import torch
import pandas as pd
from torch.utils.data import Dataset


class PrecomputedWav2VecDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache_dir: str, target_frames: int = 200, as_channels_first: bool = True):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.target_frames = target_frames
        self.as_channels_first = as_channels_first

        labels = sorted(df['label'].unique())
        self.label2idx = {l: i for i, l in enumerate(labels)}
        self.idx2label = {i: l for l, i in self.label2idx.items()}

    def __len__(self):
        return len(self.df)

    def _cache_path_for(self, filepath: str) -> str:
        stem = os.path.splitext(os.path.basename(filepath))[0]
        return os.path.join(self.cache_dir, stem + ".pt")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = row['filepath']
        label = row['label']

        cache_path = self._cache_path_for(filepath)
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Missing cached embedding for {filepath}: {cache_path}")

        emb = torch.load(cache_path)

        # pad/truncate along time to target_frames
        if emb.shape[1] < self.target_frames:
            pad_width = self.target_frames - emb.shape[1]
            pad = torch.zeros(emb.shape[0], pad_width)
            emb = torch.cat([emb, pad], dim=1)
        elif emb.shape[1] > self.target_frames:
            emb = emb[:, :self.target_frames]

        if self.as_channels_first:
            # for Conv1d expecting [C, L]
            x = emb
        else:
            x = emb.t()

        target = self.label2idx[label]
        return x, target

