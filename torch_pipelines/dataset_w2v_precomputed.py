import os
import torch
from torch.utils.data import Dataset

class PrecomputedWav2VecDataset(Dataset):
    """
    Reads variable-length wav2vec2 embeddings saved as dicts:
      {"emb": tensor [C, T], "T": int}
    df must have columns ['filepath','label'].
    cache files are named "<stem>_ln{last_n}.pt" (matches precompute_w2v.py)
    """
    def __init__(self, df, cache_dir, last_n=4):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.last_n = int(last_n)

        # build label maps once (stable order)
        labels = sorted(self.df["label"].unique())
        self.label2idx = {l: i for i, l in enumerate(labels)}
        self.idx2label = {i: l for l, i in self.label2idx.items()}

    def __len__(self):
        return len(self.df)

    def _cache_path(self, wav_path: str) -> str:
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        return os.path.join(self.cache_dir, f"{stem}_ln{self.last_n}.pt")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pt_path = self._cache_path(row["filepath"])
        blob = torch.load(pt_path, map_location="cpu")

        if isinstance(blob, dict):
            emb = blob["emb"]                    # [C, T]
            length = int(blob.get("T", emb.shape[1]))
        else:
            # backward compatibility if an old cache slipped in
            emb = blob
            length = emb.shape[1]

        y = self.label2idx[row["label"]]
        return emb, y, length
