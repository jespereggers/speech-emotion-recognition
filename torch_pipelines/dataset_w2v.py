import os
import torch
import numpy as np
import librosa
from torch.utils.data import Dataset
from torch_pipelines.wav2vec_encoder import Wav2VecEncoder

class Wav2VecDataset(Dataset):
    def __init__(self, df, encoder=None, duration=None, cache_dir=None):
        """
        df: pandas DataFrame with ['filepath','label']
        encoder: Wav2VecEncoder instance
        cache_dir: folder to save/load embeddings
        """
        self.df = df.reset_index(drop=True)
        self.encoder = encoder or Wav2VecEncoder()
        self.duration = duration
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        labels = sorted(df['label'].unique())
        self.label2idx = {l: i for i, l in enumerate(labels)}
        self.idx2label = {i: l for l, i in self.label2idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = os.path.abspath(__file__).split("torch_pipelines")[0] + row['filepath']
        label = row['label']
        stem = os.path.splitext(os.path.basename(filepath))[0]

        # cached embedding path
        cache_path = os.path.join(self.cache_dir, stem + ".pt") if self.cache_dir else None

        if cache_path and os.path.exists(cache_path):
            emb = torch.load(cache_path)
        else:
            # load audio
            y, sr = librosa.load(filepath, sr=self.encoder.sample_rate, mono=True, duration=self.duration)
            waveform = torch.tensor(y, dtype=torch.float32)
            # extract wav2vec embeddings
            emb = self.encoder.extract(waveform)  # [dim, time]
            # optionally pad/truncate to fixed length
            target_frames = 250
            if emb.shape[1] < target_frames:
                pad_width = target_frames - emb.shape[1]
                pad = torch.zeros(emb.shape[0], pad_width)
                emb = torch.cat([emb, pad], dim=1)
            elif emb.shape[1] > target_frames:
                emb = emb[:, :target_frames]
            # cache embedding
            if cache_path:
                torch.save(emb, cache_path)

        # add channel dimension for CNN
        emb = emb.unsqueeze(0)  # [1, dim, time]
        target = self.label2idx[label]
        return emb, target
