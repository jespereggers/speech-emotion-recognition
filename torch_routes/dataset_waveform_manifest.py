import os
from pathlib import Path
from typing import Dict

import soundfile as sf
import torchaudio
import torch
import pandas as pd


def _to_mono_resampled(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    tensor = torch.from_numpy(wav)
    if sr != target_sr:
        tensor = torchaudio.functional.resample(tensor, sr, target_sr)
    if tensor.numel() > 0:
        tensor = tensor - tensor.mean()
        tensor = torch.clamp(tensor, -1.0, 1.0)
    return tensor


class WaveformManifestDataset(torch.utils.data.Dataset):
    """
    Dataset over manifest.csv rows, returning (waveform, label_idx, num_samples).
    Expects manifest DataFrame columns: filepath, label.
    """
    def __init__(self, df: pd.DataFrame, label2idx: Dict[str, int], target_sr: int = 16000, trim_seconds: float = None):
        self.df = df.reset_index(drop=True)
        self.label2idx = label2idx
        self.target_sr = target_sr
        self.trim_seconds = trim_seconds

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav_path = os.path.abspath(row["filepath"])
        wav = _to_mono_resampled(wav_path, self.target_sr)
        if self.trim_seconds:
            max_len = int(self.target_sr * float(self.trim_seconds))
            if wav.numel() > max_len:
                wav = wav[:max_len]
        label_idx = self.label2idx[row["label"]]
        return wav, label_idx, wav.shape[0]
