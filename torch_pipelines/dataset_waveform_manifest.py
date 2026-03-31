import os
import random
from typing import Dict, Optional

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
    def __init__(
        self,
        df: pd.DataFrame,
        label2idx: Dict[str, int],
        target_sr: int = 16000,
        trim_seconds: float = None,
        augment: bool = False,
        random_crop_seconds: Optional[float] = None,
        gain_db: float = 6.0,
        noise_prob: float = 0.5,
        noise_std_max: float = 0.01,
    ):
        self.df = df.reset_index(drop=True)
        self.label2idx = label2idx
        self.target_sr = target_sr
        self.trim_seconds = trim_seconds
        self.augment = bool(augment)
        self.random_crop_seconds = random_crop_seconds
        self.gain_db = float(gain_db)
        self.noise_prob = float(noise_prob)
        self.noise_std_max = float(noise_std_max)

    def __len__(self):
        return len(self.df)

    def _random_crop(self, wav: torch.Tensor) -> torch.Tensor:
        if not self.random_crop_seconds or self.random_crop_seconds <= 0:
            return wav
        crop_len = int(self.target_sr * float(self.random_crop_seconds))
        if crop_len <= 0 or wav.numel() <= crop_len:
            return wav
        start = random.randint(0, wav.numel() - crop_len)
        return wav[start:start + crop_len]

    def _augment(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.numel() == 0:
            return wav

        # Gain jitter to simulate recording-level differences.
        if self.gain_db > 0:
            db = random.uniform(-self.gain_db, self.gain_db)
            wav = wav * (10.0 ** (db / 20.0))

        # Additive noise for domain robustness (mic / room noise mismatch).
        if self.noise_std_max > 0 and random.random() < self.noise_prob:
            std = random.uniform(0.0, self.noise_std_max)
            if std > 0:
                wav = wav + torch.randn_like(wav) * std

        wav = torch.clamp(wav, -1.0, 1.0)
        return wav

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav_path = os.path.abspath(row["filepath"])
        wav = _to_mono_resampled(wav_path, self.target_sr)
        if self.trim_seconds:
            max_len = int(self.target_sr * float(self.trim_seconds))
            if wav.numel() > max_len:
                wav = wav[:max_len]
        if self.augment:
            wav = self._random_crop(wav)
            wav = self._augment(wav)
        label_idx = self.label2idx[row["label"]]
        return wav, label_idx, wav.shape[0]
