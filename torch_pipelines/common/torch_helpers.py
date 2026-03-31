import torch

def collate_w2v_variable(batch):
    """
    batch: list of (emb[C,T], y_int, length)
    Returns:
      X:    [B, C, T_max] (zero-padded on the right)
      y:    [B]           (Long)
      mask: [B, 1, T_max] (bool, True for valid frames)
    """
    Cs, ys, Ts = [], [], []
    for emb, y, length in batch:
        Cs.append(emb)
        ys.append(y)
        Ts.append(int(length))

    B = len(Cs)
    C = Cs[0].shape[0]
    T_max = max(Ts)

    X = torch.zeros(B, C, T_max, dtype=Cs[0].dtype)
    mask = torch.zeros(B, 1, T_max, dtype=torch.bool)

    for i, (emb, T) in enumerate(zip(Cs, Ts)):
        X[i, :, :T] = emb
        mask[i, :, :T] = True

    y = torch.tensor(ys, dtype=torch.long)
    return X, y, mask


def collate_waveform_pad(batch):
    """
    batch: list of (wav[T], y_int, num_samples)
    Pads waveforms to max length.
    Returns:
      wav_batch: [B, T_max]
      y: [B]
      lengths: [B]
    """
    waves, ys, lens = [], [], []
    for wav, y, l in batch:
        waves.append(wav)
        ys.append(y)
        lens.append(int(l))

    lengths = torch.tensor(lens, dtype=torch.long)
    # pad to T_max
    T_max = lengths.max().item()
    B = len(waves)
    out = torch.zeros(B, T_max, dtype=waves[0].dtype)
    for i, wav in enumerate(waves):
        out[i, : wav.shape[0]] = wav

    y = torch.tensor(ys, dtype=torch.long)
    return out, y, lengths
