import os
import sys
import joblib
import torch
import torchaudio
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from config import LABELS
from torch_routes.wav2vec_encoder import Wav2VecEncoder
from torch_routes.models_w2v import W2VTemporalCNNAttnMasked


project_path = __file__.rsplit("/",1)[0]


def _load_audio(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav.squeeze(0), sr, target_sr).unsqueeze(0)
    wav = wav.squeeze(0).contiguous()
    if wav.numel() > 0:
        wav = wav - wav.mean()
        wav = torch.clamp(wav, -1.0, 1.0)
    return wav


@torch.no_grad()
def pooled_forward(model: W2VTemporalCNNAttnMasked, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = torch.relu(model.bn1(model.conv1(X)))
    x = torch.relu(model.bn2(model.conv2(x)))
    x = model.dropout(x)
    z = model.pool(x, mask)
    return z


def run(wav_path: str, last_n: int = 4, device: str = "auto", attn_hidden: int = 128) -> dict:
    # paths
    attn_ckpt = project_path + "/models/serm_w2v_attn.pth"
    rnca_path = project_path + "/models/serm_w2v_attn_nca_rf.joblib"
    wav_path = project_path + wav_path

    # device resolve
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # load attention trunk
    checkpoint = torch.load(attn_ckpt, map_location="cpu")
    le_classes = checkpoint.get("le_classes", checkpoint.get("label_names", None))
    n_classes = len(le_classes) if le_classes is not None else len(LABELS)
    model = W2VTemporalCNNAttnMasked(in_channels=768, hidden=256, n_classes=n_classes, attn_hidden=attn_hidden).to(device)
    model.load_state_dict(checkpoint["model_state_dict"]) 
    model.eval()

    # load NCA+RF head
    meta = joblib.load(rnca_path)
    nca = meta['nca']
    clf = meta['model']
    head_labels = meta.get('label_names', list(LABELS))

    # wav2vec encoder
    encoder = Wav2VecEncoder(device=device, last_n=last_n)

    # audio -> embeddings [C,T]
    wav = _load_audio(wav_path, encoder.sample_rate).to(device)
    MIN_SAMPLES = 400
    if wav.numel() < MIN_SAMPLES:
        pad = torch.zeros(MIN_SAMPLES - wav.numel(), dtype=wav.dtype, device=wav.device)
        wav = torch.cat([wav, pad], dim=0)

    with torch.no_grad():
        emb = encoder.extract(wav)        # [C, T]
        X = emb.unsqueeze(0)              # [1, C, T]
        mask = torch.ones(1, 1, emb.shape[1], device=emb.device, dtype=torch.bool)
        z = pooled_forward(model, X, mask)      # [1, hidden]
        z_np = z.cpu().numpy()
        z_nca = nca.transform(z_np)
        probs = clf.predict_proba(z_nca)[0]

    # map probabilities to LABELS order
    out = {lbl: 0.0 for lbl in LABELS}
    # clf classes are 0..n-1 mapping to head_labels order if encoded that way
    for idx, lbl in enumerate(head_labels):
        if idx < len(probs) and lbl in out:
            out[lbl] = float(probs[idx])

    # renormalize
    s = sum(out.values())
    if s > 0:
        for k in out:
            out[k] /= s
    return out


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python3 predict_serm_w2v_attn_nca_rf.py <path/to/audio.wav>")
        sys.exit(1)
    wav_path = sys.argv[1]
    if not os.path.exists(wav_path):
        print(f"File not found: {wav_path}")
        sys.exit(1)
    print(run(wav_path))
