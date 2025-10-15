import sys
import os
import torch
import torch.nn.functional as F
import pandas as pd
import joblib

from torch_routes.train_w2v_fast import W2VTemporalCNN
from torch_routes.wav2vec_encoder import Wav2VecEncoder


if len(sys.argv) != 2:
    print("Usage: python exec_torch_route_fast.py path/to/file.wav")
    sys.exit(1)

audio_path = sys.argv[1]

project_root = os.path.abspath(__file__).split("/exec_torch_route_fast.py")[0]
model_path = os.path.join(project_root, "torch_routes/models/w2v_cnn_fast.pth")
le_path = model_path + ".label_encoder.joblib"

checkpoint = torch.load(model_path, map_location="cpu")
le = joblib.load(le_path)
n_classes = len(le.classes_)

model = W2VTemporalCNN(in_channels=768, hidden=256, n_classes=n_classes)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

encoder = Wav2VecEncoder(device="cpu", last_n=4)

# Extract embedding for this one file
import torchaudio
wav, sr = torchaudio.load(audio_path)
if wav.dim() == 2 and wav.size(0) > 1:
    wav = wav.mean(dim=0, keepdim=True)
if sr != encoder.sample_rate:
    wav = torchaudio.functional.resample(wav, sr, encoder.sample_rate)
emb = encoder.extract(wav.squeeze(0))

# match training target_frames
target_frames = 320
if emb.shape[1] < target_frames:
    pad = torch.zeros((emb.shape[0], target_frames - emb.shape[1]))
    emb = torch.cat([emb, pad], dim=1)
elif emb.shape[1] > target_frames:
    emb = emb[:, :target_frames]

X = emb.unsqueeze(0)

with torch.no_grad():
    logits = model(X)
    probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(torch.argmax(logits, dim=1).item())
    pred_label = le.classes_[pred_idx]

print(f"Prediction for: {audio_path}")
print(f"Predicted label: {pred_label}")
print("Probabilities:")
for label, prob in zip(le.classes_, probs):
    print(f"  {label}: {prob:.4f}")
