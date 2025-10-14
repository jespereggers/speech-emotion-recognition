import sys
import torch
import torch.nn.functional as F
from torch_routes.wav2vec_encoder import Wav2VecEncoder
from torch_routes.dataset_w2v import Wav2VecDataset
from torch_routes.train_w2v import W2VCNN
import joblib
import pandas as pd

if len(sys.argv) != 2:
    print("Usage: python3 torch_routes/predict_w2v.py path/to/file.wav")
    sys.exit(1)

audio_path = sys.argv[1]

# Load model and LabelEncoder
checkpoint = torch.load("torch_routes/models/w2v_cnn.pth", map_location="cpu")
le = joblib.load("torch_routes/models/w2v_cnn.pth.label_encoder.joblib")
n_classes = len(le.classes_)

# Create model and load weights
model = W2VCNN(n_classes)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Wav2Vec encoder
encoder = Wav2VecEncoder()

# Create a mini DataFrame with just this file
df = pd.DataFrame([{"filepath": audio_path, "label": "unknown"}])

# Dataset and DataLoader
dataset = Wav2VecDataset(df, encoder)
from torch.utils.data import DataLoader
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Predict
with torch.no_grad():
    for X, _ in loader:
        logits = model(X)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(torch.argmax(logits, dim=1).item())
        pred_label = le.classes_[pred_idx]

print(f"Prediction for: {audio_path}")
print(f"Predicted label: {pred_label}")
print("Probabilities:")
for label, prob in zip(le.classes_, probs):
    print(f"  {label}: {prob:.4f}")
