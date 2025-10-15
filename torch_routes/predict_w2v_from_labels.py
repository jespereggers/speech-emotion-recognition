import torch
import pandas as pd
from wav2vec_encoder import Wav2VecEncoder
from dataset_w2v import Wav2VecDataset
from train_w2v import W2VCNN
import joblib
from torch.utils.data import DataLoader

# Load CSV of samples to predict
df = pd.read_csv("internal_data/labels.csv")  # or any subset for testing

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

# Dataset and DataLoader
dataset = Wav2VecDataset(df, encoder)
loader = DataLoader(dataset, batch_size=4, shuffle=False)

# Predict with immediate output
with torch.no_grad():
    for batch_idx, (X, _) in enumerate(loader):
        logits = model(X)
        preds = torch.argmax(logits, dim=1).numpy()
        # Print each sample as it is processed
        start_idx = batch_idx * loader.batch_size
        for i, pred in enumerate(preds):
            filepath = df['filepath'].iloc[start_idx + i]
            label = le.classes_[pred]
            print(filepath, "->", label)
