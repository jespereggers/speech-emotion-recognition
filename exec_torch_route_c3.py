import sys
import os
import torch
import torch.nn.functional as F
import joblib

from torch_routes.train_w2v_tcnasp import W2VTCNASP
from torch_routes.wav2vec_encoder import Wav2VecEncoder


def main():
    if len(sys.argv) != 2:
        print("Usage: python exec_torch_route_c3.py path/to/file.wav")
        sys.exit(1)

    audio_path = sys.argv[1]
    project_root = os.path.abspath(__file__).split("/exec_torch_route_c3.py")[0]
    model_path = os.path.join(project_root, "torch_routes/models/w2v_cnn_tcnasp.pth")
    le_path = model_path + ".label_encoder.joblib"

    # Load model + label encoder
    checkpoint = torch.load(model_path, map_location="cpu")
    le = joblib.load(le_path)
    n_classes = len(le.classes_)

    model = W2VTCNASP(in_channels=768, hidden=256, n_classes=n_classes, kernel_size=5, dilations=(1, 2, 4, 8), dropout=0.1, se=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Encoder with last-4 layer averaging
    encoder = Wav2VecEncoder(device="cpu", last_n=4)

    # Extract embedding
    import torchaudio
    wav, sr = torchaudio.load(audio_path)
    if wav.dim() == 2 and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != encoder.sample_rate:
        wav = torchaudio.functional.resample(wav, sr, encoder.sample_rate)
    emb = encoder.extract(wav.squeeze(0))

    # Match training frames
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


if __name__ == "__main__":
    main()

