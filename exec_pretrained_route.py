import sys
import torch
import warnings
from speechbrain.inference.interfaces import foreign_class

warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
warnings.filterwarnings("ignore", category=UserWarning, module="speechbrain")

def main(audio_path):
    print("Loading model (this may download files on first run)...")
    classifier = foreign_class(
        source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        pymodule_file="custom_interface.py",
        classname="CustomEncoderWav2vec2Classifier",
        savedir="pretrained_models/emotion_recog"
    )

    print("Classifying file:", audio_path)
    out_prob, score, index, text_lab = classifier.classify_file(audio_path)

    # Print top predicted emotion
    print("\nPredicted emotion:", text_lab[0])
    print("Confidence:", float(score))

    # Convert probabilities to numpy
    probs = out_prob.squeeze(0).cpu().numpy()

    # Get full labels via label encoder
    labels_tensor = torch.arange(len(probs))
    labels = classifier.hparams.label_encoder.decode_torch(labels_tensor)

    # Print per-class probabilities
    print("\nPer-class probabilities:")
    for lbl, p in zip(labels, probs):
        print(f"  {lbl:<5} {p:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python classify_emotion.py samples/happy_16k_mono.wav")
        sys.exit(1)
    main(sys.argv[1])
