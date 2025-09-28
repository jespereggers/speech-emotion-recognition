# Vocal Emotion Classifier

This project predicts emotions (happy, sad, angry, neutral) from speech using a pre-trained SpeechBrain model (`CustomEncoderWav2vec2Classifier`) trained on IEMOCAP.

## Usage

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate

2. Install dependencies
pip install -r requirements.txt

3. Prepare audio (WAV, mono, 16 kHz):
ffmpeg -i input.wav -ar 16000 -ac 1 sample_16k_mono.wav

4. Classify samples
python classify_emotion.py sample_16k_mono.wav
