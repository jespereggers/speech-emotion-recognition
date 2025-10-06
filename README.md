# Vocal Emotion Classifier

This project predicts emotions (happy, sad, angry, neutral) from speech using a pre-trained SpeechBrain model (`CustomEncoderWav2vec2Classifier`) trained on IEMOCAP.

# Route Executions

1. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```
2. Install dependencies in virtual environment
```bash
pip install -r requirements.txt
python3 -m venv venv
source venv/bin/activate
```

## Neural Encoder + Pre-Trained Classifier
1. Prepare audio (WAV, mono, 16 kHz)
```bash
ffmpeg -i input.wav -ar 16000 -ac 1 sample_16k_mono.wav
```
2. Predict emotion from speech
```bash
python classify_emotion.py sample_16k_mono.wav
```

## Supervised Learning mit Random Forests

**Prerequisites**
1. Install OpenSMILE

Make sure to install in `/home/<username>/openSMILE`

2. Check SMILExtract Binary
```bash
ls -l /opensmile/bin/SMILExtract
```
3. Download [REVDESS dataset](https://zenodo.org/records/1188976)

Make sure to extract in ``<project-folder>/training/REVDESS/``


4. Enter route
```bash
cd sklearn-routes
```

**Train classifier**

5. Create index for labels from RAVDESS dataset
```bash
python sklearn-routes/scripts/auto-labeling.py
```

6. Extract features from RAVDESS dataset
```bash
python scripts/create_features.py
```
7. Combine features from openSMILE
```bash
python scripts/combine_opensmile_features.py
```
8. Train Random Forest
```bash
python /scripts/train_random_forest.py
```

**Predict emotion from speech**
```bash
python /scripts/predict_random_forest.py <path to .wav-file>
```
