# Speech-Emotion-Recognition

This project offers multiple pipelines for speech-emotion-recognition.
![Covered Pipelines for Speech-Emotion-Recognition](graphics/ser-pipelines.png)
# Route Executions

**Prerequisite**:
Install all dependencies in virtual environment.
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Neural Encoder + Pre-Trained Classifier (Route A)
1. Prepare audio (WAV, mono, 16 kHz)
```bash
ffmpeg -i <input .wav-path> -ar 16000 -ac 1 <output .wav-path>
```
2. Predict emotion from speech
```bash
python exec_pretrained_route.py <input .wav-path>
```

## Supervised Learning w/ Random Forests (Route B)

**Prerequisites**
1. Install [OpenSMILE](https://github.com/audeering/opensmile/releases/tag/v3.0.0)

Make sure to install in `/home/<username>/openSMILE`

2. Check SMILExtract Binary
```bash
ls -l /opensmile/bin/SMILExtract
```
3. Download [REVDESS dataset](https://zenodo.org/records/1188976)

Make sure to extract in ``<project-folder>/training/REVDESS/``

**Train classifier**

4. Create index for labels from RAVDESS dataset
```bash
python scikit_routes/scripts/auto_labeling.py
```

6. Extract features from RAVDESS dataset
```bash
python scikit_routes/scripts/create_opensmile_features.py
```
7. Combine features from openSMILE
```bash
python scikit_routes/scripts/combine_features.py
```
8. Train Random Forest
```bash
python scikit_routes/scripts/train_random_forest.py
```

**Predict emotion from speech**
```bash
python exec_randomforest_route.py <input .wav-path>
```

## Convolutional Neural Network From Scratch (Route C)

**Prerequisite**:
Train custom CNN from scratch.
```bash
python -m torch_routes.train_w2v
```

**Predict emotion from speech**
```bash
python exec_torch_route.py <input .wav-path>
```