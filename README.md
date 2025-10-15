# Speech-Emotion-Recognition

This project offers multiple pipelines for speech-emotion-recognition.
![Covered Pipelines for Speech-Emotion-Recognition](graphics/ser-pipelines.png)
# Route Executions

**Prerequisites**:
1. <ins>Install all dependencies in virtual environment.</ins>
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. <ins>Import training data</ins> <br>

Load into `/training/`.
```bash
# Get RAVDESS
wget https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip?download=1 -O RAVDESS.zip
module load unzip
unzip RAVDESS.zip -d ./Audio

# Get CREMA-D
git clone --filter=blob:none --sparse https://github.com/CheyneyComputerScience/CREMA-D.git
cd CREMA-D
git sparse-checkout set AudioWAV
```
Adding [TESS](https://utoronto.scholaris.ca/collections/036db644-9790-4ed0-90cc-be1dfb8a4b66) is also required by `auto_labeling.py`.

3. <ins>Create labeled index of training data</ins>
```bash
python auto_labeling.py
```

## Neural Encoder + Pre-Trained Classifier (Route A)
1. <ins>Prepare audio (WAV, mono, 16 kHz)</ins>
```bash
ffmpeg -i <input .wav-path> -ar 16000 -ac 1 <output .wav-path>
```
2. <ins>Predict emotion from speech</ins>
```bash
python exec_pretrained_route.py <input .wav-path>
```

## Supervised Learning w/ Random Forests (Route B)

**Prerequisites**
1. <ins>Install [OpenSMILE](https://github.com/audeering/opensmile/releases/tag/v3.0.0)</ins>

Make sure to install in `/home/<username>/openSMILE`

2. <ins>Check SMILExtract Binary</ins>
```bash
ls -l /opensmile/bin/SMILExtract
```

**Train classifier**

3. <ins>Create index for labels from RAVDESS dataset</ins> <br>
(Will be merged into unified labeling system soon).
```bash
python scikit_routes/scripts/auto_labeling.py
```

4. <ins>Extract features from RAVDESS dataset</ins>
```bash
python scikit_routes/scripts/create_opensmile_features.py
```
5. <ins>Combine features from openSMILE</ins>
```bash
python scikit_routes/scripts/combine_features.py
```
6. <ins>Train Random Forest<ins>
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

## Fast CNN over Precomputed Wav2Vec (Route C-fast)

Keeps CNN head, precomputes wav2vec2 embeddings, trains a 1D temporal CNN with statistics pooling. 
Faster on CPU and more accurate.

1. Precompute embeddings (CPU)
```bash
python -m torch_routes.precompute_w2v --labels_csv internal_data/labels.csv --cache_dir internal_data/w2v_cache --target_frames 320 --workers 4 --w2v_last_n 4
```

2. Train fast CNN head (CPU)
```bash
python3 -m torch_routes.train_w2v_fast --labels_csv internal_data/labels.csv --cache_dir internal_data/w2v_cache --model_out torch_routes/models/w2v_cnn_fast.pth --epochs 25 --batch_size 32 --target_frames 320
```

3. Predict with fast CNN
```bash
python exec_torch_route_fast.py <input .wav-path>
```

## Fast CNN w/ TCN + ASP (Route C3)

Improved CNN head on precomputed wav2vec2 embeddings using dilated Temporal CNN blocks and Attentive Stats Pooling (ASP). Runs on CPU and reuses the same cache as C-fast.

- One-command automation:
```bash
python exec_term_c3.py
```

- What it does:
  - Ensures `internal_data/labels.csv` (runs `auto_labeling.py` if missing).
  - Precomputes embeddings with last-4 layer averaging and `target_frames=320`.
  - Trains a dilated 1D-CNN + ASP head with class-weighted loss, label smoothing, cosine LR, and early stopping.

- Predict with C3
```bash
python exec_torch_route_c3.py <input .wav-path>
```
Requires a trained checkpoint at `torch_routes/models/w2v_cnn_tcnasp.pth` (created by `exec_term_c3.py`).
