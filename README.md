# Framework for Speech-Emotion-Recognition

![Modular SER-Framework](graphics/framework-overview.png)

Research codebase for speech-emotion-recognition (SER) experiments across:

- HuBERT embeddings
- wav2vec 2.0 embeddings
- log-mel spectrograms
- openSMILE features

The current workflow for the creation of every pipeline:

`create_index.py` -> `create_manifest.py` -> `create_emb.py` -> `train_model.py` -> `bench.py`

## What Is In Scope

The workflow with this framework will generate mutiple artifacts, found in:

- `training/`
- `internal_data/`
- `models/`
- `venv/`
- `wav2vec2_checkpoints/`

## Quick Start

Create a virtual environment and install the Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The project reads [OpenSMILE](https://github.com/audeering/opensmile/releases/tag/v3.0.0) locations from [config.py](/home/jesper/vocal-emo-classifiers/config.py). Adjust `OPENSMILE_BIN_PATH` and `OPENSMILE_CONF_PATH` before running `create_emb.py` for SMILE features.

## Dataset Setup

Load training and eval corpoa under `training/` in the layouts expected by [create_index.py](/home/jesper/vocal-emo-classifiers/create_index.py).

The fetch script auto-downloads, unpacks and arranges `RAVDESS`, `EmoDB`, `TESS`, and `IEMOCAP`:

```bash
./scripts/fetch_datasets.sh all
```
[`TESS`](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) and [`IEMOCAP`](https://www.kaggle.com/datasets/sangayb/iemocap
) require manual downloads into `downloads/TESS.zip` / `downloads/IEMOCAP.zip`, an installed or authenticated kaggle CLI or a pre-existing archieve as `training/TESS_ARCHIVE` / `training/IEMOCAP_ARCHIVE`. Each of those ways is sufficient. 

The helper supports either all datasets or only selected ones:

```bash
./scripts/fetch_datasets.sh all
./scripts/fetch_datasets.sh ravdess
./scripts/fetch_datasets.sh ravdess emodb
./scripts/fetch_datasets.sh tess iemocap
```

## Core Workflow

```bash
(
python3 benchmarking/create_snapshot.py $RANDOM && \
python3 cleanup.py && \
python3 create_index.py && \
python3 normalize_data.py && \
python3 split_bench_data.py && \
python3 opensmile/create_features.py && \
python3 opensmile/combine_features.py && \
python3 train_serm_w2v_aap.py && \
python3 train_serm_w2v_sp.py && \
python3 train_rf_model.py && \
python3 benchmarking/run.py && \
python3 benchmarking/create_metadata.py && \
python3 benchmarking/create_snapshot.py $RANDOM
) 2>&1 | tee run.log

```
- `cleanup.py` stores files in `internal_data/` as a snapshot into `snapshots/` and clears caches, manifest, preprocessed data and more. <br>
All other files explained below.

### Data Preprocessing

- <ins>Create and normalize training data</ins>
```bash
python3 create_index.py
python3 normalize_data.py
python3 split_bench_data.py
```
`create_index.py` maps paths to training data in `training/` to their according emotion label. Stored in `internal_data/index.csv`. <br>

`normalize_data` creates a 16kHz, mono and normmalized and segmentates volume pendant to all entries in the index. Produces `internal_data/manifest.csv' and stores segmentated samples in `internal_data/normalized/`. <br>

`split_bench_data` removes 10% of previous training data entries from `internal_data/manifest.csv` and creates a new `internal_data/manifest_bench.csv` for samples dedicated for benchmarking only.

- <ins>Create OpenSMILE Features (req. for Route RF)</ins>
```bash
python3 opensmile/create_features.py
python3 opensmile/combine_features.py
```
`create_features.py` stores a metadata for every manifest-entry into in `/internal_data/opensmile/features/<file-id>.arff`. For processing data, OpenSMILE runs its `emobase.conf`. <br>

`combine_features.py` processes all feature-files and merges them into `internal_data/opensmile/features.csv`.

- <ins>Create embeddings / features for the current framework</ins>
```bash
python3 create_emb.py hbr hbr_default
python3 create_emb.py w2v w2v_default
python3 create_emb.py spc spc_default
python3 create_emb.py smile smile_emobase --config emobase/emobase.conf
```
`create_emb.py` is the canonical dispatcher for current embedding creators. The individual scripts
`create_hbr_emb.py`, `create_w2v_emb.py`, `create_spc_emb.py` and `create_smile_features.py`
remain available as compatibility wrappers.

## SERM-W2V-AAP (CNN + W2V Encoding + Adaptive Average Pooling)

- <ins>Train SERM-W2V-AAP</ins>
```bash
python3 train_serm_w2v_aap.py
```
`train_serm_w2v_aap` calls `torch_routes/precompute_w2v.py` for precomputing training data. Then calls `torch_routes/train_w2v_app.py` to perform training, which runs AAP.<br>

- <ins>Conduct speech-emotion-recognition</ins>
```bash
python3 predict_serm_w2v_app.py <input .wav-path>
```

## SERM-W2V-SP (CNN + W2V Encoding + Statistical Pooling)

Keeps CNN head, precomputes wav2vec2 embeddings, trains a 1D temporal CNN with statistics pooling. 

- <ins>Train SERM-W2V-SP</ins>
```bash
python3 train_serm_w2v_sp.py
```
`train_serm_w2v_sp` also calls `torch_routes/precompute_w2v.py` for precomputing training data. Then calls `torch_routes/train_w2v_sp.py` to perform training, which runs SP. <br>

- <ins>Conduct speech-emotion-recognition</ins>
```bash
python3 predict_serm_w2v_sp.py <input .wav-path>
```

## SERM-W2V-ATTN (CNN + W2V Encoding + Attention Pooling)

Adds an attention pooling layer to weight informative frames instead of averaging/statistics, keeping the same wav2vec2 encoder and temporal CNN trunk.

- Train SERM-W2V-ATTN
```bash
python3 train_serm_w2v_attn.py
```
`train_serm_w2v_attn` calls `torch_routes/precompute_w2v.py` for precomputing training data, then `torch_routes/train_w2v_attn.py` to train with masked attention pooling.

- Conduct speech-emotion-recognition
```bash
python3 predict_serm_w2v_attn.py <input .wav-path>
```

## SERM-W2V-ATTN-NCA-RF (ATTN features + NCA + RF)

Runs the same wav2vec2 encoder and attention-pooled CNN trunk as SERM-W2V-ATTN to produce clip‑level vectors, then applies Neighborhood Components Analysis (NCA, regularized) for supervised dimensionality reduction and trains a Random Forest classifier on top.

- Train full pipeline
```bash
python3 train_serm_w2v_attn_nca_rf.py
```

- Predict on a file
```bash
python3 predict_serm_w2v_attn_nca_rf.py <input .wav-path>
```

## SERM-Spec-Att-NCA-RF (Spectrogram 2D CNN + Attention + NCA + RF)

- Train full pipeline
```bash
python3 train_serm_spec_attn_nca_rf.py
```

- Predict on a file
```bash
python3 predict_serm_spec_attn_nca_rf.py <input .wav-path>
```

Notes:
- Precomputes log-mel spectrograms for 655 ms, 16 kHz segments (64 mels, 64 frames),
  trains a 2D CNN with spatial attention pooling, exports pooled clip-level features,
  then fits NCA (+ optional L2 if available) and a Random Forest classifier.
  Torchvision pretrained weights are optional; if unavailable offline, the model trains from scratch.

## RF-Model (Supervised Learning w/ Random Forests)

- <ins>Train RF-Model</ins>
```bash
python3 train_rf_model.py
```
`train_rf_model.py` calls `scikit_routes/train_default.py`. <br>

- <ins>Conduct speech-emotion-recognition</ins>
```bash
python3 predict_rf_model.py <input .wav-path>
```

## OpenAI GPT-4o Audio (External ref.)

- <ins>Conduct speech-emotion-recognition</ins>
```bash
python3 predict_openai.py <input .wav-path>
```
Prompts GPT-4o Audio with local speech file, req. `OPENAI KEY`.

# Benchmarking
- <ins>Run benchmark samples on all models, meassure accuracies</ins>
```bash
python3 benchmarking/run.py
python3 benchmarking/create_metadata.py
```

- `benchmarking/run.py` collects predictions from `predict_serm_w2v_aap.py`, `predict_serm_w2v_sp`, `predict_rf_model.py` and `predict_openai` and stores all predictions from all models for all bench samples into `internal_data/results_cache.json`. Runs all samples contained in `internal_data/manifest_bench.csv`. <br>
- OpenAI-Calls are capped by `MAX_OPENAI_CALLS`. Only a random subset of size around this count is being processed to minimize cost. <br>
- `create_metadata.py` extracts success rate of each model for each emotion from `internal_data/results_cache.json` and stores them into `internal_data/models_accuracy.json`. <br>

- <ins>Create Snapshot</ins>
```bash
python3 benchmarking/create_snapshot.py <snap-id>
```
- Stores all files from `internal_data/` into \<snap-id> folder in `snapshots/`. <br>

# Ressources
- <ins>Tmux usage</ins>

Reccomended to run all operations in a dedicated tmux session. <br>

```bash
tmux new -s <id> # start session
tmux attach -t <id> # open running session
tmux ls # shows active sessions
tmux kill-server # remove all session
```
Ctrl-b → release → d to leave session.
