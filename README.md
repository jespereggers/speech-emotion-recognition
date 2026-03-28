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

Example of a full run:

```bash
python3 create_index.py
python3 create_manifest.py config/emocorpus.json
python3 create_hbr_emb.py hbr_default
python3 train_model.py 1d_cnn_gaps hbr_default hbr_cnn_gaps_emocorpus
python3 bench.py hbr_cnn_gaps_emocorpus
```

### 1. Generate normalized sample index

```bash
python3 create_index.py
```

This scans `training/`, normalizes raw audio into `internal_data/normalized/`, and writes `internal_data/index.csv`.

Optionally, a JSON configuration can be provided for restricting the scope of scan by specific labels or sources:

```bash
python3 create_index.py config/emodb.json
```

Those configurations are most commonly used in step 2 and explained there. If no configuration is provided, `config.py` holds the default reference. 

### 2. Generate the train/bench split

```bash
python3 create_manifest.py config/emocorpus.json
```

This writes:
- `internal_data/manifest.csv`
- `internal_data/bench.csv`

#### Manifest Config Format

`create_manifest.py` reads a JSON config from `config/*.json`.

Supported keys:

- `LABELS`
  Canonical emotion labels to keep. If omitted or empty, all labels from the indexed data are eligible.

- `SOURCES`
  Dataset sources to include. These are normalized to lowercase with `-` converted to `_`.
  Supported values in the current codebase are:
  `tess`, `iemocap`, `ravdess`, `crema_d`, `emodb`, `custom`.

- `LABEL_MAX`
  Optional integer cap per label after filtering. Useful for limiting dataset size or forcing smaller balanced experiments.

- `BENCH_RATIO`
  Optional float in `(0, 1)`. Only used with `speaker_disjoint`. Default is `0.10`.

- `features` or `FEATURES`
  Optional feature flags.

Supported feature flags:

- `equalize_emos`
  Caps every remaining class to the minimum class count after filtering.

- `speaker_disjoint`
  Uses a speaker-disjoint train/bench split instead of the default sample-hash split.

Example:

```json
{
  "LABELS": ["angry", "happy", "neutral", "sad", "fearful", "disgust"],
  "SOURCES": ["tess", "iemocap", "ravdess", "crema_d"],
  "features": ["equalize_emos", "speaker_disjoint"],
  "BENCH_RATIO": 0.10
}
```

### 3. Generate features

1. Set up folder for embeddings
Create folder in `internal_data\embeddings`, add `config.json`. This folder name is the embedding-id in subsequent commands.

Supported embedding types:
- `W2V`: wav2vec 
- `HBR`: HuBERT
- `SPC`: Log-Mel Spectrograms
- `SMILE`: openSMILE

Templates for each configuration are found in `config/embeddings`. openSMILE does not require a configuration, but loads the feature set configuration according to the reference in `config.py`.

2. Run feature generator

```bash
python3 create_hbr_emb.py <embedding-id>
```

### 4. Train the model

```bash
python3 train_model.py <model-type> <embedding-id> <model-name>
```

Each training run creates `models/<model_name>/` and stores:

- `model.pth`
- `meta.json`
- a copy of the active `manifest.csv`
- a copy of the active `bench.csv`

Model-types currently supported by `train_model.py`:

- `smile_mlp`
- `smile_svm`
- `1d_mlp_gap`
- `1d_cnn_gap`
- `1d_cnn_gaps`
- `1d_cnn_lstm_gaps`
- `1d_cnn_gaps_ft`
- `1d_cnn_trns_gaps_ft`
- `spc_cnn_gap`
- `spc_cnn_gaps`
- `spc_cnnmid_gaps`
- `spc_cnndeep_gaps`
- `spc_cnnres_gaps`
- `spc_cnn_lstm_gaps`
- `spc_cnn_trns_gaps`
- `spc_resnet_gaps`
- `spc_resnet_lstm_gaps`
- `spc_resnetsmall_gaps`

Examples:

```bash
python3 train_model.py 1d_cnn_gaps hbr_default hbr_cnn_gaps_emocorpus
python3 train_model.py 1d_cnn_gaps w2v_default w2v_cnn_gaps_emocorpus
python3 train_model.py spc_resnet_gaps spc_default spc_resnet_gaps_emocorpus
python3 train_model.py smile_mlp smile_emobase smile_mlp_emocorpus
```

### 5. Benchmark the trained model

```bash
python3 bench.py hbr_cnn_gaps_emocorpus
```

This writes:

- `models/<model_id>/benchmarks.json`
- `models/<model_id>/meta.json` extended with confusion/accuracy


## Repository Map

- [config/](/config): dataset/filter manifests used by `create_manifest.py`
- [scripts/](/scripts): thin CLI wrappers that define trainable route names
- [torch_routes/](/torch_routes): PyTorch datasets, models, train routes, predict routes
- [scikit_routes/](/scikit_routes): classical ML pipelines
- [analysis/](/analysis): plotting and metric-analysis scripts
- [ensemble/](/ensemble): ensemble and voting experiments
- [maintenance/](/maintenance): repository and artifact maintenance helpers
- [human/](/human): human-study tooling, aggregation, and visualizations
- [human/README.md](/human/README.md): handoff notes for the human-study scripts and generated participant payloads
- [training/](/training): local raw datasets, not part of repository handoff
- [internal_data/](/internal_data): generated normalized audio, manifests, embeddings, not part of repository handoff
- [models/](/models): trained models and benchmark outputs, not part of repository handoff
- [benchmarking/](/benchmarking): legacy benchmark runner path
- [opensmile/](/opensmile): older openSMILE preprocessing helpers kept for historical compatibility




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

## Ressources

### Tmux usage

Reccomended to run all operations in a dedicated tmux session. <br>

```bash
tmux new -s <id> # start session
tmux attach -t <id> # open running session
tmux ls # shows active sessions
tmux kill-server # remove all session
```
Ctrl-b → release → d to leave session.
