# Framework for Speech-Emotion-Recognition

![Modular SER-Framework](graphics/framework-overview.png)

Research codebase for speech-emotion-recognition (SER) experiments across:

- HuBERT embeddings
- wav2vec 2.0 embeddings
- log-mel spectrograms
- openSMILE features

The current workflow for the creation of every pipeline:

`create_index.py` -> `create_manifest.py` -> `create_emb.py` -> `train_model.py` -> `bench.py`

Further guides:

- [human/README.md](human/README.md): human-study workflow and file formats
- [analysis/README.md](analysis/README.md): plotting and statistics utilities


## What Is In Scope

The workflow with this framework will generate multiple artifacts, found in:

- `training/`
- `internal_data/`
- `models/`
- `venv/`

## Quick Start

Create a virtual environment and install the Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you indend to create and run openSMILE-based SER-Pipelines:
- The project reads [OpenSMILE](https://github.com/audeering/opensmile/releases/tag/v3.0.0) locations from [config.py](config.py). Adjust `OPENSMILE_BIN_PATH` and `OPENSMILE_CONF_PATH` before running `create_emb.py` for SMILE features.

Also ensure the following system dependencies are available:

```bash
sudo apt-get install -y ffmpeg unzip curl git git-lfs
git lfs install
```

## Dataset Setup

Load training and eval corpora under `training/` in the layouts expected by [create_index.py](create_index.py).

The fetch script auto-downloads, unpacks and arranges `RAVDESS`, `CREMA-D`, and `EmoDB` on WSL. 
Run this command:

```bash
bash fetch_datasets.sh all
```

By default, downloaded ZIP archives in `downloads/` are removed after successful installation to save storage. To keep them for reuse, pass `--keep-archives`.

If not running on WSL environment, download and unpack the datasets manually from the sources below. Load them into the `training`-folder with their according dataset-names.

- `TESS` requires the user to consent to its rules, you can extend the availability of training data by downloading and unpacking [TESS ZIP](https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/E8H2MF) into `training/TESS/`.

- The access to `IEMOCAP` is explained [here](https://sail.usc.edu/iemocap/iemocap_release.htm). It should be downloaded and unpacked into `training/IEMOCAP/`.

| Dataset | Source link | License | Expected storage |
| --- | --- | --- | --- |
| RAVDESS | https://zenodo.org/records/1188976 | CC BY-NC-SA 4.0 | ~567 MB |
| CREMA-D | https://audeering.github.io/datasets/datasets/crema-d.html | ODbL v1.0 | ~593 MB |
| TESS | https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/E8H2MF | CC BY-NC 4.0 | ~274 MB |
| IEMOCAP | https://sail.usc.edu/iemocap/iemocap_release.htm | Data release agreement | ~1.4 GB |
| EmoDB | https://emodb.bilderbar.info/download/ | CC0-1.0 | ~142 MB |

Expected storage refers to the installed dataset size inside `training/`. During fetch/extraction, temporary peak storage can be higher because archives in `downloads/` and temporary unpack directories are used as well.

The helper supports either all three auto-installable datasets or only selected ones:

```bash
bash fetch_datasets.sh all
bash fetch_datasets.sh ravdess
bash fetch_datasets.sh ravdess emodb
bash fetch_datasets.sh --keep-archives all
```

## Core Workflow

Example of a full run:

```bash
python3 create_index.py
python3 create_manifest.py config/emocorpus.json
python3 create_emb.py hbr hbr_default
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

- `BENCH_SOURCES` or `bench_sources`
  Optional list of dataset sources to place entirely into `bench.csv`. Only used with `source_disjoint`.

- `features` or `FEATURES`
  Optional feature flags.

Supported feature flags contain:

- `equalize_emos`
  Caps every remaining class to the minimum class count after filtering.

- `source_disjoint`
  Uses dataset-held-out evaluation: all samples whose normalized dataset name is
  listed in `BENCH_SOURCES` go to `bench.csv`, and the remaining sources stay in
  `manifest.csv`.

- Experimental `speaker_disjoint`, which can not be combined with `source_disjoint`.

Example:

```json
{
  "LABELS": ["angry", "happy", "neutral", "sad", "fearful", "disgust"],
  "SOURCES": ["tess", "iemocap", "ravdess", "crema_d"],
  "features": ["equalize_emos"],
  "BENCH_RATIO": 0.10
}
```

Source-held-out example:

```json
{
  "LABELS": ["angry", "happy", "neutral", "sad", "fearful", "disgust"],
  "SOURCES": ["tess", "iemocap", "ravdess", "crema_d", "emodb"],
  "features": ["equalize_emos", "source_disjoint"],
  "BENCH_SOURCES": ["emodb"]
}
```

A ready-to-use example is included at, among others:
`config/emocorpus_source_disjoint_emodb.json`:

```bash
python3 create_manifest.py config/emocorpus_source_disjoint_emodb.json
```

### 3. Generate features

1. Choose `<emb-type>`

The feature creators write into `internal_data/embeddings/<embedding-id>/`. If the
folder or `config.json` does not exist yet, it is created automatically. This
folder name is the embedding id in subsequent commands.

Supported `<emb-type>`-flags:
- `W2V`: wav2vec 
- `HBR`: HuBERT
- `SPC`: Log-Mel Spectrograms
- `SMILE`: openSMILE

Templates for each configuration are found in `config/embeddings`. Routes based on openSMILE use the default feature-set configuration path defined in `config.py` unless a different `.conf` file is passed explicitly.

2. Run feature generator

```bash
python3 create_emb.py <emb-type> <emb-id>
```

You can choose any unique name as `<emb-id>`.

### 4. Train the model

```bash
python3 train_model.py <model-type> <emb-id> <model-id>
```

Each training run creates `models/<model-id>/` and stores:

- `model.pth`
- `meta.json`
- a copy of the active `manifest.csv`
- a copy of the active `bench.csv`

Selection of model-types currently supported by `train_model.py`:

| `<model-type>` | Architecture (short) | Input | Core modules (high-level) | Pooling |
|---:|---|---|---|---|
| `smile_mlp` | SMILE-MLP | SMILE | openSMILE features + MLP head | None |
| `smile_svm` | SMILE-SVM | SMILE | openSMILE features + SVM | None |
| `1d_mlp_gap` | 1D-MLP-GAP | W2V/HBR | 1×1 projection + MLP head | GAP |
| `1d_cnn_gap` | 1D-CNN-GAP | W2V/HBR | 1D CNN trunk + MLP head | GAP |
| `1d_cnn_gaps` | 1D-CNN-GAPS | W2V/HBR | 1D CNN trunk + MLP head | GAPS |
| `1d_cnn_lstm_gaps` | 1D-CNN-LSTM-GAPS | W2V/HBR | 1D CNN trunk + BiLSTM + MLP head | GAPS |
| `1d_cnn_gaps_ft` | 1D-CNN-GAPS-FT | WAV | Wav2Vec2 encoder (fine-tuned) + MLP head | GAPS |
| `spc_cnn_gap` | SPC-CNN-GAP | SPC | 2D CNN trunk (3 conv) + MLP head | GAP |
| `spc_cnn_gaps` | SPC-CNN-GAPS | SPC | 2D CNN trunk (3 conv) + MLP head | GAPS |
| `spc_cnnmid_gaps` | SPC-CNNMid-GAPS | SPC | 2D CNN trunk (8 conv) + MLP head | GAPS |
| `spc_cnndeep_gaps` | SPC-CNNDeep-GAPS | SPC | 2D CNN trunk (20 conv) + MLP head | GAPS |
| `spc_cnnres_gaps` | SPC-CNNRes-GAPS | SPC | Shallow residual CNN + MLP head | GAPS |
| `spc_cnn_lstm_gaps` | SPC-CNN-LSTM-GAPS | SPC | 2D CNN trunk + BiLSTM + MLP head | GAPS |
| `spc_resnet_gaps` | SPC-ResNet-GAPS | SPC | ResNet18 backbone + MLP head | GAPS |
| `spc_resnet_lstm_gaps` | SPC-ResNet-LSTM-GAPS | SPC | ResNet18 backbone + BiLSTM + MLP head | GAPS |
| `spc_resnetsmall_gaps` | SPC-ResNetSmall-GAPS | SPC | Compact ResNet-style backbone + MLP head | GAPS |
- **GAP** = global average pooling; **GAPS** = global attention pooling.

Examples:

```bash
python3 train_model.py 1d_cnn_gaps hbr_default hbr_cnn_gaps_emocorpus
python3 train_model.py 1d_cnn_gaps w2v_default w2v_cnn_gaps_emocorpus
python3 train_model.py spc_resnet_gaps spc_default spc_resnet_gaps_emocorpus
python3 train_model.py smile_mlp smile_emobase smile_mlp_emocorpus
```

### 5. Benchmark the trained model

```bash
python3 bench.py <model-id>
```

This evaluates the model-local `bench.csv` using the model's existing cached
features in `embeddings_dir` and writes:

- `models/<model-id>/benchmarks.json`
- `models/<model-id>/meta.json` extended with confusion/accuracy

### 6. Run a single prediction

```bash
python3 predict.py <model-id> <path/to/file.wav>
```

Examples:

```bash
python3 predict.py hbr_cnn_gaps_emocorpus internal_data/normalized/10apwqbb.wav
python3 predict.py hbr_cnn_gaps_emocorpus /tmp/example.wav
```

Notes:

- For waveform fine-tuned models (`*_ft`), prediction runs directly on the WAV.
- For models trained on precomputed embeddings, spectrograms, or openSMILE
  features, `predict.py` first looks for the expected cached `.pt` file.
- If the WAV is unknown to the project and the cached feature is missing,
  `predict.py` generates the required feature temporarily under
  `internal_data/tmp/predict/`, runs prediction, then deletes that temporary
  data again.
- If the encoder produces multiple segments, the final output is the average of
  the segment-wise probabilities.


## Repository Map

- [config/](config): dataset/filter manifests used by `create_manifest.py`
- [torch_pipelines/](torch_pipelines): PyTorch datasets, models, train routes, predict routes
- [analysis/](analysis): plotting and metric-analysis scripts
- [ensemble/](ensemble): ensemble and voting experiments
- [maintenance/](maintenance): repository and artifact maintenance helpers
- [human/](human): human-study tooling, aggregation, and visualizations
- [human/README.md](human/README.md): handoff notes for the human-study scripts and generated participant payloads
- [training/](training): local raw datasets, not part of repository handoff
- [internal_data/](internal_data): generated normalized audio, manifests, embeddings, not part of repository handoff
- [models/](models): trained models and benchmark outputs, not part of repository handoff
- [benchmarking/](benchmarking): legacy benchmark runner path

  

# Benchmarking

The current benchmark workflow is:

```bash
python3 bench.py <model-id>
```

This evaluates one trained model on its model-local `bench.csv` and writes:

- `models/<model-id>/benchmarks.json`
- `models/<model-id>/meta.json` extended with confusion and accuracy metrics

`bench.py` is the stored evaluation path. For ad hoc prediction on a single
file, use `predict.py` instead.

The files under [benchmarking/](benchmarking) are retained only for historical
reference. In particular, `benchmarking/run.py` is deprecated and now exits with
a message pointing to `bench.py`.

<ins>Create Snapshot</ins>
```bash
python3 benchmarking/create_snapshot.py <snap-id>
```
- Stores legacy benchmarking state from `internal_data/` into a `<snap-id>`
  folder in `snapshots/`. This is not part of the main current workflow. <br>

## Resources

### Tmux usage

Recommended to run longer operations in a dedicated tmux session. <br>

Ctrl-b -> release -> d to leave session.

```bash
tmux new -s <id> # start session
tmux attach -t <id> # open running session
tmux ls # shows active sessions
tmux kill-server # remove all session
```
