# Human Study Utilities

This directory contains the scripts used to prepare, aggregate, and visualize the human baseline study.

## Per-participant workflow

Goal: Add participant to structure, generate clip of fixed amount of randomized samples, analyze outcome.

First, create the folder for a new participant:

```bash
mkdir <participant-id>
```

### 1. Add partition of available samples

```bash
python3 add_bench.py <participant-id>
```

Creates the source- and label-balanced `bench.csv` set, then stores it into `human/<name>/`. Sample count is controlled by `DEFAULT_N` inside the script.

### 2. Generate audio challenge

```bash
python3 add_audio.py <participant-id>
```

Reads `human/<name>/bench.csv` and creates `human/<name>/bench.wav` from referenced samples and contents in the `commentary`-folder.


### 3. Human provides response

The response of the participant must be stored into `<participant-id>/response.json` by the according format:

```json
{
  "Happy": [1, 3, 14],
  "Angry": [2, 7],
  "Neutral": [4, 5, 6]
}
```

- The JSON root must be an object.
- Each key is an emotion label assigned by the participant.
- Each value is a list of 1-based clip indices referring to the row order in `bench.csv`.
- Different surface forms such as `Disgusted` / `Disgust` are normalized internally.

### 4. Turn response into metadata

```bash
python3 add_meta.py <participant-id>
```

Adds a meta-analysis of response accuracies to `<participant-id>/` by looking solutions up in `<participant-id>/bench.csv`.

### 5. Visualize metadata

```bash
python3 add_conf_matrix.py <participant-id>
```
Reads `human/meta.json` and writes `human/conf_matrix.png`.

A lot more tools for visualizations are available in this folder.

## Further Ressources:

- `add_overall_meta.py`: aggregate human results across participants and/or datasets
- `add_conf_plot.py`: compare participant accuracies with confidence intervals
- `add_perf_poly.py`: plot the aggregated human performance polygon
- `gen_commentary.py`: generate spoken prompt assets used by `add_audio.py`
- `get_emos.py`: inspect labels in a bench CSV
