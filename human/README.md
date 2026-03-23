# Human Study Utilities

This directory contains the scripts used to prepare, aggregate, and visualize the human baseline study.

Tracked source files:

- `add_bench.py`: build a participant bench subset from the project split files
- `add_audio.py`: concatenate the participant bench clips into one playback file
- `add_meta.py`: derive participant-local evaluation metadata from responses
- `create_meta.py`: aggregate human results across participants and/or datasets
- `add_conf_matrix.py`: plot the aggregated human confusion matrix
- `add_conf_plot.py`: compare participant accuracies with confidence intervals
- `add_perf_poly.py`: plot the aggregated human performance polygon
- `gen_commentary.py`: generate spoken prompt assets used by `add_audio.py`
- `get_emos.py`: inspect labels in a bench CSV

Generated local payloads are intentionally not part of the repository handoff:

- participant folders such as `human/p01/`, `human/p02/`, ...
- generated `bench.csv`, `bench.wav`, `response.json`, and per-person `meta.json`
- aggregated outputs such as `human/meta.json`, `human/conf_matrix.png`, `human/conf_plot.png`, and `human/perf_poly.png`
- spoken number/commentary WAV files in `human/commentary/`

If another person needs to reproduce the human-study analysis, share:

1. the source code in this repository
2. the participant response files separately
3. a short note describing which `create_meta.py` command produced the reported aggregate
