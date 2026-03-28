# Analysis

This directory contains non-core reporting utilities. They read existing
artifacts from `models/`, `internal_data/`, or manifest-style CSV files and are
mainly used for thesis figures and result inspection.

Most plot scripts expect `bench.py` to have been run already, because they read `meta.json` benchmark sections or `benchmarks.json`.


## plots/

`python3 analysis/plots/add_class_balance_acc.py <model_id>`
  - Plots the correlation between training class counts and per-class benchmark accuracy.
  - Writes `models/<model_id>/class_balance_acc.png`.

`python3 analysis/plots/add_class_bias.py <model_id>`
  - Plots the correlation between training class counts and how often a class is over-predicted wrongly on the bench set.
  - Writes `models/<model_id>/class_bias.png`.

`python3 analysis/plots/add_conf_matrix.py <model_id>`
  - Creates a normalized confusion-matrix heatmap from `meta.json`.
  - Writes `models/<model_id>/confusion_plot.png`.

`python3 analysis/plots/add_f1_confi.py <model_id_1> [<model_id_2> ...]`
  - Plots per-class F1-scores with bootstrap confidence intervals.
  - For one model, writes into that model folder; for multiple models, writes `models/f1_scores.png`.

`python3 analysis/plots/add_model_comp.py <model_id_1> [<model_id_2> ...]`
  - Compares benchmark accuracies of multiple models as grouped bars.
  - Writes `models/model_comp.png`.

`python3 analysis/plots/add_model_evo.py <model_id_1> [<model_id_2> ...]`
  - Plots UAR progression across a manually ordered sequence of models.
  - Writes `models/model_evolution.png`.

`python3 analysis/plots/add_perf_poly.py <model_id_1> [<model_id_2> ...]`
  - Creates a radar / polygon chart of per-class benchmark accuracy.
  - For one model, writes into that model folder; for multiple models, writes `models/accuracy_radar.png`.

`python3 analysis/plots/add_train_chart.py <model_id>`
  - Plots `train_loss` and `val_bal_acc` across epochs from training history.
  - Writes `models/<model_id>/train_chart.png`.

## stats/

`python3 analysis/stats/analyze_models.py`
  - Scans all `models/*/meta.json` files and prints heuristic indicators for underfitting, overfitting, and class imbalance.

`python3 analysis/stats/get_db_meta.py <path/to/csv>`
  - Prints per-dataset and overall label counts for a manifest-style CSV.

`python3 analysis/stats/get_overfitting.py`
  - Prints `best_val_bal_acc`, test score, and validation-test gap for every model with available metadata.

`python3 analysis/stats/get_rel_stats.py <model_id>`
  - Prints mean, standard deviation, range, and best/worst class from a model's per-class benchmark accuracies.

`python3 analysis/stats/get_underfitting.py`
  - Prints a simple underfitting indicator for each model, based on the lower of validation and test performance.