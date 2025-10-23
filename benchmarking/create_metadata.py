import csv, json

from pathlib import Path

import sys
sys.path.append(".")
from config import LABELS

project_path = Path(__file__).resolve().parents[1]

MANIFEST_BENCH_PATH = project_path / "internal_data" / "manifest_bench.csv"
CSV_PATH = project_path / "internal_data" / "results_cache.json"
OUT_PATH = project_path / "internal_data" / "models_accuracy.json"


def create_model_accuracies():
    manifest_bench = {}
    model_accuracies = {}

    with MANIFEST_BENCH_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # make sure the third header truly is "id"
        headers = reader.fieldnames
        assert headers is not None
        if headers[2] != "id":
            raise ValueError(f"Expected third column to be 'id', found '{headers[2]}'")

        for row in reader:
            key = row["id"]
            manifest_bench[key] = row

    # Count true and false predictions
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        data = json.load(f)

        for sample_id in data:
            for model_id in data[sample_id]:
                if model_accuracies.get(model_id) is None:
                    model_accuracies[model_id] = {k: [0,0].copy() for k in LABELS} # [#incorrect, #correct]
                    model_accuracies[model_id]["overall"] = [0,0]
                    
                all_emos = data[sample_id][model_id]
                predicted_emo = max(all_emos, key=all_emos.get)

                key = next(k for k in manifest_bench.keys() if sample_id in k)
                true_emo = manifest_bench[key]['label']

                if true_emo in LABELS:
                    model_accuracies[model_id][true_emo][predicted_emo == true_emo] += 1
                    model_accuracies[model_id]["overall"][predicted_emo == true_emo] += 1

    # Calculate accuracy rates
    for model_id in model_accuracies:
        for emo_id in model_accuracies[model_id]:
            total_predictions = model_accuracies[model_id][emo_id][False] + model_accuracies[model_id][emo_id][True]
            accuracy_rate: float = 0.0

            if model_accuracies[model_id][emo_id][True] != 0:
                accuracy_rate: float =  round(model_accuracies[model_id][emo_id][True] / total_predictions, 2)
            if model_id == "openai" and emo_id == "sad":
                print(accuracy_rate)
            model_accuracies[model_id][emo_id] = accuracy_rate

    # Store results
    with open(OUT_PATH, "w", encoding="utf-8") as f_out:
        json.dump(model_accuracies, f_out, ensure_ascii=False, indent=2)

    print(model_accuracies)

if __name__ == "__main__":
    create_model_accuracies()
