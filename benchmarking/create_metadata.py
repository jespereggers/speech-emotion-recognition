import csv, json

from pathlib import Path

project_path = Path(__file__).resolve().parents[1]

MANIFEST_BENCH_PATH = project_path / "internal_data" / "manifest_bench.csv"
CSV_PATH = project_path / "internal_data" / "results_cache.json"
OUT_PATH = project_path / "internal_data" / "models_accuracy.json"


def derive_labels(manifest_bench: dict, data: dict) -> list[str]:
    labels = {
        str(row.get("label", "")).strip()
        for row in manifest_bench.values()
        if str(row.get("label", "")).strip()
    }
    for per_sample in data.values():
        if not isinstance(per_sample, dict):
            continue
        for per_model in per_sample.values():
            if not isinstance(per_model, dict):
                continue
            labels.update(str(k).strip() for k in per_model.keys() if str(k).strip())
    return sorted(labels)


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
        labels = derive_labels(manifest_bench, data)

        for sample_id in data:
            for model_id in data[sample_id]:
                if model_accuracies.get(model_id) is None:
                    model_accuracies[model_id] = {k: {}.copy() for k in labels} # [#incorrect, #correct]

                    for emo_id in model_accuracies.get(model_id):
                        model_accuracies[model_id][emo_id] = {k: 0 for k in labels} # [#incorrect, #correct]

                all_emos = data[sample_id][model_id]
                predicted_emo = max(all_emos, key=all_emos.get)

                key = next(k for k in manifest_bench.keys() if sample_id in k)
                true_emo = manifest_bench[key]['label']

                if true_emo in labels:
                    model_accuracies[model_id][true_emo][predicted_emo] += 1

    # Calculate accuracy rates
    model_accuracies['meta'] = {k: {}.copy() for k in data[sample_id]}

    # Add metadata entry
    for emo_id in model_accuracies.get(model_id):
        model_accuracies['meta'][model_id] = {k: 0 for k in labels}  # [#incorrect, #correct]

    # Fill metadata entries with content
    total_cnt = 0
    total_success_cnt = 0
    for model_id in model_accuracies['meta']:

        for emo_id in model_accuracies['meta'][model_id].copy():
            total_cnt_emo_id = sum(model_accuracies[model_id][emo_id].values())
            total_cnt += total_cnt_emo_id

            total_success_cnt_emo_id = model_accuracies[model_id][emo_id][emo_id]
            total_success_cnt += total_success_cnt_emo_id

            accuracy: float = round(total_success_cnt_emo_id / total_cnt_emo_id, 3)
            model_accuracies['meta'][model_id][emo_id] = accuracy

    model_accuracies['meta'][model_id]['overall'] = round(total_success_cnt / total_cnt, 3)

    # Store results
    with open(OUT_PATH, "w", encoding="utf-8") as f_out:
        json.dump(model_accuracies, f_out, ensure_ascii=False, indent=2)

    print(model_accuracies)

if __name__ == "__main__":
    create_model_accuracies()
