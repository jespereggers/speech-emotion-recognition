#!/usr/bin/env python3
import csv
from pathlib import Path
from collections import defaultdict, Counter

def gen_meta():
    manifest_path = Path("internal_data/manifest.csv")

    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found at: {manifest_path}")

    # dataset -> emotion -> count
    dataset_counts = defaultdict(lambda: Counter())

    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset = row["dataset"].strip()
            emotion = row["label"].strip()
            dataset_counts[dataset][emotion] += 1

    # compute totals across all datasets
    overall = Counter()
    for ds_counts in dataset_counts.values():
        overall.update(ds_counts)

    # build final result dictionary (sorted keys)
    result = {}
    for ds in sorted(dataset_counts.keys()):
        result[ds] = dict(dataset_counts[ds])
    result["overall"] = dict(overall)

    return result


if __name__ == "__main__":
    summary = gen_meta()
    print(summary)
