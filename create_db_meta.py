import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def build_metadata() -> None:
    index_path = PROJECT_ROOT / "internal_data/manifest.csv"
    output_path = PROJECT_ROOT / "meta/manifest_meta.json"

    # Storage
    dataset_counts = defaultdict(lambda: Counter())
    overall_counts = Counter()
    total_entries = 0

    with index_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset = row["dataset"]
            emotion = row["label"]

            total_entries += 1

            # Per-dataset emotion counts
            dataset_counts[dataset][emotion] += 1
            dataset_counts[dataset]["__total__"] += 1

            # Overall emotion counts
            overall_counts[emotion] += 1

    # Build JSON structure
    metadata = {
        "datasets": {},
        "overall": {
            "total": total_entries,
            "emotions": dict(overall_counts)
        }
    }

    for ds_name, counter in dataset_counts.items():
        # Extract and remove the special total key
        total = counter.pop("__total__", 0)
        metadata["datasets"][ds_name] = {
            "total": total,
            "emotions": dict(counter)
        }

    # Write JSON file
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"Metadata written to {output_path}")


if __name__ == "__main__":
    build_metadata()
