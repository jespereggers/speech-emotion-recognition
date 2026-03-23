import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_metadata(index_path: Path) -> dict:
    """
    Compute per-dataset and overall emotion counts from a manifest CSV.
    Returns a metadata dict; printing/writing is handled by the caller.
    """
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
            "emotions": dict(overall_counts),
        },
    }

    for ds_name, counter in dataset_counts.items():
        total = counter.get("__total__", 0)
        emotions = {k: v for k, v in counter.items() if k != "__total__"}
        metadata["datasets"][ds_name] = {
            "total": total,
            "emotions": emotions,
        }

    return metadata


def parse_args():
    p = argparse.ArgumentParser(description="Create per-dataset emotion metadata for a manifest CSV.")
    p.add_argument("csv_path", help="Path to manifest CSV (e.g., internal_data/manifest.csv)")
    return p.parse_args()


def main():
    args = parse_args()
    index_path = Path(args.csv_path)
    if not index_path.exists():
        alt = PROJECT_ROOT / args.csv_path
        if alt.exists():
            index_path = alt
        else:
            raise FileNotFoundError(f"CSV not found at '{args.csv_path}' or '{alt}'")

    metadata = build_metadata(index_path)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
