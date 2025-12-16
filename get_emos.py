#!/usr/bin/env python3
import argparse
import csv
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Print id and label for each row in a bench/manifest-style CSV.")
    p.add_argument("csv_path", help="Path to CSV formatted like internal_data/bench.csv")
    args = p.parse_args()

    path = Path(args.csv_path)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print(f"Error: CSV has no header: {path}", file=sys.stderr)
            return 1
        if "id" not in reader.fieldnames or "label" not in reader.fieldnames:
            print(f"Error: expected columns 'id' and 'label', got: {reader.fieldnames}", file=sys.stderr)
            return 1

        i = 0
        for row in reader:
            sid = (row.get("id") or "").strip()
            label = (row.get("label") or "").strip()
            if not sid and not label:
                continue
            i += 1
            print(f"{i}: {label}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
