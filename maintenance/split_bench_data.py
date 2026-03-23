"""
Legacy helper retained for older snapshots.

Current experiments should use create_manifest.py, which now owns train/bench
generation and supports both sample-hash and speaker-disjoint splits.
"""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarking.tools import sample_is_bench

project_path = PROJECT_ROOT

MANIFEST = project_path / "internal_data" / "manifest.csv"
TARGET = project_path / "internal_data" / "manifest_bench.csv"
TMP = project_path / "tmp.csv"


def split_up_manifest():
    with MANIFEST.open("r", newline="", encoding="utf-8") as src, \
         TARGET.open("w", newline="", encoding="utf-8") as out, \
         TMP.open("w", newline="", encoding="utf-8") as tmp:

        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError("CSV seems empty or malformed")

        writer_out = csv.DictWriter(out, fieldnames=fieldnames)
        writer_tmp = csv.DictWriter(tmp, fieldnames=fieldnames)
        writer_out.writeheader()
        writer_tmp.writeheader()
        

        for row in reader:
            if row["id"] and sample_is_bench(row["id"]):
                writer_out.writerow(row)   # goes to separate CSV
            else:
                writer_tmp.writerow(row)   # stays in original

    # replace source with filtered tmp
    TMP.replace(MANIFEST)


if __name__ == "__main__":
    split_up_manifest()
