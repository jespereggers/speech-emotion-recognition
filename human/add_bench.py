#!/usr/bin/env python3
import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import random


# This script lives in human/, so the project root is the parent directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_BENCH = PROJECT_ROOT / "internal_data" / "bench.csv"
HUMAN_ROOT = PROJECT_ROOT / "human"


def _read_csv_rows(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"bench.csv not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in: {path}")
    if "label" not in fieldnames or "id" not in fieldnames:
        raise ValueError(f"Expected columns 'id' and 'label' in {path}, got: {fieldnames}")
    return rows, fieldnames


def _write_csv_rows(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _validate_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise ValueError("Name must not be empty.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(
            "Invalid name. Use only letters, numbers, '.', '_' or '-' (must start with letter/number)."
        )
    return name


def _sample_balanced(rows: List[Dict[str, str]], total: int, seed: int) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    by_label: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    labels = sorted(by_label.keys())
    if not labels:
        raise ValueError("No labels found in source CSV.")

    if total <= 0:
        raise ValueError("n must be a positive integer.")

    if total > len(rows):
        raise ValueError(f"Requested {total} samples but source CSV only contains {len(rows)} rows.")

    if total % len(labels) != 0:
        raise ValueError(f"Requested {total} samples, but {total} is not divisible by label count ({len(labels)}): {labels}")
    per_label = total // len(labels)

    avail = {k: len(v) for k, v in by_label.items()}
    max_per = min(avail.values()) if avail else 0
    max_total = max_per * len(labels)
    for lbl in labels:
        if len(by_label[lbl]) < per_label:
            raise ValueError(
                f"Not enough samples for balanced subset of {total} rows. "
                f"Label '{lbl}' has {len(by_label[lbl])} rows but needs {per_label}. "
                f"Max balanced size for this bench.csv is {max_total} ({max_per} per label). "
                f"Counts: {avail}"
            )

    rng = random.Random(seed)
    picked: List[Dict[str, str]] = []
    counts: Dict[str, int] = {}
    for lbl in labels:
        pool = list(by_label[lbl])
        rng.shuffle(pool)
        subset = pool[:per_label]
        picked.extend(subset)
        counts[lbl] = len(subset)

    rng.shuffle(picked)
    return picked, counts


def main() -> int:
    p = argparse.ArgumentParser(description="Create a balanced randomized subset of internal_data/bench.csv for human evaluation.")
    p.add_argument("name", help="Output folder name (stored in human/<name>/bench.csv)")
    p.add_argument("n", type=int, help="Number of rows to sample (must be divisible by the number of labels)")
    args = p.parse_args()

    try:
        name = _validate_name(args.name)
        rows, fieldnames = _read_csv_rows(SOURCE_BENCH)
        seed = int.from_bytes(os.urandom(8), "big")
        subset, counts = _sample_balanced(rows, int(args.n), seed=seed)

        out_path = HUMAN_ROOT / name / "bench.csv"
        _write_csv_rows(out_path, subset, fieldnames)

        print(f"Wrote {len(subset)} rows to {out_path}")
        print(f"Seed: {seed}")
        print("Counts per label:")
        for lbl in sorted(counts.keys()):
            print(f"  {lbl}: {counts[lbl]}")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

