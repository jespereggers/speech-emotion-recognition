#!/usr/bin/env python3
import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random


# This script lives in human/, so the project root is the parent directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_MANIFEST = PROJECT_ROOT / "internal_data" / "manifest.csv"
SOURCE_BENCH = PROJECT_ROOT / "internal_data" / "bench.csv"
HUMAN_ROOT = PROJECT_ROOT / "human"
DEFAULT_N = 60


def _read_csv_rows(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in: {path}")
    required = {"filepath", "label", "id", "dataset", "origin"}
    missing = sorted(required - set(fieldnames))
    if missing:
        raise ValueError(f"Expected columns {sorted(required)} in {path}, missing: {missing} (got: {fieldnames})")
    return rows, fieldnames


def _load_source_rows() -> Tuple[List[Dict[str, str]], List[str]]:
    rows_m, fields_m = _read_csv_rows(SOURCE_MANIFEST)
    rows_b, fields_b = _read_csv_rows(SOURCE_BENCH)

    fieldnames = list(fields_m)
    for f in fields_b:
        if f not in fieldnames:
            fieldnames.append(f)

    rows = list(rows_m) + list(rows_b)
    if not rows:
        raise ValueError("No rows found in manifest.csv + bench.csv")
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


def _resolve_index_wav_path(row: Dict[str, str]) -> Optional[Path]:
    """
    Best-effort resolution of the audio path referenced by a manifest/bench row.

    Rows typically contain filepath values like:
      /internal_data/normalized/<id>.wav

    Some CSVs may contain absolute paths from another machine (e.g. /pfs/.../internal_data/...).
    """
    raw = (row.get("filepath") or "").strip()
    sid = (row.get("id") or "").strip()

    candidates: List[Path] = []

    if raw:
        p = Path(raw)
        if p.exists():
            return p

        marker = "/internal_data/"
        idx = raw.find(marker)
        if idx != -1:
            rel = raw[idx + 1 :]  # strip leading '/'
            candidates.append(PROJECT_ROOT / rel)

        if raw.startswith("/"):
            candidates.append(PROJECT_ROOT / raw.lstrip("/"))
        else:
            candidates.append(PROJECT_ROOT / raw)

    if sid:
        candidates.append(PROJECT_ROOT / "internal_data" / "normalized" / f"{sid}.wav")

    for c in candidates:
        if c.exists():
            return c
    return None


def _compute_dataset_targets(total: int, dataset_keys: List[str], capacity: Dict[str, int]) -> Dict[str, int]:
    """
    Allocate an (as-equal-as-possible) integer target count for each dataset key.
    Respects per-dataset capacity. Sum(targets) == total if possible.
    """
    targets = {d: 0 for d in dataset_keys}
    remaining = int(total)
    while remaining > 0:
        progressed = False
        for d in sorted(dataset_keys, key=lambda k: (targets[k], k)):
            if remaining <= 0:
                break
            if targets[d] < int(capacity.get(d, 0)):
                targets[d] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    if remaining != 0:
        raise ValueError(
            f"Not enough dataset capacity to sample {total} rows. "
            f"Got only {total - remaining}. Per-dataset max: {capacity}"
        )
    return targets


def _sample_balanced(rows: List[Dict[str, str]], total: int, seed: int) -> Tuple[
    List[Dict[str, str]],
    Dict[str, int],
    Dict[str, int],
    Dict[str, Dict[str, int]],
    Dict[str, int],
]:
    """
    Sample a human bench that is:
      - strictly balanced across emotions (labels)
      - as balanced as possible across datasets, given availability

    Returns:
      (picked_rows, label_counts, dataset_counts, label_dataset_counts, stats)
    """
    if total <= 0:
        raise ValueError("n must be a positive integer.")

    # De-duplicate by id (avoid playing the exact same clip twice).
    deduped: List[Dict[str, str]] = []
    seen_ids = set()
    dupes = 0
    for row in rows:
        sid = (row.get("id") or "").strip()
        if sid and sid in seen_ids:
            dupes += 1
            continue
        if sid:
            seen_ids.add(sid)
        deduped.append(row)

    # Filter rows whose referenced audio doesn't exist in this workspace.
    usable: List[Dict[str, str]] = []
    missing_audio = 0
    for row in deduped:
        if _resolve_index_wav_path(row) is None:
            missing_audio += 1
            continue
        usable.append(row)

    if total > len(usable):
        raise ValueError(
            f"Requested {total} samples, but only {len(usable)} usable rows remain after filtering "
            f"(missing_audio={missing_audio}, duplicate_ids={dupes})."
        )

    # Group by label + dataset_key.
    by_label_ds: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    ds_key_to_display: Dict[str, str] = {}
    for row in usable:
        label = (row.get("label") or "").strip()
        dataset = (row.get("dataset") or "").strip()
        if not label or not dataset:
            continue
        ds_key = dataset.lower().replace("-", "_")
        ds_key_to_display.setdefault(ds_key, dataset)
        by_label_ds[label][ds_key].append(row)

    labels = sorted(by_label_ds.keys())
    if not labels:
        raise ValueError("No labels found in internal_data/index.csv after filtering.")

    dataset_keys = sorted(ds_key_to_display.keys())
    if not dataset_keys:
        raise ValueError("No datasets found in internal_data/index.csv after filtering.")

    if total % len(labels) != 0:
        raise ValueError(
            f"Requested {total} samples, but {total} is not divisible by label count ({len(labels)}): {labels}"
        )
    per_label = total // len(labels)

    # Ensure each label has enough total samples across all datasets.
    label_capacity = {lbl: sum(len(by_label_ds[lbl].get(ds, [])) for ds in dataset_keys) for lbl in labels}
    for lbl in labels:
        if label_capacity[lbl] < per_label:
            raise ValueError(
                f"Not enough samples to balance emotions. "
                f"Label '{lbl}' has {label_capacity[lbl]} usable rows but needs {per_label}. "
                f"Counts: {label_capacity}"
            )

    # Shuffle pools deterministically.
    rng = random.Random(seed)
    for lbl in labels:
        for ds in dataset_keys:
            rng.shuffle(by_label_ds[lbl][ds])

    # Compute per-dataset maximum achievable count under the per-label quota.
    ds_max = {}
    for ds in dataset_keys:
        max_for_ds = 0
        for lbl in labels:
            max_for_ds += min(len(by_label_ds[lbl].get(ds, [])), per_label)
        ds_max[ds] = max_for_ds

    ds_targets = _compute_dataset_targets(total, dataset_keys, ds_max)

    # Decide per-(label,dataset) targets to keep emotions perfectly balanced and datasets as balanced as possible.
    avail_ld = {lbl: {ds: len(by_label_ds[lbl].get(ds, [])) for ds in dataset_keys} for lbl in labels}
    ld_targets: Dict[str, Dict[str, int]] = {lbl: {ds: 0 for ds in dataset_keys} for lbl in labels}
    ds_assigned = {ds: 0 for ds in dataset_keys}

    base = per_label // len(dataset_keys) if dataset_keys else 0
    for lbl in labels:
        for ds in dataset_keys:
            take = min(base, avail_ld[lbl].get(ds, 0))
            ld_targets[lbl][ds] = take
            ds_assigned[ds] += take

    # Distribute the remaining quota for each label, preferring underrepresented datasets globally and locally.
    for lbl in labels:
        need = per_label - sum(ld_targets[lbl].values())
        if need < 0:
            raise RuntimeError(f"Internal error: over-allocated label '{lbl}'.")
        for _ in range(need):
            candidates = [ds for ds in dataset_keys if ld_targets[lbl][ds] < avail_ld[lbl].get(ds, 0)]
            if not candidates:
                raise ValueError(
                    f"Not enough samples to satisfy per-label quota for '{lbl}'. "
                    f"Needed {per_label}, available per dataset: {avail_ld[lbl]}"
                )

            # Prefer datasets that are still under their global target.
            under = [ds for ds in candidates if ds_assigned[ds] < ds_targets.get(ds, 0)]
            pool = under if under else candidates

            def gdef(ds: str) -> int:
                return int(ds_targets.get(ds, 0)) - int(ds_assigned.get(ds, 0))

            best_def = max(gdef(ds) for ds in pool)
            best = [ds for ds in pool if gdef(ds) == best_def]

            # Tie-break 1: keep this label as even across datasets as possible.
            min_local = min(ld_targets[lbl][ds] for ds in best)
            best = [ds for ds in best if ld_targets[lbl][ds] == min_local]

            # Tie-break 2: prefer more remaining availability for this label.
            max_rem = max(avail_ld[lbl].get(ds, 0) - ld_targets[lbl][ds] for ds in best)
            best = [ds for ds in best if (avail_ld[lbl].get(ds, 0) - ld_targets[lbl][ds]) == max_rem]

            ds = rng.choice(best)
            ld_targets[lbl][ds] += 1
            ds_assigned[ds] += 1

    picked: List[Dict[str, str]] = []
    label_counts: Dict[str, int] = {lbl: 0 for lbl in labels}
    ds_counts: Dict[str, int] = {ds: 0 for ds in dataset_keys}
    label_ds_counts: Dict[str, Dict[str, int]] = {lbl: {ds: 0 for ds in dataset_keys} for lbl in labels}

    # Sample actual rows according to per-(label,dataset) targets.
    for lbl in labels:
        for ds in dataset_keys:
            need = int(ld_targets[lbl][ds])
            if need <= 0:
                continue
            pool = by_label_ds[lbl].get(ds, [])
            if len(pool) < need:
                raise RuntimeError(
                    f"Internal error: expected {need} samples for (label={lbl}, dataset={ds}) "
                    f"but only {len(pool)} are available."
                )
            for _ in range(need):
                row = pool.pop()
                picked.append(row)
                label_counts[lbl] += 1
                ds_counts[ds] += 1
                label_ds_counts[lbl][ds] += 1

    rng.shuffle(picked)

    stats = {
        "missing_audio": missing_audio,
        "duplicate_ids": dupes,
        "usable_rows": len(usable),
        "labels": len(labels),
        "datasets": len(dataset_keys),
    }
    return picked, label_counts, ds_counts, label_ds_counts, stats


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Create a balanced randomized subset of internal_data/manifest.csv + internal_data/bench.csv for human evaluation "
            "(balanced per emotion, and as balanced as possible per dataset)."
        )
    )
    p.add_argument("name", help="Output folder name (stored in human/<name>/bench.csv)")
    args = p.parse_args()

    try:
        name = _validate_name(args.name)
        rows, fieldnames = _load_source_rows()
        seed = int.from_bytes(os.urandom(8), "big")
        subset, label_counts, ds_counts, label_ds_counts, stats = _sample_balanced(rows, int(DEFAULT_N), seed=seed)

        out_path = HUMAN_ROOT / name / "bench.csv"
        _write_csv_rows(out_path, subset, fieldnames)

        print(f"Wrote {len(subset)} rows to {out_path} (n={DEFAULT_N})")
        print(f"Seed: {seed}")
        print("Source: internal_data/manifest.csv + internal_data/bench.csv")
        print(f"Usable rows: {stats['usable_rows']} (missing_audio={stats['missing_audio']}, duplicate_ids={stats['duplicate_ids']})")
        print("Counts per label:")
        for lbl in sorted(label_counts.keys()):
            print(f"  {lbl}: {label_counts[lbl]}")
        print("Counts per dataset:")
        for ds in sorted(ds_counts.keys()):
            print(f"  {ds}: {ds_counts[ds]}")
        print("Counts per (label,dataset):")
        for lbl in sorted(label_ds_counts.keys()):
            parts = ", ".join(f"{ds}={label_ds_counts[lbl][ds]}" for ds in sorted(label_ds_counts[lbl].keys()))
            print(f"  {lbl}: {parts}")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
