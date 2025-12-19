#!/usr/bin/env python3
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
HUMAN_DIR = PROJECT_ROOT / "human"


CANONICAL_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def canonicalize_label(raw: str) -> Optional[str]:
    t = _norm_token(raw)
    if not t:
        return None
    if t.startswith("ang"):
        return "angry"
    if t.startswith("disgust"):
        return "disgust"
    if t.startswith("fear"):
        return "fearful"
    if t.startswith("hap"):
        return "happy"
    if t.startswith("neu"):
        return "neutral"
    if t.startswith("sad"):
        return "sad"
    return None


def canonicalize_dataset(raw: str) -> str:
    # For matching only (TESS vs tess, CREMA-D vs crema_d, etc.)
    return _norm_token(raw)


def read_bench_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"bench.csv has no header: {path}")
        required = {"label", "dataset"}
        missing = sorted(required - set(fieldnames))
        if missing:
            raise ValueError(f"bench.csv missing columns {missing}: {path}")
        return list(reader)


def read_response_json(path: Path) -> Dict[str, List[int]]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(blob, dict):
        raise ValueError(f"response.json is not an object: {path}")
    out: Dict[str, List[int]] = {}
    for k, v in blob.items():
        if not isinstance(v, list):
            continue
        idxs: List[int] = []
        for item in v:
            try:
                idxs.append(int(item))
            except Exception:
                continue
        out[str(k)] = idxs
    return out


def build_index_to_pred(response: Dict[str, List[int]]) -> Tuple[Dict[int, str], Dict[str, int]]:
    idx_to_pred: Dict[int, str] = {}
    stats = {
        "unknown_emotion_keys": 0,
        "duplicate_assignments": 0,
    }

    for raw_emotion, idxs in response.items():
        pred = canonicalize_label(raw_emotion)
        if pred is None:
            stats["unknown_emotion_keys"] += 1
            continue
        for i in idxs:
            if i in idx_to_pred:
                stats["duplicate_assignments"] += 1
                continue
            idx_to_pred[i] = pred

    return idx_to_pred, stats


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Aggregate human-study results from human/*/bench.csv + response.json into human/meta.json "
            "(confusion matrix + per-class and overall accuracies)."
        )
    )
    p.add_argument(
        "dataset_pos",
        nargs="?",
        default=None,
        help="Optional dataset filter (e.g., tess). Prefer --dataset; kept for backwards compatibility.",
    )
    p.add_argument("--dataset", default=None, help="Optional dataset filter (e.g., tess). If omitted, uses all datasets.")
    p.add_argument(
        "--person",
        action="append",
        default=None,
        help="Optional participant folder name filter (can be provided multiple times). If omitted, uses all participants.",
    )
    args = p.parse_args()

    if args.dataset and args.dataset_pos and (args.dataset.strip() != args.dataset_pos.strip()):
        print("Error: provide dataset either positionally OR via --dataset (not both).", file=sys.stderr)
        return 2

    dataset_filter_raw = ((args.dataset or args.dataset_pos) or "").strip()
    dataset_filter = canonicalize_dataset(dataset_filter_raw) if dataset_filter_raw else None

    people_raw = [p for p in (args.person or []) if (p or "").strip()]
    people = [p.strip() for p in people_raw]
    people_lc = {p.lower() for p in people}

    if not HUMAN_DIR.exists():
        print(f"Error: human folder not found: {HUMAN_DIR}", file=sys.stderr)
        return 1

    # Only treat folders that look like participant folders (i.e., contain a bench.csv).
    all_participant_dirs = sorted([p for p in HUMAN_DIR.iterdir() if p.is_dir() and (p / "bench.csv").exists()])
    if people_lc:
        participant_dirs = [p for p in all_participant_dirs if p.name.lower() in people_lc]
        excluded_by_person_filter = [p.name for p in all_participant_dirs if p.name.lower() not in people_lc]
    else:
        participant_dirs = list(all_participant_dirs)
        excluded_by_person_filter = []

    if people_lc and not participant_dirs:
        known = sorted([p.name for p in all_participant_dirs])
        print(
            f"Error: no participant folders matched --person={people}. Known participants: {known}",
            file=sys.stderr,
        )
        return 1

    included: List[str] = []
    skipped: Dict[str, str] = {}

    # confusion[true][pred] = count
    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen_true_labels: set[str] = set()
    seen_pred_labels: set[str] = set()

    global_stats = {
        "participants_total": 0,
        "participants_available": len(all_participant_dirs),
        "participants_excluded_by_person_filter": len(excluded_by_person_filter),
        "participants_included": 0,
        "participants_skipped": 0,
        "rows_total": 0,
        "rows_used": 0,
        "predictions_total": 0,
        "predictions_used": 0,
        "missing_predictions": 0,
        "out_of_range_predictions": 0,
        "unknown_true_labels": 0,
        "unknown_pred_labels": 0,
        "unknown_emotion_keys": 0,
        "duplicate_assignments": 0,
    }

    observed_datasets: Dict[str, int] = defaultdict(int)

    for part_dir in participant_dirs:
        global_stats["participants_total"] += 1
        bench_path = part_dir / "bench.csv"
        resp_path = part_dir / "response.json"
        if not bench_path.exists():
            skipped[part_dir.name] = "missing bench.csv"
            global_stats["participants_skipped"] += 1
            continue
        if not resp_path.exists():
            skipped[part_dir.name] = "missing response.json"
            global_stats["participants_skipped"] += 1
            continue

        try:
            bench_rows = read_bench_csv(bench_path)
            response = read_response_json(resp_path)
        except Exception as e:
            skipped[part_dir.name] = f"failed to read inputs: {e}"
            global_stats["participants_skipped"] += 1
            continue

        idx_to_pred, local_stats = build_index_to_pred(response)
        global_stats["unknown_emotion_keys"] += local_stats["unknown_emotion_keys"]
        global_stats["duplicate_assignments"] += local_stats["duplicate_assignments"]

        included.append(part_dir.name)
        global_stats["participants_included"] += 1

        n_rows = len(bench_rows)
        global_stats["rows_total"] += n_rows

        # Pre-compute which indices we consider (dataset filter).
        considered_indices: List[int] = []
        for i, row in enumerate(bench_rows, start=1):
            ds = canonicalize_dataset(row.get("dataset", ""))
            if ds:
                observed_datasets[ds] += 1
            if dataset_filter and ds != dataset_filter:
                continue
            considered_indices.append(i)

        global_stats["rows_used"] += len(considered_indices)
        global_stats["predictions_total"] += len(idx_to_pred)

        # Track out-of-range predictions (for this participant)
        for idx in idx_to_pred.keys():
            if idx < 1 or idx > n_rows:
                global_stats["out_of_range_predictions"] += 1

        for i in considered_indices:
            row = bench_rows[i - 1]
            true_raw = row.get("label", "")
            true = canonicalize_label(true_raw)
            if true is None:
                global_stats["unknown_true_labels"] += 1
                continue
            seen_true_labels.add(true)

            pred = idx_to_pred.get(i)
            if pred is None:
                global_stats["missing_predictions"] += 1
                continue

            if pred not in CANONICAL_LABELS:
                global_stats["unknown_pred_labels"] += 1
                continue

            confusion[true][pred] += 1
            seen_pred_labels.add(pred)
            global_stats["predictions_used"] += 1

    if dataset_filter and dataset_filter not in observed_datasets:
        # Give a friendlier hint if filter doesn't match anything
        known = sorted(observed_datasets.keys())
        print(
            f"Error: dataset filter {dataset_filter_raw!r} did not match any datasets in human benches. "
            f"Known (normalized) datasets: {known}",
            file=sys.stderr,
        )
        return 1

    # Output label set: keep canonical SER labels for comparability.
    labels = list(CANONICAL_LABELS)

    if global_stats["predictions_used"] == 0:
        print("Error: no usable predictions found (no confusion data to write).", file=sys.stderr)
        return 1

    # Fill zeros for missing entries.
    full_cm: Dict[str, Dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, row in confusion.items():
        if t not in full_cm:
            continue
        for pred, cnt in row.items():
            if pred in full_cm[t]:
                full_cm[t][pred] = int(cnt)

    # Per-true-label accuracy (recall-style, consistent with bench.py)
    acc: Dict[str, float] = {}
    correct = 0
    total = 0
    for t in labels:
        row_total = sum(full_cm[t].values())
        correct += full_cm[t].get(t, 0)
        total += row_total
        acc[t] = (full_cm[t].get(t, 0) / row_total) if row_total else 0.0
    acc["overall"] = (correct / total) if total else 0.0

    meta = {
        "type": "human_benchmarks",
        "scope": {
            "dataset_filter": dataset_filter_raw or None,
            "dataset_filter_normalized": dataset_filter or None,
            "person_filter": people or None,
            "note": (
                "If dataset_filter is null, results aggregate across all datasets present in the selected participants' benches. "
                "If person_filter is null, all participants with bench.csv are considered."
            ),
        },
        "participants": {
            "included": included,
            "skipped": skipped,
            "excluded_by_person_filter": excluded_by_person_filter,
        },
        "stats": {
            **global_stats,
            "datasets_observed_normalized": dict(sorted(observed_datasets.items(), key=lambda kv: (-kv[1], kv[0]))),
            "labels": labels,
            "labels_seen_true": sorted(seen_true_labels),
            "labels_seen_pred": sorted(seen_pred_labels),
        },
        "benchmarks": {
            "confusion": full_cm,
            "accuracy": acc,
        },
    }

    out_path = HUMAN_DIR / "meta.json"
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    scope_desc = dataset_filter_raw if dataset_filter_raw else "ALL"
    print(f"Wrote {out_path} (scope={scope_desc})")
    print(json.dumps({"accuracy": acc}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
