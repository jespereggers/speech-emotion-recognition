#!/usr/bin/env python3
"""
Generate per-participant metadata (confusion + accuracy) from human/<id>/bench.csv and response.json.
Usage: python3 human/add_meta.py <human-id>
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


HUMAN_DIR = Path(__file__).resolve().parent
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


def read_bench_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            raise ValueError(f"bench.csv has no header: {path}")
        required = {"label"}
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
    parser = argparse.ArgumentParser(description="Create per-human metadata (confusion + accuracy).")
    parser.add_argument("human_id", help="Folder name under human/ containing bench.csv and response.json")
    args = parser.parse_args()

    part_dir = HUMAN_DIR / args.human_id
    bench_path = part_dir / "bench.csv"
    resp_path = part_dir / "response.json"
    if not bench_path.exists():
        print(f"Error: bench.csv not found at {bench_path}", file=sys.stderr)
        return 1
    if not resp_path.exists():
        print(f"Error: response.json not found at {resp_path}", file=sys.stderr)
        return 1

    bench_rows = read_bench_csv(bench_path)
    response = read_response_json(resp_path)
    idx_to_pred, stats = build_index_to_pred(response)

    confusion: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen_true: set[str] = set()
    seen_pred: set[str] = set()

    missing_predictions = 0
    unknown_true = 0
    unknown_pred = 0

    for i, row in enumerate(bench_rows, start=1):
        true = canonicalize_label(row.get("label", ""))
        if true is None:
            unknown_true += 1
            continue
        seen_true.add(true)

        pred = idx_to_pred.get(i)
        if pred is None:
            missing_predictions += 1
            continue
        if pred not in CANONICAL_LABELS:
            unknown_pred += 1
            continue

        confusion[true][pred] += 1
        seen_pred.add(pred)

    labels = list(CANONICAL_LABELS)
    full_cm: Dict[str, Dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for t, row in confusion.items():
        if t not in full_cm:
            continue
        for p, cnt in row.items():
            if p in full_cm[t]:
                full_cm[t][p] = int(cnt)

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
        "type": "human_benchmark",
        "human_id": args.human_id,
        "inputs": {
            "bench_csv": str(bench_path),
            "response_json": str(resp_path),
        },
        "stats": {
            "rows_total": len(bench_rows),
            "predictions_total": len(idx_to_pred),
            "missing_predictions": missing_predictions,
            "unknown_true_labels": unknown_true,
            "unknown_pred_labels": unknown_pred,
            **stats,
            "labels": labels,
            "labels_seen_true": sorted(seen_true),
            "labels_seen_pred": sorted(seen_pred),
        },
        "benchmarks": {
            "confusion": full_cm,
            "accuracy": acc,
        },
    }

    out_path = part_dir / "meta.json"
    out_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps({"accuracy": acc}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
