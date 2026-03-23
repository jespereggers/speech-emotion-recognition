#!/usr/bin/env python3
import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ensemble.cast_vote import vote

BENCH_CSV = PROJECT_ROOT / "internal_data" / "bench.csv"


def load_bench(n: int):
    rows = []
    with BENCH_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if n is not None and i >= n:
                break
            rows.append(row)
    return rows


def top_two_probs(prob_dict: dict):
    items = sorted(prob_dict.items(), key=lambda kv: kv[1], reverse=True)
    return items[:2]


def main():
    parser = argparse.ArgumentParser(description="Benchmark weighted voter on first N bench samples.")
    parser.add_argument("filter", help="Substring to match model ids")
    parser.add_argument("--n", type=int, default=10, help="Number of bench samples to evaluate")
    args = parser.parse_args()

    bench_rows = load_bench(args.n)
    labels = sorted({row["label"] for row in bench_rows})
    cm = {t: {p: 0 for p in labels} for t in labels}
    if not labels:
        print("No labels found in bench.csv")
        return

    for row in bench_rows:
        sid = row["id"]
        true_lbl = row["label"]
        probs = vote(sid, args.filter)
        if not probs:
            continue
        # use top-2 weighted sum across models already inside vote; here select top-2 and renormalize
        top2 = top_two_probs(probs)
        if not top2:
            continue
        pred_label = top2[0][0]
        if pred_label in labels and true_lbl in labels:
            cm[true_lbl][pred_label] += 1

    # compute per-class accuracy
    acc = {}
    for t in labels:
        row_total = sum(cm[t].values())
        acc[t] = (cm[t][t] / row_total) if row_total else 0.0
    total_preds = sum(sum(cm[t].values()) for t in labels)
    acc["overall"] = (sum(cm[t][t] for t in labels) / total_preds) if total_preds else 0.0

    print("Confusion matrix:")
    for t in labels:
        print(f"{t}: {cm[t]}")
    print("\nAccuracies:")
    for k, v in acc.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
