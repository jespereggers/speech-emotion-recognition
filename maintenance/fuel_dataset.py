#!/usr/bin/env python3
import argparse
import csv
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_wav_path(row):
    """
    Resolve a WAV path from a bench/manifest-style row.

    Supports CSVs created on other machines (e.g. /pfs/.../internal_data/...):
    - if filepath exists as-is -> use it
    - if filepath contains /internal_data/ -> remap to current PROJECT_ROOT/internal_data/...
    - if filepath is relative -> resolve under PROJECT_ROOT
    - fallback: internal_data/normalized/<id>.wav
    """
    raw = (row.get("filepath") or "").strip()
    sid = (row.get("id") or "").strip()

    if raw:
        p = Path(raw)
        if p.is_absolute() and p.exists():
            return p

        marker = "/internal_data/"
        idx = raw.find(marker)
        if idx != -1:
            rel = raw[idx + 1 :]  # drop leading '/'
            cand = PROJECT_ROOT / rel
            if cand.exists():
                return cand

        if not p.is_absolute():
            cand = PROJECT_ROOT / raw.lstrip("/")
            if cand.exists():
                return cand

    if sid:
        cand = PROJECT_ROOT / "internal_data" / "normalized" / f"{sid}.wav"
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not resolve WAV path for row id={sid!r} filepath={raw!r}")


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Copy all WAVs referenced by a bench/manifest-style CSV into a target directory, "
            "and write a CSV copy without the filepath column."
        )
    )
    p.add_argument("out_dir", help="Target directory to store the audio files")
    p.add_argument("csv_path", help="Path to CSV (format like internal_data/bench.csv)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    csv_path = Path(args.csv_path)

    if not csv_path.exists():
        print(f"Error: CSV not found: {csv_path}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames:
            print(f"Error: CSV has no header: {csv_path}", file=sys.stderr)
            return 1

        required = ["filepath", "label", "id", "dataset", "origin"]
        missing = [c for c in required if c not in fieldnames]
        if missing:
            print(f"Error: CSV missing required columns: {missing} (got {fieldnames})", file=sys.stderr)
            return 1

        rows = list(reader)

    if not rows:
        print(f"Error: CSV has no rows: {csv_path}", file=sys.stderr)
        return 1

    copied = 0
    for i, row in enumerate(rows, start=1):
        sid = (row.get("id") or "").strip()
        src = resolve_wav_path(row)

        suffix = src.suffix if src.suffix else ".wav"
        if sid:
            dest = out_dir / f"{sid}{suffix}"
        else:
            dest = out_dir / src.name

        shutil.copy2(src, dest)
        copied += 1

        if i == 1 or i == len(rows) or i % 50 == 0:
            lbl = (row.get("label") or "").strip()
            print(f"[{i}/{len(rows)}] copied {dest.name} ({lbl})")

    # Write CSV copy without filepath column, and strip '/training' from origin.
    out_csv = out_dir / csv_path.name
    out_fields = [c for c in fieldnames if c != "filepath"]

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for row in rows:
            out_row = {k: row.get(k, "") for k in out_fields}
            if "origin" in out_row and out_row["origin"]:
                out_row["origin"] = str(out_row["origin"]).replace("/training", "")
            writer.writerow(out_row)

    print(f"Done. Copied {copied} files to {out_dir}")
    print(f"Wrote CSV copy to {out_csv} (no filepath column; origin without '/training').")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
