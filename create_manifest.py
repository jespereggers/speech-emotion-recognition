import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_DIR = PROJECT_ROOT / "internal_data"
NORMALIZED_DIR = BASE_DIR / "normalized"
INDEX_CSV = BASE_DIR / "index.csv"
MANIFEST_CSV = BASE_DIR / "manifest.csv"
BENCH_CSV = BASE_DIR / "bench.csv"

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "manifest_default.json"


# ---------------------------------------------------------
# Load index.csv → base_id → full row
# ---------------------------------------------------------
def load_index(index_path: Path):
    id_map = {}
    with index_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base_id = row["id"]
            id_map[base_id] = row
    return id_map


# ---------------------------------------------------------
# Load configuration JSON
# ---------------------------------------------------------
def load_config():
    if len(sys.argv) > 1:
        cfg_path = Path(sys.argv[1])
        print(f"[INFO] Using config file: {cfg_path}")
    else:
        cfg_path = DEFAULT_CONFIG
        print(f"[INFO] No config specified → using default: {cfg_path}")

    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Normalize
    cfg["LABELS"] = set(cfg.get("LABELS", []))
    cfg["SOURCES"] = set(s.lower() for s in cfg.get("SOURCES", []))
    cfg["LABEL_MAX"] = cfg.get("LABEL_MAX", None)
    cfg["FEATURES"] = set(f.lower() for f in cfg.get("features", cfg.get("FEATURES", [])))

    return cfg


# ---------------------------------------------------------
# Build manifest.csv with filters
# ---------------------------------------------------------
def build_manifest():
    config = load_config()
    id_map = load_index(INDEX_CSV)

    # Track how many samples per emotion we already added
    label_counter = defaultdict(int)
    label_caps = {}
    bench_rows = []

    fieldnames = ["filepath", "label", "id", "dataset", "origin"]

    # First pass: collect candidates after label/source filters
    candidates = []

    x = 0

    for wav_path in sorted(NORMALIZED_DIR.glob("*.wav")):
        name = wav_path.name  # e.g. "1ark4e3j.wav" or "1ark4e3j_1.wav"
        stem = wav_path.stem

        # Support both unsegmented ids and segmented ids (id_suffix)
        if "_" in stem:
            base_id, segment_idx = stem.rsplit("_", 1)
        else:
            base_id, segment_idx = stem, None

        if base_id not in id_map:
            print(f"Warning: base id {base_id} not found in index.csv ({name})")
            continue

        base_info = id_map[base_id]

        label = base_info["label"]
        dataset = base_info["dataset"].lower().replace("-", "_")

        # FILTER 1: allowed labels
        if config["LABELS"] and label not in config["LABELS"]:
            continue

        # FILTER 2: allowed dataset sources
        if config["SOURCES"] and dataset not in config["SOURCES"]:
            continue

        x += 1

        candidates.append((wav_path, base_id, label, base_info, segment_idx))
    print(1, x)
    print(2, len(candidates))

    # Partition into bench (10%) and remaining
    keep_candidates = []
    for wav_path, base_id, label, base_info, segment_idx in candidates:
        new_id = f"{base_id}_{segment_idx}" if segment_idx else base_id
        try:
            mod_key = int(new_id, 36)
        except ValueError:
            mod_key = sum(ord(c) for c in new_id)
        if mod_key % 10 == 1:
            bench_rows.append({
                "filepath": str(wav_path),
                "label": label,
                "id": new_id,
                "dataset": base_info["dataset"],
                "origin": base_info["origin"],
            })
        else:
            keep_candidates.append((wav_path, new_id, label, base_info))

    # Determine caps per label on the kept set (LABEL_MAX + optional equalize_emos)
    per_label_counts = defaultdict(int)
    for _, _, label, _ in keep_candidates:
        per_label_counts[label] += 1

    for label, count in per_label_counts.items():
        if config["LABEL_MAX"] is not None:
            label_caps[label] = min(count, config["LABEL_MAX"])
        else:
            label_caps[label] = count

    if "equalize_emos" in config["FEATURES"] and label_caps:
        target = min(label_caps.values())
        label_caps = {lab: target for lab in label_caps}
        print(f"[INFO] equalize_emos enabled → capping each label at {target}")

    with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        for wav_path, new_id, label, base_info in keep_candidates:
            # FILTER 3: cap per label (after possible equalization)
            if label_caps and label_counter[label] >= label_caps[label]:
                continue

            # Passed filters → include
            label_counter[label] += 1

            writer.writerow({
                "filepath": str(wav_path),
                "label": label,
                "id": new_id,
                "dataset": base_info["dataset"],
                "origin": base_info["origin"],
            })

    # Write bench.csv with held-out 10%
    with BENCH_CSV.open("w", encoding="utf-8", newline="") as bench_f:
        writer = csv.DictWriter(bench_f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(bench_rows)

    print(f"[SUCCESS] Manifest created: {MANIFEST_CSV}")
    print(f"[INFO] Moved {len(bench_rows)} samples to {BENCH_CSV} via hash%10==1")
    print("[INFO] Included sample counts per emotion:")
    for lab, count in label_counter.items():
        print(f"  {lab}: {count}")


# ---------------------------------------------------------
if __name__ == "__main__":
    build_manifest()
