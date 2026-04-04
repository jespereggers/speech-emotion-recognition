import csv
import json
import sys
import hashlib
import re
from pathlib import Path
from collections import defaultdict

from config import MANIFEST_DEFAULT_CONFIG

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_DIR = PROJECT_ROOT / "internal_data"
NORMALIZED_DIR = BASE_DIR / "normalized"
INDEX_CSV = BASE_DIR / "index.csv"
MANIFEST_CSV = BASE_DIR / "manifest.csv"
BENCH_CSV = BASE_DIR / "bench.csv"

DEFAULT_CONFIG = PROJECT_ROOT / MANIFEST_DEFAULT_CONFIG


# Helpers
def norm_dataset_name(dataset: str) -> str:
    return (dataset or "").lower().replace("-", "_")


def stable_bucket(token: str) -> int:
    # Stable cross-run hash (independent of Python hash randomization)
    return int(hashlib.sha1(token.encode("utf-8")).hexdigest()[:12], 16)


def try_base36_bucket(token: str) -> int:
    try:
        return int(token, 36)
    except ValueError:
        return stable_bucket(token)


def extract_speaker_id(dataset: str, origin: str, base_id: str) -> str:
    ds = norm_dataset_name(dataset)
    name = Path(origin or "").name

    if ds == "crema_d":
        m = re.match(r"^(\d+)_", name)
        if m:
            return m.group(1)

    if ds == "ravdess":
        m = re.search(r"Actor_(\d+)", origin or "")
        if m:
            return m.group(1)
        parts = name.split("-")
        if len(parts) >= 7:
            return parts[6].split(".")[0]

    if ds == "tess":
        if "_" in name:
            return name.split("_", 1)[0]  # OAF / YAF

    if ds == "iemocap":
        m = re.match(r"^(Ses\d{2}[FM])_", name)
        if m:
            return m.group(1)

    if ds == "emodb":
        m = re.match(r"^(\d{2})", name)
        if m:
            return m.group(1)

    if ds == "custom":
        m = re.match(r"^(\d+)-", name)
        if m:
            return m.group(1)

    # Unknown speaker extraction for this dataset
    return ""


# Load index.csv -> base_id -> full row
def load_index(index_path: Path):
    id_map = {}
    with index_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base_id = row["id"]
            id_map[base_id] = row
    return id_map


# Load configuration JSON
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
    cfg["SOURCES"] = set(norm_dataset_name(s) for s in cfg.get("SOURCES", []))
    cfg["BENCH_SOURCES"] = set(
        norm_dataset_name(s)
        for s in cfg.get("bench_sources", cfg.get("BENCH_SOURCES", []))
    )
    cfg["LABEL_MAX"] = cfg.get("LABEL_MAX", None)
    cfg["FEATURES"] = set(f.lower() for f in cfg.get("features", cfg.get("FEATURES", [])))
    cfg["BENCH_RATIO"] = float(cfg.get("BENCH_RATIO", 0.10))
    if not (0.0 < cfg["BENCH_RATIO"] < 1.0):
        raise ValueError(f"BENCH_RATIO must be in (0,1), got {cfg['BENCH_RATIO']}")
    if "speaker_disjoint" in cfg["FEATURES"] and "source_disjoint" in cfg["FEATURES"]:
        raise ValueError("speaker_disjoint and source_disjoint cannot be combined")
    if "source_disjoint" in cfg["FEATURES"] and not cfg["BENCH_SOURCES"]:
        raise ValueError("source_disjoint requires BENCH_SOURCES (or bench_sources)")
    if cfg["SOURCES"] and cfg["BENCH_SOURCES"] and not cfg["BENCH_SOURCES"].issubset(cfg["SOURCES"]):
        extra = sorted(cfg["BENCH_SOURCES"] - cfg["SOURCES"])
        raise ValueError(f"BENCH_SOURCES must be a subset of SOURCES; got extra sources: {extra}")

    return cfg


# Partition helpers
def split_by_sample_hash(candidates):
    bench_rows = []
    keep_candidates = []

    for wav_path, base_id, label, base_info, segment_idx in candidates:
        new_id = f"{base_id}_{segment_idx}" if segment_idx else base_id
        if try_base36_bucket(new_id) % 10 == 1:
            bench_rows.append({
                "filepath": str(wav_path),
                "label": label,
                "id": new_id,
                "dataset": base_info["dataset"],
                "origin": base_info["origin"],
            })
        else:
            keep_candidates.append((wav_path, new_id, label, base_info))

    return keep_candidates, bench_rows


def split_by_speaker_disjoint(candidates, bench_ratio: float):
    # dataset -> speaker -> entries
    grouped = defaultdict(lambda: defaultdict(list))
    unknown_speaker_rows = defaultdict(list)
    dataset_totals = defaultdict(int)
    bench_rows = []
    keep_candidates = []

    for wav_path, base_id, label, base_info, segment_idx in candidates:
        new_id = f"{base_id}_{segment_idx}" if segment_idx else base_id
        dataset = base_info["dataset"]
        speaker = extract_speaker_id(dataset, base_info.get("origin", ""), base_id)
        row = (wav_path, new_id, label, base_info, speaker)
        dataset_totals[dataset] += 1
        if speaker:
            grouped[dataset][speaker].append(row)
        else:
            unknown_speaker_rows[dataset].append(row)

    all_datasets = sorted(set(dataset_totals.keys()))
    per_dataset_stats = {}

    for dataset in all_datasets:
        speakers = grouped[dataset]  # dict: speaker -> rows
        unknown_rows = unknown_speaker_rows[dataset]
        total = dataset_totals[dataset]
        target_bench = max(1, int(round(total * bench_ratio))) if total > 0 else 0

        # Deterministic speaker order
        speaker_items = sorted(
            speakers.items(),
            key=lambda kv: stable_bucket(f"{norm_dataset_name(dataset)}::{kv[0]}")
        )

        selected_bench_speakers = set()
        bench_count = 0
        max_select = max(0, len(speaker_items) - 1)  # keep >=1 train speaker when possible

        for speaker, rows in speaker_items:
            if len(selected_bench_speakers) >= max_select:
                break
            if bench_count >= target_bench and selected_bench_speakers:
                break
            selected_bench_speakers.add(speaker)
            bench_count += len(rows)

        if target_bench > 0 and not selected_bench_speakers and max_select > 0 and speaker_items:
            speaker, rows = speaker_items[0]
            selected_bench_speakers.add(speaker)
            bench_count += len(rows)

        bench_speaker_set = set(selected_bench_speakers)
        train_speaker_set = set(speakers.keys()) - bench_speaker_set

        for speaker, rows in speakers.items():
            for wav_path, new_id, label, base_info, _ in rows:
                if speaker in bench_speaker_set:
                    bench_rows.append({
                        "filepath": str(wav_path),
                        "label": label,
                        "id": new_id,
                        "dataset": base_info["dataset"],
                        "origin": base_info["origin"],
                    })
                else:
                    keep_candidates.append((wav_path, new_id, label, base_info))

        # Fallback for unknown speakers: sample-hash split
        unknown_to_bench = 0
        for wav_path, new_id, label, base_info, _ in unknown_rows:
            if try_base36_bucket(new_id) % 10 == 1:
                bench_rows.append({
                    "filepath": str(wav_path),
                    "label": label,
                    "id": new_id,
                    "dataset": base_info["dataset"],
                    "origin": base_info["origin"],
                })
                unknown_to_bench += 1
            else:
                keep_candidates.append((wav_path, new_id, label, base_info))

        per_dataset_stats[dataset] = {
            "total_samples": total,
            "target_bench_samples": target_bench,
            "known_speakers": len(speakers),
            "bench_speakers": len(bench_speaker_set),
            "train_speakers": len(train_speaker_set),
            "speaker_overlap": len(bench_speaker_set & train_speaker_set),
            "bench_samples_real": bench_count + unknown_to_bench,
            "unknown_speaker_samples": len(unknown_rows),
            "unknown_to_bench": unknown_to_bench,
        }

    return keep_candidates, bench_rows, per_dataset_stats


def split_by_source_disjoint(candidates, bench_sources):
    bench_sources = set(norm_dataset_name(s) for s in bench_sources)
    bench_rows = []
    keep_candidates = []
    per_dataset_stats = defaultdict(lambda: {"bench": 0, "train": 0})

    for wav_path, base_id, label, base_info, segment_idx in candidates:
        new_id = f"{base_id}_{segment_idx}" if segment_idx else base_id
        dataset = norm_dataset_name(base_info["dataset"])
        row = {
            "filepath": str(wav_path),
            "label": label,
            "id": new_id,
            "dataset": base_info["dataset"],
            "origin": base_info["origin"],
        }
        if dataset in bench_sources:
            bench_rows.append(row)
            per_dataset_stats[dataset]["bench"] += 1
        else:
            keep_candidates.append((wav_path, new_id, label, base_info))
            per_dataset_stats[dataset]["train"] += 1

    return keep_candidates, bench_rows, dict(per_dataset_stats)


# Build manifest.csv with filters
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
        dataset = norm_dataset_name(base_info["dataset"])

        # FILTER 1: allowed labels
        if config["LABELS"] and label not in config["LABELS"]:
            continue

        # FILTER 2: allowed dataset sources
        if config["SOURCES"] and dataset not in config["SOURCES"]:
            continue

        candidates.append((wav_path, base_id, label, base_info, segment_idx))

    # Partition into bench and remaining
    split_mode = "sample_hash"
    speaker_stats = {}
    source_stats = {}
    if "source_disjoint" in config["FEATURES"]:
        split_mode = "source_disjoint"
        keep_candidates, bench_rows, source_stats = split_by_source_disjoint(
            candidates,
            bench_sources=config["BENCH_SOURCES"],
        )
    elif "speaker_disjoint" in config["FEATURES"]:
        split_mode = "speaker_disjoint"
        keep_candidates, bench_rows, speaker_stats = split_by_speaker_disjoint(
            candidates,
            bench_ratio=config["BENCH_RATIO"],
        )
    else:
        keep_candidates, bench_rows = split_by_sample_hash(candidates)

    if not keep_candidates:
        raise ValueError("Manifest would be empty after splitting; adjust SOURCES/BENCH_SOURCES or split settings")
    if not bench_rows:
        raise ValueError("Bench would be empty after splitting; adjust BENCH_SOURCES or split settings")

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
    if split_mode == "source_disjoint":
        print(
            f"[INFO] Moved {len(bench_rows)} samples to {BENCH_CSV} "
            f"via source-disjoint split (BENCH_SOURCES={sorted(config['BENCH_SOURCES'])})"
        )
        print("[INFO] Source split stats by dataset:")
        for ds in sorted(source_stats.keys()):
            s = source_stats[ds]
            print(f"  {ds}: train={s['train']}, bench={s['bench']}")
    elif split_mode == "speaker_disjoint":
        print(
            f"[INFO] Moved {len(bench_rows)} samples to {BENCH_CSV} "
            f"via speaker-disjoint split (BENCH_RATIO={config['BENCH_RATIO']:.2f})"
        )
        print("[INFO] Speaker split stats by dataset:")
        for ds in sorted(speaker_stats.keys()):
            s = speaker_stats[ds]
            print(
                f"  {ds}: total={s['total_samples']}, target_bench={s['target_bench_samples']}, "
                f"bench_real={s['bench_samples_real']}, speakers={s['known_speakers']}, "
                f"bench_speakers={s['bench_speakers']}, train_speakers={s['train_speakers']}, "
                f"overlap={s['speaker_overlap']}, unknown_speakers_samples={s['unknown_speaker_samples']}"
            )
    else:
        print(f"[INFO] Moved {len(bench_rows)} samples to {BENCH_CSV} via hash%10==1")
    print("[INFO] Included sample counts per emotion:")
    for lab, count in label_counter.items():
        print(f"  {lab}: {count}")


if __name__ == "__main__":
    build_manifest()
