import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_DIR = PROJECT_ROOT / "internal_data"
NORMALIZED_DIR = BASE_DIR / "normalized"
INDEX_CSV = BASE_DIR / "index.csv"
MANIFEST_CSV = BASE_DIR / "manifest.csv"


def load_index(index_path: Path):
    """
    Load index.csv and return a mapping from id -> row info.
    Example row in index.csv:
    filepath,label,id,dataset,origin
    /training/RAVDESS/...wav,happy,1ark4e3j,RAVDESS,/training/RAVDESS/...wav
    """
    id_map = {}
    with index_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base_id = row["id"]  # e.g. "1ark4e3j"
            id_map[base_id] = row
    return id_map


def include_segment(base_info: dict) -> bool:
    """
    Filter function: decide whether a file (by its base index row) should be included.
    """
    allow: bool = True

    if base_info.get("dataset") != "TESS":
        allow = False

    return allow


def build_manifest():
    # 1) Load original index
    id_map = load_index(INDEX_CSV)

    # 2) Prepare manifest.csv writer
    fieldnames = ["filepath", "label", "id", "dataset", "origin"]
    with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        # 3) Iterate over all .wav files in normalized
        for wav_path in sorted(NORMALIZED_DIR.glob("*.wav")):
            name = wav_path.name          # e.g. "1ark4e3j_1.wav"
            stem = wav_path.stem          # e.g. "1ark4e3j_1"

            # split into base id and segment index
            # "1ark4e3j_1" -> base_id = "1ark4e3j", segment_idx = "1"
            if "_" not in stem:
                print(f"Skipping file with unexpected name format: {name}")
                continue

            base_id, segment_idx = stem.rsplit("_", 1)

            if base_id not in id_map:
                print(f"Warning: base id {base_id} not found in index.csv (file {name})")
                continue

            base_info = id_map[base_id]

            # apply filter (e.g. only RAVDESS)
            if not include_segment(base_info):
                continue

            # build new row
            new_id = f"{base_id}_{segment_idx}"  # e.g. "1ark4e3j_1"
            row = {
                "filepath": str(wav_path),        # new normalized path
                "label": base_info["label"],
                "id": new_id,
                "dataset": base_info["dataset"],
                "origin": base_info["origin"],    # original file path
            }

            writer.writerow(row)

    print(f"Manifest written to {MANIFEST_CSV}")


if __name__ == "__main__":
    build_manifest()
