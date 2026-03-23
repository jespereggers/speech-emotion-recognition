#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./scripts/smoke_test.sh [target-dir]

Creates a clean copy of the repository, installs Python dependencies in a local
venv, downloads the auto-fetchable datasets, verifies their layouts, builds the
index, runs a small end-to-end training/evaluation cycle, and exits non-zero on
failure.

Environment variables:
  SMOKE_DATASETS    Datasets to fetch (default: "ravdess crema-d emodb")
  SMOKE_MODEL_ID    Model id for the smoke run (default: "smoke_spc_emodb")
  SMOKE_VENV_DIR    Venv path relative to target dir (default: "venv")
EOF
}

TARGET_DIR="${1:-/tmp/vocal-emo-classifiers-smoke}"
SMOKE_DATASETS="${SMOKE_DATASETS:-ravdess crema-d emodb}"
SMOKE_MODEL_ID="${SMOKE_MODEL_ID:-smoke_spc_emodb}"
SMOKE_VENV_DIR="${SMOKE_VENV_DIR:-venv}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "[ERROR] Missing required command: $1" >&2
    exit 1
  }
}

log() {
  printf '[SMOKE] %s\n' "$*"
}

need_cmd bash
need_cmd rsync
need_cmd python3
need_cmd ffmpeg
need_cmd git
need_cmd unzip
need_cmd curl

log "Exporting clean repository copy to $TARGET_DIR"
"$PROJECT_ROOT/scripts/export_clean_repo.sh" "$TARGET_DIR"

cd "$TARGET_DIR"

log "Creating virtual environment"
python3 -m venv "$SMOKE_VENV_DIR"
source "$SMOKE_VENV_DIR/bin/activate"

log "Installing Python dependencies"
pip install --upgrade pip
pip install -r requirements.txt

log "Fetching datasets: $SMOKE_DATASETS"
./scripts/fetch_datasets.sh $SMOKE_DATASETS

log "Verifying fetched dataset layouts"
test -d training/RAVDESS/Actor_01
test -d training/CREMA-D/AudioWAV
test -d training/EmoDB/wav
test -f training/EmoDB/db.emotion.csv

log "Creating global index"
python3 create_index.py

log "Checking whether fetched datasets were indexed"
python3 - <<'PY'
import csv
from collections import Counter

counts = Counter()
with open("internal_data/index.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        counts[row["dataset"]] += 1

print("Indexed dataset counts:", dict(counts))
assert counts["RAVDESS"] > 0, "RAVDESS not indexed"
assert counts["CREMA-D"] > 0, "CREMA-D not indexed"
assert counts["EMODB"] > 0, "EMODB not indexed"
PY

log "Creating an EMODB-only manifest for a small end-to-end smoke run"
python3 create_manifest.py config/emodb.json

log "Generating spectrogram embeddings"
python3 create_emb.py spc spc_default

log "Training smoke model: $SMOKE_MODEL_ID"
python3 train_model.py spc_cnn_gap spc_default "$SMOKE_MODEL_ID"

log "Benchmarking smoke model"
python3 bench.py "$SMOKE_MODEL_ID"

log "Verifying benchmark outputs"
test -f "models/$SMOKE_MODEL_ID/benchmarks.json"
python3 - "$SMOKE_MODEL_ID" <<'PY'
import json
import sys

model_id = sys.argv[1]
with open(f"models/{model_id}/meta.json", encoding="utf-8") as f:
    meta = json.load(f)

acc = meta.get("benchmarks", {}).get("accuracy", {})
assert "overall" in acc, "Missing overall accuracy in benchmark metadata"
print("Smoke benchmark accuracy:", json.dumps(acc, indent=2))
PY

log "Smoke test completed successfully"
