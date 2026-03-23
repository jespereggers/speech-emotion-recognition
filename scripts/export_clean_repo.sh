#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./scripts/export_clean_repo.sh <destination-dir>

Create a clean copy of the repository for sharing or fresh-machine testing.
The export excludes local datasets, generated experiment artifacts, virtual
environments, and human-study payloads.
EOF
}

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

dest="$1"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "$dest"

rsync -a \
  --exclude='.git/' \
  --exclude='venv/' \
  --exclude='env/' \
  --exclude='.venv/' \
  --exclude='training/' \
  --exclude='internal_data/' \
  --exclude='models/' \
  --exclude='wav2vec2_checkpoints/' \
  --exclude='snapshots/' \
  --exclude='downloads/' \
  --exclude='logs/' \
  --exclude='meta/' \
  --exclude='samples/' \
  --exclude='data/specs/' \
  --exclude='data/labels.csv' \
  --exclude='human/meta.json' \
  --exclude='human/conf_matrix.png' \
  --exclude='human/conf_plot.png' \
  --exclude='human/perf_poly.png' \
  --exclude='human/commentary/*.wav' \
  --exclude='human/*/bench.csv' \
  --exclude='human/*/bench.wav' \
  --exclude='human/*/meta.json' \
  --exclude='human/*/response.json' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*:Zone.Identifier' \
  "$repo_root/" "$dest/"

echo "Exported clean repo copy to: $dest"
