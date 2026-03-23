#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$PROJECT_ROOT/training"
DOWNLOADS_DIR="$PROJECT_ROOT/downloads"

mkdir -p "$TRAINING_DIR" "$DOWNLOADS_DIR"

log() {
  printf '[INFO] %s\n' "$*"
}

warn() {
  printf '[WARN] %s\n' "$*" >&2
}

die() {
  printf '[ERROR] %s\n' "$*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Missing required command: $1"
}

extract_archive() {
  local archive="$1"
  local dest="$2"

  mkdir -p "$dest"
  case "$archive" in
    *.zip)
      need_cmd unzip
      unzip -q "$archive" -d "$dest"
      ;;
    *.tar.gz|*.tgz)
      need_cmd tar
      tar -xzf "$archive" -C "$dest"
      ;;
    *.tar)
      need_cmd tar
      tar -xf "$archive" -C "$dest"
      ;;
    *)
      die "Unsupported archive format: $archive"
      ;;
  esac
}

download_kaggle_archive() {
  local dataset_ref="$1"
  local archive_path="$2"

  need_cmd kaggle

  local tmp_dl
  tmp_dl="$(mktemp -d)"

  if ! kaggle datasets download -d "$dataset_ref" -p "$tmp_dl" >/dev/null 2>&1; then
    rm -rf "$tmp_dl"
    die "Kaggle download failed for $dataset_ref. Ensure kaggle CLI is installed and authenticated."
  fi

  local downloaded
  downloaded="$(find "$tmp_dl" -maxdepth 1 -type f -name '*.zip' | head -n 1)"
  [ -n "$downloaded" ] || die "Kaggle download for $dataset_ref produced no zip archive."

  mkdir -p "$(dirname "$archive_path")"
  mv "$downloaded" "$archive_path"
  rm -rf "$tmp_dl"
}

fetch_ravdess() {
  local target="$TRAINING_DIR/RAVDESS"
  local archive="$DOWNLOADS_DIR/ravdess_audio_speech.zip"
  local url="https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

  if [ -d "$target/Actor_01" ]; then
    log "RAVDESS already present at $target"
    return
  fi

  need_cmd curl
  if [ ! -f "$archive" ]; then
    log "Downloading RAVDESS"
    curl -L "$url" -o "$archive"
  else
    log "Reusing cached RAVDESS archive at $archive"
  fi

  local tmp
  tmp="$(mktemp -d)"
  extract_archive "$archive" "$tmp"

  local actor_dir
  actor_dir="$(find "$tmp" -type d -name 'Actor_01' | head -n 1)"
  [ -n "$actor_dir" ] || die "Could not find extracted RAVDESS actor directories"

  mkdir -p "$target"
  find "$(dirname "$actor_dir")" -maxdepth 1 -type d -name 'Actor_*' -exec mv {} "$target/" \;
  rm -rf "$tmp"
  log "Installed RAVDESS into $target"
}

fetch_cremad() {
  local target="$TRAINING_DIR/CREMA-D"
  local repo="https://github.com/CheyneyComputerScience/CREMA-D.git"

  if [ -d "$target/AudioWAV" ]; then
    log "CREMA-D already present at $target"
    return
  fi

  need_cmd git
  if [ ! -d "$target/.git" ]; then
    log "Cloning CREMA-D repository"
    git clone --filter=blob:none --sparse "$repo" "$target"
  else
    log "Reusing existing CREMA-D clone at $target"
  fi

  git -C "$target" sparse-checkout init --cone >/dev/null 2>&1 || true
  git -C "$target" sparse-checkout set AudioWAV

  if git lfs version >/dev/null 2>&1; then
    git -C "$target" lfs install --local >/dev/null 2>&1 || true
    git -C "$target" lfs pull --include="AudioWAV/*"
  else
    warn "git-lfs not available. CREMA-D clone exists, but AudioWAV payload may be incomplete."
  fi

  log "Installed CREMA-D into $target"
}

fetch_tess() {
  local target="$TRAINING_DIR/TESS"
  local archive="${TESS_ARCHIVE:-$DOWNLOADS_DIR/TESS.zip}"
  local kaggle_ref="${TESS_KAGGLE_DATASET:-ejlok1/toronto-emotional-speech-set-tess}"

  if [ -d "$target" ] && find "$target" -type f -name '*.wav' | grep -q .; then
    log "TESS already present at $target"
    return
  fi

  if [ ! -f "$archive" ]; then
    if command -v kaggle >/dev/null 2>&1; then
      log "Downloading TESS via Kaggle dataset: $kaggle_ref"
      download_kaggle_archive "$kaggle_ref" "$archive"
    else
      warn "TESS archive not found. Set TESS_ARCHIVE=/path/to/TESS.zip and rerun, or install/authenticate kaggle CLI."
      warn "Suggested Kaggle dataset: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess"
      warn "Official source: https://utoronto.scholaris.ca/collections/036db644-9790-4ed0-90cc-be1dfb8a4b66"
      return
    fi
  fi

  mkdir -p "$target"
  extract_archive "$archive" "$target"
  log "Installed TESS into $target"
}

fetch_iemocap() {
  local target="$TRAINING_DIR/IEMOCAP"
  local archive="${IEMOCAP_ARCHIVE:-$DOWNLOADS_DIR/IEMOCAP_full_release.zip}"
  local kaggle_ref="${IEMOCAP_KAGGLE_DATASET:-sangayb/iemocap}"

  if [ -d "$target/Session1" ]; then
    log "IEMOCAP already present at $target"
    return
  fi

  if [ ! -f "$archive" ]; then
    if command -v kaggle >/dev/null 2>&1; then
      log "Downloading IEMOCAP via Kaggle dataset: $kaggle_ref"
      download_kaggle_archive "$kaggle_ref" "$archive"
    else
      warn "IEMOCAP archive not found. Set IEMOCAP_ARCHIVE=/path/to/IEMOCAP_full_release.zip and rerun, or install/authenticate kaggle CLI."
      warn "Suggested Kaggle dataset: https://www.kaggle.com/datasets/sangayb/iemocap/data"
      warn "Official source: https://sail.usc.edu/iemocap/"
      return
    fi
  fi

  local tmp
  tmp="$(mktemp -d)"
  extract_archive "$archive" "$tmp"

  local session_dir
  session_dir="$(find "$tmp" -type d -name 'Session1' | head -n 1)"
  [ -n "$session_dir" ] || die "Could not find Session1 in extracted IEMOCAP archive"

  mkdir -p "$target"
  find "$(dirname "$session_dir")" -maxdepth 1 -type d -name 'Session*' -exec mv {} "$target/" \;
  rm -rf "$tmp"
  log "Installed IEMOCAP into $target"
}

generate_emodb_csv() {
  local emodb_root="$1"
  python3 - "$emodb_root" <<'PY'
import csv
import os
import re
import sys

root = sys.argv[1]
wav_dir = os.path.join(root, "wav")
csv_path = os.path.join(root, "db.emotion.csv")
mapping = {
    "A": "fear",
    "E": "disgust",
    "F": "happiness",
    "L": "boredom",
    "N": "neutral",
    "T": "sadness",
    "W": "anger",
}

rows = []
for name in sorted(os.listdir(wav_dir)):
    if not name.lower().endswith(".wav"):
        continue
    match = re.match(r"^\d{2}[ab]\d{2}([A-Z])[a-z]\.wav$", name, re.IGNORECASE)
    if not match:
        continue
    emotion = mapping.get(match.group(1).upper())
    if not emotion:
        continue
    rows.append({
        "file": f"wav/{name}",
        "emotion": emotion,
        "emotion.confidence": "",
        "emotion.naturalness": "",
    })

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["file", "emotion", "emotion.confidence", "emotion.naturalness"],
    )
    writer.writeheader()
    writer.writerows(rows)
PY
}

fetch_emodb() {
  local target="$TRAINING_DIR/EmoDB"
  local archive="$DOWNLOADS_DIR/emodb.zip"
  local url="http://emodb.bilderbar.info/download/download.zip"

  if [ -f "$target/db.emotion.csv" ] && [ -d "$target/wav" ]; then
    log "EmoDB already present at $target"
    return
  fi

  need_cmd curl
  if [ ! -f "$archive" ]; then
    log "Downloading EmoDB"
    curl -L "$url" -o "$archive"
  else
    log "Reusing cached EmoDB archive at $archive"
  fi

  local tmp
  tmp="$(mktemp -d)"
  extract_archive "$archive" "$tmp"

  mkdir -p "$target/wav"
  find "$tmp" -type f -iname '*.wav' -exec cp {} "$target/wav/" \;

  local db_yaml
  db_yaml="$(find "$tmp" -type f -name 'db.yaml' | head -n 1 || true)"
  if [ -n "$db_yaml" ]; then
    cp "$db_yaml" "$target/db.yaml"
  fi

  local docs_dir
  docs_dir="$(find "$tmp" -type d -name 'docs' | head -n 1 || true)"
  if [ -n "$docs_dir" ]; then
    mkdir -p "$target/docs"
    cp -R "$docs_dir/." "$target/docs/"
  fi

  generate_emodb_csv "$target"
  rm -rf "$tmp"
  log "Installed EmoDB into $target"
}

fetch_custom() {
  mkdir -p "$TRAINING_DIR/custom"
  warn "custom is user-supplied and is not fetched automatically."
}

usage() {
  cat <<'EOF'
Usage: ./scripts/fetch_datasets.sh [all|ravdess|crema-d|tess|iemocap|emodb|custom]...

Examples:
  ./scripts/fetch_datasets.sh all
  ./scripts/fetch_datasets.sh ravdess crema-d emodb
  TESS_ARCHIVE=/path/to/TESS.zip ./scripts/fetch_datasets.sh tess
  IEMOCAP_ARCHIVE=/path/to/IEMOCAP_full_release.zip ./scripts/fetch_datasets.sh iemocap
  TESS_KAGGLE_DATASET=ejlok1/toronto-emotional-speech-set-tess ./scripts/fetch_datasets.sh tess
  IEMOCAP_KAGGLE_DATASET=sangayb/iemocap ./scripts/fetch_datasets.sh iemocap
EOF
}

main() {
  if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
  fi

  local targets=("$@")
  if [ "${#targets[@]}" -eq 0 ] || [ "${targets[0]}" = "all" ]; then
    targets=(ravdess crema-d tess iemocap emodb custom)
  fi

  for target in "${targets[@]}"; do
    case "${target,,}" in
      ravdess)
        fetch_ravdess
        ;;
      crema-d|crema_d|cremad)
        fetch_cremad
        ;;
      tess)
        fetch_tess
        ;;
      iemocap)
        fetch_iemocap
        ;;
      emodb)
        fetch_emodb
        ;;
      custom)
        fetch_custom
        ;;
      *)
        die "Unknown dataset target: $target"
        ;;
    esac
  done
}

main "$@"
