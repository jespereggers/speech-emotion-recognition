#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINING_DIR="$PROJECT_ROOT/training"
DOWNLOADS_DIR="$PROJECT_ROOT/downloads"
KEEP_ARCHIVES=0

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

validate_archive() {
  local archive="$1"
  case "$archive" in
    *.zip)
      need_cmd unzip
      unzip -tq "$archive" >/dev/null 2>&1
      ;;
    *.tar.gz|*.tgz)
      need_cmd tar
      tar -tzf "$archive" >/dev/null 2>&1
      ;;
    *.tar)
      need_cmd tar
      tar -tf "$archive" >/dev/null 2>&1
      ;;
    *)
      return 1
      ;;
  esac
}

download_file() {
  local url="$1"
  local archive="$2"
  local tmp="${archive}.part"
  rm -f "$tmp"
  curl -fL "$url" -o "$tmp"
  mv "$tmp" "$archive"
}

ensure_valid_download() {
  local archive="$1"
  local url="$2"
  local label="$3"

  if [ -f "$archive" ]; then
    if validate_archive "$archive"; then
      log "Reusing cached $label archive at $archive"
      return
    fi
    warn "Cached $label archive is invalid; removing and downloading again."
    rm -f "$archive"
  fi

  log "Downloading $label"
  download_file "$url" "$archive"
  validate_archive "$archive" || die "$label archive download is invalid: $archive"
}

cleanup_archive() {
  local archive="$1"
  if [ "$KEEP_ARCHIVES" -eq 1 ]; then
    return
  fi
  if [ -f "$archive" ]; then
    rm -f "$archive"
    log "Removed cached archive $archive"
  fi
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

fetch_ravdess() {
  local target="$TRAINING_DIR/RAVDESS"
  local archive="$DOWNLOADS_DIR/ravdess_audio_speech.zip"
  local url="https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

  if [ -d "$target/Actor_01" ]; then
    log "RAVDESS already present at $target"
    return
  fi

  need_cmd curl
  ensure_valid_download "$archive" "$url" "RAVDESS"

  local tmp
  tmp="$(mktemp -d)"
  extract_archive "$archive" "$tmp"

  local actor_dir
  actor_dir="$(find "$tmp" -type d -name 'Actor_01' | head -n 1)"
  [ -n "$actor_dir" ] || die "Could not find extracted RAVDESS actor directories"

  mkdir -p "$target"
  find "$(dirname "$actor_dir")" -maxdepth 1 -type d -name 'Actor_*' -exec mv {} "$target/" \;
  rm -rf "$tmp"
  cleanup_archive "$archive"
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
  git lfs version >/dev/null 2>&1 || die "git-lfs is required for CREMA-D. Run: git lfs install"
  if [ ! -d "$target/.git" ]; then
    log "Cloning CREMA-D repository"
    git clone --filter=blob:none --sparse "$repo" "$target"
  else
    log "Reusing existing CREMA-D clone at $target"
  fi

  git -C "$target" sparse-checkout init --cone >/dev/null 2>&1 || true
  git -C "$target" sparse-checkout set AudioWAV

  git -C "$target" lfs install --local >/dev/null 2>&1 || true
  git -C "$target" lfs pull --include="AudioWAV/*"

  log "Installed CREMA-D into $target"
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
  ensure_valid_download "$archive" "$url" "EmoDB"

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
  cleanup_archive "$archive"
  log "Installed EmoDB into $target"
}

usage() {
  cat <<'EOF'
Usage: ./fetch_datasets.sh [--keep-archives] [all|ravdess|crema-d|emodb]...

Examples:
  ./fetch_datasets.sh all
  ./fetch_datasets.sh ravdess crema-d emodb
  ./fetch_datasets.sh --keep-archives all
EOF
}

main() {
  local args=("$@")
  local targets=()

  for arg in "${args[@]}"; do
    case "$arg" in
      -h|--help)
        usage
        exit 0
        ;;
      --keep-archives)
        KEEP_ARCHIVES=1
        ;;
      *)
        targets+=("$arg")
        ;;
    esac
  done

  if [ "${#targets[@]}" -eq 0 ] || [ "${targets[0]}" = "all" ]; then
    targets=(ravdess crema-d emodb)
  fi

  for target in "${targets[@]}"; do
    case "${target,,}" in
      ravdess)
        fetch_ravdess
        ;;
      crema-d|crema_d|cremad)
        fetch_cremad
        ;;
      emodb)
        fetch_emodb
        ;;
      *)
        die "Unknown dataset target: $target"
        ;;
    esac
  done
}

main "$@"
