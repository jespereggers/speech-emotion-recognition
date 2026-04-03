import csv
import json
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
LEGACY_LABELS_PATH = PROJECT_ROOT / "config" / "labels.json"


def _normalize_labels(labels: Iterable[object] | None) -> list[str]:
    seen = set()
    out = []
    if not labels:
        return out
    for raw in labels:
        label = str(raw).strip()
        if not label or label in seen:
            continue
        seen.add(label)
        out.append(label)
    return out


def _load_legacy_labels() -> list[str]:
    if not LEGACY_LABELS_PATH.exists():
        return []
    with LEGACY_LABELS_PATH.open("r", encoding="utf-8") as f:
        blob = json.load(f)
    if isinstance(blob, dict):
        return _normalize_labels(blob.get("labels", []))
    return []


def _load_labels_from_csv(csv_path: Path) -> list[str]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if "label" not in fieldnames:
            return []
        labels = {
            str(row.get("label", "")).strip()
            for row in reader
            if str(row.get("label", "")).strip()
        }
    return sorted(labels)


def _load_labels_from_meta(meta_path: Path) -> list[str]:
    if not meta_path.exists():
        return []
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    training = meta.get("training", {})
    overall = training.get("overall", {})
    if isinstance(overall, dict) and overall:
        return sorted(str(k).strip() for k in overall.keys() if str(k).strip())

    confusion = meta.get("benchmarks", {}).get("confusion", {})
    if isinstance(confusion, dict) and confusion:
        labels = {str(k).strip() for k in confusion.keys() if str(k).strip()}
        for row in confusion.values():
            if isinstance(row, dict):
                labels.update(str(k).strip() for k in row.keys() if str(k).strip())
        return sorted(labels)

    return []


def resolve_label_names(model_id: str, checkpoint: dict | None = None) -> list[str]:
    if isinstance(checkpoint, dict):
        labels = _normalize_labels(checkpoint.get("label_names", []))
        if labels:
            return labels

        label_encoder = checkpoint.get("label_encoder")
        labels = _normalize_labels(getattr(label_encoder, "classes_", []))
        if labels:
            return labels

    model_dir = MODELS_DIR / model_id
    if model_dir.is_dir():
        for path in (
            model_dir / "manifest.csv",
            model_dir / "meta.json",
            model_dir / "bench.csv",
        ):
            if path.suffix == ".csv":
                labels = _load_labels_from_csv(path)
            else:
                labels = _load_labels_from_meta(path)
            if labels:
                return labels

    labels = _load_legacy_labels()
    if labels:
        return labels

    raise ValueError(f"Could not resolve label names for model '{model_id}'")
