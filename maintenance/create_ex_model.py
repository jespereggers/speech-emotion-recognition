#!/usr/bin/env python3
import argparse
import json
import re
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
INTERNAL_BENCH = PROJECT_ROOT / "internal_data" / "bench.csv"


_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_token(value: str, what: str) -> str:
    value = (value or "").strip()
    if not value:
        raise ValueError(f"{what} must not be empty")
    if "/" in value or "\\" in value:
        raise ValueError(f"{what} must not contain path separators: {value!r}")
    if not _SAFE_NAME_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {what}: {value!r}. Use only letters, numbers, '.', '_' or '-' (must start with letter/number)."
        )
    return value


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Create an external-bench model copy in models/ by duplicating model.pth, meta.json, manifest.csv "
            "from an existing model folder, but replacing bench.csv with internal_data/bench.csv."
        )
    )
    p.add_argument("model_id", help="Existing model folder name in models/")
    p.add_argument("dataset", help="Dataset tag stored into meta.json as external_bench")
    args = p.parse_args()

    try:
        src_id = _validate_token(args.model_id, "model-id")
        dataset = _validate_token(args.dataset, "dataset")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    src_dir = MODELS_DIR / src_id
    if not src_dir.is_dir():
        print(f"Error: model folder not found: {src_dir}", file=sys.stderr)
        return 1

    if not INTERNAL_BENCH.exists():
        print(f"Error: internal bench.csv not found: {INTERNAL_BENCH}", file=sys.stderr)
        return 1

    dest_id = f"ex_{dataset}_{src_id}"
    try:
        _validate_token(dest_id, "derived model-id")
    except Exception as e:
        print(f"Error: derived model-id is invalid: {e}", file=sys.stderr)
        return 2

    dest_dir = MODELS_DIR / dest_id
    if dest_dir.exists():
        print(f"Error: destination already exists: {dest_dir}", file=sys.stderr)
        return 1

    src_model = src_dir / "model.pth"
    src_meta = src_dir / "meta.json"
    src_manifest = src_dir / "manifest.csv"
    for req in (src_model, src_meta, src_manifest):
        if not req.exists():
            print(f"Error: missing required file: {req}", file=sys.stderr)
            return 1

    try:
        meta = json.loads(src_meta.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error: failed to read meta.json: {src_meta}: {e}", file=sys.stderr)
        return 1

    dest_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(src_model, dest_dir / "model.pth")
    shutil.copy2(src_manifest, dest_dir / "manifest.csv")
    shutil.copy2(INTERNAL_BENCH, dest_dir / "bench.csv")

    meta.pop("benchmarks", None)
    meta["external_bench"] = dataset
    meta["model_id"] = dest_id
    meta["artifact_dir"] = f"models/{dest_id}"
    meta["artifact"] = f"models/{dest_id}/model.pth"

    (dest_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Created {dest_dir}")
    print("Files:")
    print(f"  - {dest_dir / 'model.pth'}")
    print(f"  - {dest_dir / 'meta.json'} (benchmarks removed, external_bench={dataset!r})")
    print(f"  - {dest_dir / 'manifest.csv'}")
    print(f"  - {dest_dir / 'bench.csv'} (copied from {INTERNAL_BENCH})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
