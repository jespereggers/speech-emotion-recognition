#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def rename_model(old_id: str, new_id: str):
    src_dir = MODELS_DIR / old_id
    dst_dir = MODELS_DIR / new_id
    if not src_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {src_dir}")
    if dst_dir.exists():
        raise FileExistsError(f"Target model directory already exists: {dst_dir}")

    # Move directory
    shutil.move(str(src_dir), str(dst_dir))

    # Update meta.json if present
    meta_path = dst_dir / "meta.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["model_id"] = new_id
        # keep artifact paths consistent if they reference the model_id
        if "artifact_dir" in meta:
            meta["artifact_dir"] = str(dst_dir.relative_to(PROJECT_ROOT))
        if "artifact" in meta:
            try:
                # if artifact points inside models/<old_id>/..., rewrite it
                art_path = Path(meta["artifact"])
                if not art_path.is_absolute() and old_id in art_path.parts:
                    parts = list(art_path.parts)
                    parts = [new_id if p == old_id else p for p in parts]
                    meta["artifact"] = str(Path(*parts))
            except Exception:
                pass
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Renamed model {old_id} -> {new_id}")


def main():
    parser = argparse.ArgumentParser(description="Rename a model folder and update meta.json.")
    parser.add_argument("current_name", help="Existing model id (folder under models/)")
    parser.add_argument("new_name", help="New model id")
    args = parser.parse_args()
    rename_model(args.current_name, args.new_name)


if __name__ == "__main__":
    main()
