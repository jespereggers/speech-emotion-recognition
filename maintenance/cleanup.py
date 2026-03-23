"""
Legacy cleanup helper for an older artifact layout.

It is kept for historical workflows and snapshot interpretation, but it is not
part of the recommended current experiment path.
"""

import os
import shutil
from pathlib import Path

project_path = Path(__file__).resolve().parents[1]

REMOVAL_PATHS = [
    "internal_data/",
    "internal_data/normalized/",
    "internal_data/opensmile/",
    "internal_data/opensmile/features/",
    "internal_data/w2v_cache/",
    "internal_data/pooled_attn/",
    "internal_data/",
    "models/"
]


def run(paths: list[str]):
    # Normalize to absolute paths within the project
    abs_paths = [project_path / p for p in paths]
    print([str(p) for p in abs_paths])

    for raw in abs_paths:
        try:
            # If it's a file or a symlink, delete it
            if raw.is_file() or raw.is_symlink():
                try:
                    raw.unlink(missing_ok=True)
                    print(f"Deleted file: {raw}")
                except TypeError:
                    # Fallback for very old Python versions without missing_ok
                    if raw.exists():
                        raw.unlink()
                        print(f"Deleted file: {raw}")
                    else:
                        print(f"File not found (skipped): {raw}")

            # If it's a directory, delete all *files* (not subfolders) contained in it
            elif raw.is_dir():
                for child in raw.iterdir():
                    try:
                        if child.is_file() or child.is_symlink():
                            try:
                                child.unlink(missing_ok=True)
                                print(f"Deleted file in dir: {child}")
                            except TypeError:
                                if child.exists():
                                    child.unlink()
                                    print(f"Deleted file in dir: {child}")
                                else:
                                    print(f"File not found in dir (skipped): {child}")
                        # If it's a folder, leave it as-is
                    except Exception as e:
                        print(f"Failed to delete {child}: {e}")
            else:
                # Path doesn't exist or is a special type
                print(f"Path not found or unsupported: {raw}")
        except Exception as e:
            print(f"Error processing {raw}: {e}")


if __name__ == "__main__":
    run(REMOVAL_PATHS)
