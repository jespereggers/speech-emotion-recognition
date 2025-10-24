import sys
import shutil
from pathlib import Path

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 create_snapshot.py <snap-id>")
        sys.exit(1)

    snap_id = sys.argv[1]

    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "internal_data"
    model_dir = project_root / "models"
    config_file = project_root / "config.py"
    dst_dir = project_root / "snapshots" / snap_id

    if not src_dir.exists():
        print(f"Source folder '{src_dir}' does not exist.")
        sys.exit(1)

    dst_dir.mkdir(parents=True, exist_ok=True)

    # --- copy internal_data files ---
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)

    # --- copy model folder if present ---
    if model_dir.exists() and model_dir.is_dir():
        dst_model_dir = dst_dir / "model"
        dst_model_dir.mkdir(exist_ok=True)
        for item in model_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, dst_model_dir / item.name)
            elif item.is_dir():
                shutil.copytree(item, dst_model_dir / item.name, dirs_exist_ok=True)

    # --- copy config.py into snapshot root if present ---
    if config_file.exists() and config_file.is_file():
        shutil.copy2(config_file, dst_dir / "config.py")

    print(f"Snapshot created in: {dst_dir}")

if __name__ == "__main__":
    main()
