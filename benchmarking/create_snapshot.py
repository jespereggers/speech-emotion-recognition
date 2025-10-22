import sys
import shutil
from pathlib import Path

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 create_snapshot.py <snap-id>")
        sys.exit(1)

    snap_id = sys.argv[1]

    src_dir = Path("internal_data")
    dst_dir = Path("snapshots") / snap_id

    if not src_dir.exists():
        print(f"Source folder '{src_dir}' does not exist.")
        sys.exit(1)

    dst_dir.mkdir(parents=True, exist_ok=True)

    for item in src_dir.iterdir():
        if item.is_file():                # <-- only files
            shutil.copy2(item, dst_dir/item.name)

    print(f"Snapshot created in: {dst_dir}")

if __name__ == "__main__":
    main()
