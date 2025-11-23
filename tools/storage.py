import json
import csv
from pathlib import Path
from typing import Union


def save_json(data: dict, relative_path: Union[str, Path]):
    """
    Save a dictionary as JSON to a project-relative path.
    Example: save_json("internal_data/output.json", {"a": 1})
    """
    project_root = Path(__file__).resolve().parents[1]
    out_path = project_root / relative_path

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    return out_path


def open_json(relative_path: Union[str, Path]) -> dict:
    """
    Load a project-relative JSON or CSV file and return a dict.

    For CSV → returns dict[row_index] = row_dict
    """
    project_root = Path(__file__).resolve().parents[1]
    file_path = project_root / relative_path

    if not file_path.exists():
        print(FileNotFoundError(f"File not found: {file_path}"))
        return {}

    # JSON
    if file_path.suffix.lower() == ".json":
        with file_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    # CSV
    elif file_path.suffix.lower() == ".csv":
        with file_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return {i: row for i, row in enumerate(reader)}

    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
