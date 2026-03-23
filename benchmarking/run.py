"""
Legacy benchmark runner kept for older SERM-style workflows.

Current experiments should use bench.py together with model-local bench.csv and
meta.json.
"""

import csv
import json
import os
import random
from pathlib import Path
from datetime import datetime
from typing import Any, Dict

import sys
sys.path.append(".")

project_path = __file__.rsplit("/",2)[0]

from predict_rf_model import run as run_rf
from predict_serm_w2v_aap import run as run_aap
from predict_serm_w2v_sp import run as run_sp
from predict_serm_w2v_attn import run as run_attn
from predict_serm_w2v_attn_nca_rf import run as run_attn_nca_rf
from predict_serm_spec_attn_nca_rf import run as run_spec_attn_nca_rf
from predict_openai import run as run_openai  # new

from config import MODELS_TO_BENCH

# Project paths
project_path = Path(__file__).resolve().parents[1]
CSV_PATH   = project_path / "internal_data" / "manifest_bench.csv"
CACHE_PATH = project_path / "internal_data" / "results_cache.json"
FAIL_LOG   = project_path / "internal_data" / "run_failures.log"

# Models to run: key -> callable (kept your naming)
models = {
    "rf_model": run_rf,
    "serm_w2v_aap": run_aap,
    "serm_w2v_sp": run_sp,
    "serm_w2v_attn": run_attn,
    "serm_w2v_attn_nca_rf": run_attn_nca_rf,
    "serm_spec_attn_nca_rf": run_spec_attn_nca_rf,
    "openai": run_openai,  # new
}

MAX_OPENAI_CALLS = 0

openai_cnt = 0


def get_openai_allowed(files_total: int) -> bool:
    global openai_cnt

    if openai_cnt >= MAX_OPENAI_CALLS:
        return False

    if files_total < MAX_OPENAI_CALLS:
        openai_cnt += 1
        return True

    p: float = MAX_OPENAI_CALLS / files_total

    if (random.random() < p):
        openai_cnt += 1
        return True

    return False

def save_cache_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)  # atomic on most OSes


def _basename(p: str) -> str:
    return Path(p).name


def _migrate_cache_schema(data: dict) -> dict:
    """
    Migrate:
      - keys that are full paths -> basenames (id)
      - single-value entries -> {"rf_model": value}
      - 'rf' -> 'rf_model'
    If multiple full paths map to the same basename, the first wins; non-conflicting
    model keys from later entries are merged.
    """
    migrated = {}
    changed = False

    for k, v in list(data.items()):
        new_key = _basename(k)
        if new_key != k:
            changed = True

        if isinstance(v, dict):
            entry = dict(v)
            if "rf" in entry and "rf_model" not in entry:
                entry["rf_model"] = entry.pop("rf")
                changed = True
        else:
            entry = {"rf_model": v}
            changed = True

        if new_key not in migrated:
            migrated[new_key] = entry
        else:
            # merge non-conflicting model keys
            for mk, mv in entry.items():
                if mk not in migrated[new_key]:
                    migrated[new_key][mk] = mv
                    changed = True

    return migrated, changed


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        backup = path.with_suffix(".corrupt.json")
        try:
            path.replace(backup)
        except Exception:
            pass
        print(f"[WARN] Cache was corrupt. Backed up to: {backup}")
        return {}

    data, changed = _migrate_cache_schema(data)
    if changed:
        save_cache_atomic(path, data)
        print("[INFO] Migrated cache to basename keys and multi-model schema.")
    return data


def log_failure(src_path: str, file_id: str, model_key: str, reason: str) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    with FAIL_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {model_key} id={file_id} src={src_path}: {reason}\n")


def _is_valid_result(res: Any) -> bool:
    """
    Minimal validator: expect a dict with at least one numeric value.
    This is model-agnostic and works with your predictors' return types.
    """
    if not isinstance(res, dict):
        return False
    if not res:
        return False
    try:
        # At least one key with a finite numeric value
        for v in res.values():
            if isinstance(v, (int, float)):
                return True
    except Exception:
        return False
    return False


def _count_csv_rows(csv_path: Path) -> int:
    """Total number of data rows (after header) for get_openai_allowed."""
    total = 0
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader, None)  # header if present
        for _ in reader:
            total += 1
    return total


def main():
    global openai_cnt
    openai_cnt = 0

    # clear models to bench
    for model_id in list(models.keys()):
        if not model_id in MODELS_TO_BENCH:
            models.pop(model_id)

    results: Dict[str, Dict[str, Any]] = load_cache(CACHE_PATH)  # id -> {model_key: result}
    new_ok = 0
    skipped_full = 0
    failures = 0
    seen_ids = set()

    files_total = _count_csv_rows(CSV_PATH)

    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)  # skip header if present

        for row in reader:
            # Ensure leading "/" for your existing predictors
            csv_path = "/" + row[0].lstrip("/")
            file_id = row[2]#_basename(csv_path)

            if file_id in seen_ids:
                print(f"[WARN] Duplicate id in CSV: {file_id} (basename-only cache will merge).")
            else:
                seen_ids.add(file_id)

            entry = results.get(file_id, {})

            # If all models present, skip
            if all(k in entry for k in models.keys()):
                skipped_full += 1
                continue

            # Run only missing models
            for key, fn in models.items():
                if key in entry:
                    continue

                print("=== ", key, " ===")

                # Gate OpenAI calls
                if key == "openai":
                    try:
                        allowed = get_openai_allowed(files_total)
                    except Exception as e:
                        failures += 1
                        log_failure(csv_path, file_id, key, f"allow-check failed: {repr(e)}")
                        print(f"[SKIP] {key}: {file_id} -> allow-check failed: {e}")
                        continue

                    if not allowed:
                        print(f"[SKIP] {key}: {file_id} -> not allowed by policy")
                        continue

                # Execute the model
                try:
                    res = fn(csv_path)
                    if not _is_valid_result(res):
                        failures += 1
                        log_failure(csv_path, file_id, key, "invalid result")
                        print(f"[SKIP] {key}: {file_id} -> invalid result")
                        continue

                    entry[key] = res
                    results[file_id] = entry
                    save_cache_atomic(CACHE_PATH, results)  # persist after each success
                    new_ok += 1
                    print(f"[OK] {key}: {file_id}")

                except Exception as e:
                    failures += 1
                    log_failure(csv_path, file_id, key, repr(e))
                    print(f"[SKIP] {key}: {file_id} -> {e}")

    print(
        f"\nDone. New successful model calls: {new_ok}, "
        f"fully cached files skipped: {skipped_full}, failures: {failures}."
    )
    return results


if __name__ == "__main__":
    main()
