import argparse
import io
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from config import OPENSMILE_BIN_PATH, OPENSMILE_CONF_PATH
from encoders.common import EMB_ROOT, PROJECT_ROOT
from torch_pipelines.common.data_utils import load_labels_df

TMP_DIR = PROJECT_ROOT / "internal_data" / "tmp"
MANIFEST_CSV = PROJECT_ROOT / "internal_data" / "manifest.csv"
BENCH_CSV = PROJECT_ROOT / "internal_data" / "bench.csv"

NA_TOKENS = ["?", "??", "unknown", "UNK", "NaN", "nan", "NULL", "null", "None"]


def resolve_conf_root() -> Path:
    base = Path(OPENSMILE_CONF_PATH)
    return base.parents[1] if len(base.parents) >= 2 else base.parent


def resolve_conf_path(conf_arg: Optional[str]) -> Path:
    if not conf_arg:
        return Path(OPENSMILE_CONF_PATH)
    conf_root = resolve_conf_root()
    candidate = Path(conf_arg)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if conf_arg.endswith(".conf"):
        direct = conf_root / conf_arg
        if direct.exists():
            return direct
    direct = conf_root / f"{conf_arg}.conf"
    if direct.exists():
        return direct
    nested = conf_root / conf_arg / f"{Path(conf_arg).name}.conf"
    if nested.exists():
        return nested
    alt = conf_root / conf_arg
    if alt.exists():
        return alt
    raise FileNotFoundError(f"OpenSMILE config not found for config_path={conf_arg} in {conf_root}")


def conf_tag(conf_path: Path) -> str:
    tag = conf_path.stem
    tag = tag.strip("/").strip("\\")
    tag = tag.replace("/", "_").replace("\\", "_")
    tag = tag.replace("..", "")
    return tag or "default"


def _parse_attr_names(lines: list[str]) -> list[str]:
    attrs = []
    for line in lines:
        line = line.strip()
        if not line.lower().startswith("@attribute"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[1].strip().strip('"').strip("'")
        attrs.append(name)
    return attrs


def _to_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    num_cols = {}
    for c in df.columns:
        if str(c).lower() == "name":
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if not s.isna().all():
            num_cols[c] = s
    if not num_cols:
        return pd.DataFrame()
    num_df = pd.DataFrame(num_cols)
    return num_df.dropna(how="all", axis=1)


def parse_arff_vector(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    attrs = _parse_attr_names(lines)

    data_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("@data"):
            data_idx = i
            break

    if data_idx is None:
        df = pd.read_csv(io.StringIO(text), na_values=NA_TOKENS)
    else:
        data_lines = lines[data_idx + 1 :]
        csv_text = "\n".join(data_lines).strip()
        if not csv_text:
            raise ValueError(f"No data rows found in ARFF: {path}")
        if attrs:
            df = pd.read_csv(io.StringIO(csv_text), header=None, names=attrs, na_values=NA_TOKENS)
        else:
            df = pd.read_csv(io.StringIO(csv_text), na_values=NA_TOKENS)

    num_df = _to_numeric_frame(df)
    if num_df.empty:
        raise ValueError(f"No numeric data found in ARFF/CSV: {path}")
    row = num_df.mean(axis=0) if len(num_df) > 1 else num_df.iloc[0]
    return row.fillna(0.0).to_numpy(dtype=np.float32)


def extract_smile_features(
    wav_path: Path,
    conf_path: Path,
    smile_bin: Path,
    tmp_dir: Optional[Path] = None,
    tmp_path: Optional[Path] = None,
    keep_tmp: bool = False,
) -> np.ndarray:
    if tmp_dir is not None:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    if tmp_path is None:
        with tempfile.NamedTemporaryFile(suffix=".arff", delete=False, dir=str(tmp_dir) if tmp_dir else None) as tmp:
            tmp_path = Path(tmp.name)
    else:
        tmp_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(smile_bin), "-C", str(conf_path), "-I", str(wav_path), "-O", str(tmp_path)]
    success = False
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        vec = parse_arff_vector(tmp_path)
        success = True
        return vec
    except subprocess.CalledProcessError as e:
        err = e.stderr.strip() if e.stderr else ""
        raise RuntimeError(f"OpenSMILE failed for {wav_path}: {err or e}") from e
    finally:
        if success and not keep_tmp and tmp_path.exists():
            tmp_path.unlink()


def load_source_df() -> pd.DataFrame:
    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f"manifest.csv not found: {MANIFEST_CSV}")
    df = load_labels_df(str(MANIFEST_CSV))
    if BENCH_CSV.exists():
        bench_df = load_labels_df(str(BENCH_CSV))
        df = pd.concat([df, bench_df], ignore_index=True)
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])
    return df


def load_runtime_config(folder_name: str, conf_arg: Optional[str]) -> dict:
    out_dir = EMB_ROOT / folder_name
    cfg_path = out_dir / "config.json"
    existing_cfg = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            existing_cfg = json.load(f)

    smile_bin = Path(existing_cfg.get("bin_path") or OPENSMILE_BIN_PATH)
    if not smile_bin.exists():
        raise FileNotFoundError(f"OpenSMILE binary not found: {smile_bin}")

    requested_conf = conf_arg or existing_cfg.get("conf_path") or existing_cfg.get("conf_name")
    conf_path = resolve_conf_path(requested_conf)
    if not conf_path.exists():
        raise FileNotFoundError(f"OpenSMILE config not found: {conf_path}")

    return {
        "type": "opensmile",
        "conf_name": conf_tag(conf_path),
        "conf_path": str(conf_path),
        "bin_path": str(smile_bin),
        "feature_dim": existing_cfg.get("feature_dim"),
    }


def create_file_outputs(
    wav_path: str | Path,
    cfg: dict,
    out_dir: Path,
    *,
    base_id: Optional[str] = None,
    label: str = "",
    dataset: str = "",
    origin: str = "",
    skip_existing: bool = False,
) -> tuple[list[Path], int]:
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    sample_id = str(base_id or wav_path.stem)
    out_path = out_dir / f"{sample_id}.pt"
    if skip_existing and out_path.exists():
        return [out_path], 0

    conf_path = Path(cfg["conf_path"])
    smile_bin = Path(cfg["bin_path"])
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = TMP_DIR / f"{sample_id}.arff"
    vec = extract_smile_features(
        wav_path,
        conf_path,
        smile_bin,
        tmp_dir=TMP_DIR,
        tmp_path=tmp_path,
        keep_tmp=False,
    )
    tensor = torch.from_numpy(vec)
    torch.save(
        {
            "feat": tensor,
            "label": label,
            "dataset": dataset,
            "origin": origin,
            "id": sample_id,
        },
        out_path,
    )
    return [out_path], 1


def create_features(folder_name: str, conf_arg: Optional[str]) -> None:
    cfg = load_runtime_config(folder_name, conf_arg)
    out_dir = EMB_ROOT / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_source_df()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    total_written = 0
    total_missing = 0
    total_failed = 0
    feature_dim = None

    for _, row in df.iterrows():
        wav_path = Path(row["filepath"])
        if not wav_path.exists():
            total_missing += 1
            continue
        base_id = row.get("id") or wav_path.stem
        out_path = out_dir / f"{base_id}.pt"
        if out_path.exists():
            if feature_dim is None:
                blob = torch.load(out_path, map_location="cpu")
                feat = blob.get("feat")
                if feat is None:
                    feat = blob.get("emb")
                if feat is not None:
                    feature_dim = int(feat.numel())
            continue

        try:
            paths, written_count = create_file_outputs(
                wav_path,
                cfg,
                out_dir,
                base_id=str(base_id),
                label=row.get("label", ""),
                dataset=row.get("dataset", ""),
                origin=row.get("origin", ""),
                skip_existing=True,
            )
        except Exception as e:
            total_failed += 1
            print(f"[WARN] Failed to extract features for {wav_path}: {e}")
            tmp_path = TMP_DIR / f"{base_id}.arff"
            if tmp_path.exists():
                print(f"[WARN] Kept temp output for inspection: {tmp_path}")
            continue
        total_written += written_count
        if feature_dim is None and paths:
            blob = torch.load(paths[0], map_location="cpu")
            feat = blob.get("feat")
            if feat is None:
                feat = blob.get("emb")
            if feat is not None:
                feature_dim = int(feat.numel())

    cfg["feature_dim"] = feature_dim
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"[INFO] OpenSMILE config: {cfg['conf_path']}")
    print(
        f"[INFO] Wrote {total_written} feature files to {out_dir} "
        f"(missing_audio={total_missing}, failed={total_failed})"
    )


def create_single_file(
    folder_name: str,
    wav_path: str,
    out_dir: str | Path | None = None,
    *,
    conf_arg: Optional[str] = None,
    base_id: Optional[str] = None,
    skip_existing: bool = False,
) -> list[Path]:
    cfg = load_runtime_config(folder_name, conf_arg)
    target_dir = Path(out_dir) if out_dir is not None else EMB_ROOT / folder_name
    out_paths, _ = create_file_outputs(
        wav_path,
        cfg,
        target_dir,
        base_id=base_id,
        skip_existing=skip_existing,
    )
    return out_paths


def parse_args():
    parser = argparse.ArgumentParser(description="Create openSMILE features for manifest+bench samples.")
    parser.add_argument("folder_name", help="Target folder under internal_data/embeddings (e.g., smile_emobase)")
    parser.add_argument(
        "config_path",
        nargs="?",
        default=None,
        help="OpenSMILE config path (absolute or relative to the OpenSMILE config root). Defaults to OPENSMILE_CONF_PATH.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_features(args.folder_name, args.config_path)


if __name__ == "__main__":
    main()
