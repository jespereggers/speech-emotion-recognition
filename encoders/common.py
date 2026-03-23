import os
import shutil
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMB_ROOT = PROJECT_ROOT / "internal_data" / "embeddings"
DEFAULT_CFG_ROOT = PROJECT_ROOT / "config" / "embeddings"
INDEX_CSV = PROJECT_ROOT / "internal_data" / "index.csv"


def ensure_embedding_dir(cfg_dir: Path, template_name: str | None = None) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.json"
    if cfg_path.exists() or template_name is None:
        return
    template_path = DEFAULT_CFG_ROOT / f"{template_name}.json"
    if not template_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {cfg_path} and no default template exists at {template_path}"
        )
    shutil.copy2(template_path, cfg_path)


def load_index() -> pd.DataFrame:
    if not INDEX_CSV.exists():
        raise FileNotFoundError(f"Index not found: {INDEX_CSV}")
    df = pd.read_csv(INDEX_CSV)
    if "filepath" not in df.columns:
        df = df.rename(columns={df.columns[0]: "filepath"})
    return df


def resolve_path(p: str) -> Path:
    if os.path.isabs(p):
        if Path(p).exists():
            return Path(p)
        return PROJECT_ROOT / p.lstrip("/")
    return PROJECT_ROOT / p
