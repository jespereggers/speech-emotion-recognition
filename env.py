from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv
from functools import lru_cache

@lru_cache(maxsize=1)
def load_project_env() -> None:
    """
    Load .env from project root (parent directory of this file),
    only once per process.
    """
    load_dotenv(".env")
