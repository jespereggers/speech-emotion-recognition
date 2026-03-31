"""Compatibility shim for the renamed torch_pipelines package.

New code should import from ``torch_pipelines``.
"""

from pathlib import Path

from torch_pipelines import *  # noqa: F401,F403

_PIPELINES_DIR = Path(__file__).resolve().parent.parent / "torch_pipelines"
__path__ = [str(_PIPELINES_DIR)]

