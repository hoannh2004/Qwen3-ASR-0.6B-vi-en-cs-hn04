"""Thư mục gốc của repo: nơi có conf/, data/, exp/."""
from __future__ import annotations

import os
from pathlib import Path


def _root() -> Path:
    env = os.environ.get("QWEN3_ASR_VI_ROOT")
    if env:
        return Path(env).resolve()
    repo = Path(__file__).resolve().parents[3]  # src/qwen3_asr_vi/core/paths.py -> repo
    if (repo / "pyproject.toml").exists():
        return repo
    return Path.cwd()  # cài không editable: dùng thư mục hiện tại


ROOT = _root()
