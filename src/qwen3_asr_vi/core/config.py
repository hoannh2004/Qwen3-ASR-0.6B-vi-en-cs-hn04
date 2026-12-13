"""Đọc conf/finetune.yaml và ghi đè từng khoá bằng --set khoá.con=giá_trị."""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, sep, val = item.partition("=")
        if not sep:
            raise SystemExit(f"--set cần dạng khoá=giá_trị: {item!r}")
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.get(p) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:   # gõ sai tên khoá thì báo ngay, không âm thầm bỏ qua
            raise SystemExit(f"--set: không có khoá {key!r} trong {path}")
        node[leaf] = yaml.safe_load(val)
    return cfg
