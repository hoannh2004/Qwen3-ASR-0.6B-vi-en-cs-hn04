"""Đọc/ghi JSONL {"audio", "text", "duration", "utt_id"} dùng ở mọi bước."""
from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict], unit: str = "câu") -> None:
    """Ghi các dòng và in số câu, số giờ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} {unit}, {sum(r['duration'] for r in rows) / 3600:.2f} giờ")
