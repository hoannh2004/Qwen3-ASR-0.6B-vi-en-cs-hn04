#!/usr/bin/env bash
# Chạy trọn quy trình (dữ liệu -> train/val/test -> dữ liệu trộn -> train -> đánh giá).
# Mọi tham số chuyển cho python -m qwen3_asr_vi.pipeline (xem --help), ví dụ:
#   bash scripts/finetune.sh --hf hoannh2004/vi-spk-data                  # cần HF_TOKEN
#   bash scripts/finetune.sh --stages train,eval --set optim.epochs=2 --set exp_dir=exp/qwen3_asr_vi_v4
#   nohup setsid bash scripts/finetune.sh --hf hoannh2004/vi-spk-data >/dev/null 2>&1 </dev/null &   # chạy nền (SSH)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$([[ -x .venv/bin/python && -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]] && echo .venv/bin/python || echo python)}
PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m qwen3_asr_vi.pipeline "$@"
