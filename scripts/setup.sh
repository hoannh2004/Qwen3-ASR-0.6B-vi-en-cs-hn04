#!/usr/bin/env bash
# Cài môi trường trên Linux / WSL / server GPU:
#   1. tạo virtualenv (mặc định .venv; bỏ qua nếu đang ở trong venv/conda hoặc --no-venv),
#   2. cài PyTorch (CUDA, hoặc --cpu nếu chỉ chạy thử model / đánh giá),
#   3. pip install -e ".[all]".
#
# Dùng:  bash scripts/setup.sh [--cpu] [--no-venv] [--venv DIR] [--python PY]
set -euo pipefail
cd "$(dirname "$0")/.."

CPU=0; USE_VENV=1; VENV=${VENV:-.venv}; PY=${PYTHON:-python3}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) CPU=1 ;;
    --no-venv) USE_VENV=0 ;;
    --venv) VENV=$2; shift ;;
    --python) PY=$2; shift ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "tham số không hợp lệ: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ -n "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]]; then
  USE_VENV=0; PY=python
elif [[ $USE_VENV == 1 ]]; then
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "== tạo virtualenv $VENV ($("$PY" --version))"
    "$PY" -m venv "$VENV"
  fi
  PY="$VENV/bin/python"
fi
"$PY" -m pip install -q --upgrade pip

if "$PY" -c "import torch" 2>/dev/null; then
  echo "== đã có torch $("$PY" -c 'import torch; print(torch.__version__)')"
elif [[ $CPU == 1 ]]; then
  echo "== cài torch (CPU)"
  "$PY" -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
else
  echo "== cài torch"
  "$PY" -m pip install -q torch torchaudio
fi

echo "== cài qwen3_asr_vi"
"$PY" -m pip install -q -e ".[all]"
command -v ffmpeg >/dev/null || echo "!! chưa có ffmpeg: cần cho dữ liệu công khai (data.train_mix, data.public)"

"$PY" -c 'import torch; print(f"== xong: torch {torch.__version__},", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
if [[ $USE_VENV == 1 ]]; then echo "   kích hoạt: source $VENV/bin/activate"; fi
