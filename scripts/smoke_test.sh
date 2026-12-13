#!/usr/bin/env bash
# Kiểm tra trước khi train thật: 200 câu mỗi tập, 30 bước, đánh giá 100 câu (vài phút trên L4). Kết quả ở exp/smoke/
# (xoá được). Vẫn tải đủ audio họp vì cần data/raw.
#
# Dùng:  bash scripts/smoke_test.sh --hf hoannh2004/vi-spk-data [các tham số khác của qwen3_asr_vi.pipeline]
set -euo pipefail
exec bash "$(dirname "$0")/finetune.sh" --smoke --no-resume "$@"
