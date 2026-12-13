"""Fine-tune Qwen3-ASR-0.6B cho tiếng Việt chen tiếng Anh (code-switching).

Các gói con, chia theo vai trò:
    core        dùng chung: audio, JSONL, chuẩn hoá text, WER / VI-WER / CS-WER, cấu hình, đường dẫn
    data        transcript, tải dữ liệu họp, train/val/test.jsonl, dữ liệu trộn, tập test công khai
    training    fine-tune (SFT) trộn nhiều nguồn, tăng cường audio
    evaluation  WER/CER của một hoặc nhiều model
    inference   nhận dạng file audio (dòng lệnh) hoặc giao diện web Gradio
    hub         đẩy model và model card lên Hugging Face
    notebooks   sinh notebook Colab
    pipeline    chạy trọn quy trình bằng một lệnh
"""
__version__ = "0.3.0"

import sys as _sys

# Log và thông báo có tiếng Việt: trên Windows, stdout chuyển hướng (CI, pipe, file) mặc định là cp1252 và
# print sẽ lỗi. Chuyển sang UTF-8 khi stream cho phép.
for _s in (_sys.stdout, _sys.stderr):
    if hasattr(_s, "reconfigure") and (getattr(_s, "encoding", "") or "").lower().replace("-", "") != "utf8":
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
