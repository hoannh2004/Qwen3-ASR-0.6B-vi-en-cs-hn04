#!/usr/bin/env python3
"""Sinh notebook chạy thử model (notebooks/colab_demo.ipynb): tải file lên, ghi âm, giao diện Gradio.

Notebook không cần clone repo: nhúng nguyên văn qwen3_asr_vi/inference/transcribe.py. Sửa ở đây rồi chạy lại:

    python -m qwen3_asr_vi.notebooks.build_demo
"""
from __future__ import annotations

import json

from qwen3_asr_vi.core.paths import ROOT

BASE_MODEL = "Qwen/Qwen3-ASR-0.6B"
HF_MODEL_REPO = "hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04"
DEMO = ROOT / "src/qwen3_asr_vi/inference/transcribe.py"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def write_notebook(name: str, cells_: list[dict], gpu: str) -> None:
    nb = {"cells": cells_, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": gpu},
                                        "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                        "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = ROOT / "notebooks" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} ô")


def cells() -> list[dict]:
    return [
        md(f"""
# Chạy thử Qwen3-ASR-0.6B tiếng Việt chen tiếng Anh

Model [`{HF_MODEL_REPO}`](https://huggingface.co/{HF_MODEL_REPO}): [`{BASE_MODEL}`](https://huggingface.co/{BASE_MODEL})
fine-tune cho tiếng Việt có chen từ tiếng Anh (GPU, deadline, fine-tuning...). Runtime → Change runtime type → **T4**
(bản miễn phí là đủ), rồi chạy các ô từ trên xuống. Không cần token Hugging Face.

1. Cài `qwen-asr` và nạp model (~1.5 GB).
2. Tải file audio của bạn lên và nhận dạng.
3. Giao diện web (Gradio): tải file lên hoặc ghi âm từ micro, so sánh với model gốc.

*Notebook này được sinh bởi `python -m qwen3_asr_vi.notebooks.build_demo`, đừng sửa trực tiếp ở đây.*
"""),
        md("## 1. Cài đặt và nạp model\n"
           "`qwen-asr` ghim `transformers==4.57.6`, bản này cần `huggingface_hub<1`. Nếu pip báo cần restart thì "
           "Runtime → Restart session rồi chạy tiếp từ ô `%%writefile`."),
        code('!pip -q install -U qwen-asr "huggingface_hub<1"\n!nvidia-smi --query-gpu=name,memory.total --format=csv'),
        code("%%writefile /content/demo.py\n" + DEMO.read_text(encoding="utf-8")),
        code(f"""
import sys
sys.path.insert(0, "/content")
from demo import load, transcribe
MODEL = "{HF_MODEL_REPO}"
asr = load(MODEL)
"""),
        md("## 2. Nhận dạng file của bạn\n"
           "wav, mp3, flac, m4a... bất kỳ tần số lấy mẫu nào; nên dưới 30 giây mỗi file (model train trên câu 0.5-30 s). "
           "`LANGUAGE = \"auto\"` để model tự nhận ngôn ngữ."),
        code("""
from google.colab import files
LANGUAGE = "Vietnamese"   # "Vietnamese", "English" hoặc "auto"
for name in files.upload():
    lang, text = transcribe(asr, name, LANGUAGE)
    print(f"{name} ({lang}): {text}")
"""),
        md("## 3. Giao diện web\n"
           "`COMPARE = True` nạp thêm model gốc để so sánh hai kết quả cạnh nhau. Ghi âm từ micro cần link "
           "`*.gradio.live` (`share=True`) mở trong trình duyệt."),
        code(f"""
from demo import gradio_app
COMPARE = False
models = {{MODEL: asr}}
if COMPARE:
    models["{BASE_MODEL}"] = load("{BASE_MODEL}")
gradio_app(models, share=True)
"""),
    ]


if __name__ == "__main__":
    write_notebook("colab_demo.ipynb", cells(), "T4")
