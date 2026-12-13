# Image fine-tune Qwen3-ASR trên máy có GPU NVIDIA (cần NVIDIA Container Toolkit). Image chỉ chứa code và thư viện;
# dữ liệu, kết quả và cache Hugging Face gắn vào bằng volume.
#
#   docker build -t qwen3-asr-vi .
#   docker run --rm --gpus all --shm-size 8g -e HF_TOKEN -v "$PWD/data:/app/data" -v "$PWD/exp:/app/exp" \
#       -v hf-cache:/cache/huggingface qwen3-asr-vi --hf hoannh2004/vi-spk-data
# Hoặc dùng docker compose (docker-compose.yml).
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HOME=/cache/huggingface QWEN3_ASR_VI_ROOT=/app

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e ".[all]"

COPY conf ./conf
COPY scripts ./scripts
RUN mkdir -p data exp

VOLUME ["/app/data", "/app/exp"]
ENTRYPOINT ["python", "-m", "qwen3_asr_vi.pipeline"]
CMD ["--help"]
