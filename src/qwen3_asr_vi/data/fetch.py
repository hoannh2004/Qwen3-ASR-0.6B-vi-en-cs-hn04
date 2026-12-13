#!/usr/bin/env python3
"""Đưa dữ liệu họp về <out>/raw/<spk_id>/*.flac|wav và <out>/transcripts.tsv, ở mọi môi trường.

Nguồn audio:
  --hf REPO       dataset private trên Hugging Face (file vi_spk_data_flac.tar, cùng dữ liệu với campplus-vi-spk).
                  Token lấy từ biến môi trường HF_TOKEN hoặc từ `huggingface-cli login`.
  --archive FILE  file .tar / .tar.gz đã có sẵn (chép từ Drive, ổ cứng...), chứa raw/<spk_id>/...
Transcript (--transcripts): file trong dataset HF (mặc định asr/transcripts.tsv) hoặc đường dẫn trên máy, sinh bằng
data.transcripts.

Không tải lại phần đã có trong <out>.

    python -m qwen3_asr_vi.data.fetch --hf hoannh2004/vi-spk-data
    python -m qwen3_asr_vi.data.fetch --archive /mnt/drive/vi_spk_data_flac.tar --transcripts /mnt/drive/transcripts.tsv
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path

HF_AUDIO = "vi_spk_data_flac.tar"
HF_TRANSCRIPTS = "asr/transcripts.tsv"


def hf_download(repo: str, name: str, tmp: Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=tmp))


def extract(archive: Path, out: Path) -> None:
    """Giải nén vào thư mục tạm rồi mới chuyển sang <out>: bị ngắt giữa chừng thì không để lại raw/ thiếu file."""
    tmp = out / ".extract"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with tarfile.open(archive) as tf:
        tf.extractall(tmp, filter="data")   # chặn đường dẫn thoát ra ngoài
    if not (tmp / "raw").is_dir():
        sys.exit(f"{archive}: không có thư mục raw/")
    for p in tmp.iterdir():
        if not (out / p.name).exists():
            p.rename(out / p.name)
    shutil.rmtree(tmp)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", metavar="REPO", help="dataset Hugging Face, vd hoannh2004/vi-spk-data")
    src.add_argument("--archive", type=Path, help="file .tar/.tar.gz chứa raw/<spk_id>/...")
    ap.add_argument("--transcripts", default=HF_TRANSCRIPTS, help="file trong dataset HF hoặc đường dẫn trên máy")
    ap.add_argument("--out", type=Path, default=Path("data"), help="thư mục đích (mặc định data/)")
    args = ap.parse_args()

    tmp = args.out / ".download"
    if (args.out / "raw").is_dir():
        print(f"audio: đã có {args.out / 'raw'}")
    else:
        archive = args.archive or hf_download(args.hf, HF_AUDIO, tmp)
        extract(archive, args.out)
        print(f"audio: {archive.name} -> {args.out / 'raw'}")

    tsv = args.out / "transcripts.tsv"
    if tsv.exists():
        print(f"transcript: đã có {tsv}")
    else:
        local = Path(args.transcripts)
        if not local.is_file():
            if not args.hf:
                sys.exit(f"không có {tsv}: thêm --transcripts FILE")
            local = hf_download(args.hf, args.transcripts, tmp)
        shutil.copy(local, tsv)
        print(f"transcript: {args.transcripts} -> {tsv}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
