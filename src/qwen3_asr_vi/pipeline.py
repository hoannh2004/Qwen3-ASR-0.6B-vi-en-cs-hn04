#!/usr/bin/env python3
"""Chạy trọn quy trình fine-tune bằng một lệnh, giống nhau trên server GPU, Docker, Colab và Kaggle.

Các bước (--stages, mặc định tất cả trừ baseline):
  data      lấy audio và transcript họp về <data-dir>: --hf hoặc --archive   (qwen3_asr_vi.data.fetch);
            bỏ qua nếu không đưa nguồn nào (dùng <data-dir>/raw có sẵn)
  prepare   sinh train/val/test.jsonl, chia theo speaker                     (qwen3_asr_vi.data.prepare)
  mix       tải dữ liệu công khai để trộn vào train và tập dev               (qwen3_asr_vi.data.train_mix)
  baseline  WER của model gốc trên test họp, trước khi train                 (qwen3_asr_vi.evaluation.evaluate)
  train     fine-tune, tự chạy tiếp từ checkpoint mới nhất                   (qwen3_asr_vi.training.train)
  eval      WER trên test họp: model gốc, --compare, final/                  (qwen3_asr_vi.evaluation.evaluate)
  bench     như eval, trên 6 tập test công khai                              (qwen3_asr_vi.data.public, evaluation)

Bước đã xong thì bỏ qua, nên chạy lại cùng lệnh sau khi máy ngắt là chạy tiếp. Không push lên Hugging Face: xem
kết quả rồi chạy qwen3_asr_vi.hub.push. Log của mọi bước ghi thêm vào <exp-dir>/pipeline.log.

Ví dụ:
    python -m qwen3_asr_vi.pipeline --smoke --hf hoannh2004/vi-spk-data      # 200 câu, 30 bước: kiểm tra trước khi train thật
    python -m qwen3_asr_vi.pipeline --hf hoannh2004/vi-spk-data              # train và đánh giá đầy đủ (cần HF_TOKEN)
    python -m qwen3_asr_vi.pipeline --stages train,eval --set optim.epochs=2 --set exp_dir=exp/qwen3_asr_vi_v4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from qwen3_asr_vi.core.paths import ROOT

SRC = Path(__file__).resolve().parent.parent  # thư mục src/: các bước con import được kể cả khi chưa pip install
STAGES = ["data", "prepare", "mix", "baseline", "train", "eval", "bench"]
DEFAULT_STAGES = [s for s in STAGES if s != "baseline"]
SMOKE_STAGES = [s for s in DEFAULT_STAGES if s != "bench"]  # bench tải ~7.5 GB
SMOKE_SET = ["data.mix={meeting: 14, meeting_concat: 3, cv: 2, noise: 0.6}", "data.dev={meeting: Vietnamese, cv: Vietnamese}",
             "data.dev_n=40", "optim.max_steps=30", "eval.steps=15"]


def persistent_root() -> Path | None:
    """Nơi còn giữ được file sau khi phiên hết giờ: Drive trên Colab (nếu đã mount), /kaggle/working trên Kaggle."""
    return next((p for p in (Path("/content/drive/MyDrive"), Path("/kaggle/working")) if p.is_dir()), None)


def run(cmd: list, log: Path) -> None:
    """Chạy một bước trong thư mục repo, in ra màn hình và ghi thêm vào log; lỗi thì dừng cả pipeline."""
    line = " ".join(str(c) for c in cmd)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))}
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TQDM_MININTERVAL", "30")   # log chạy nền không bị đầy thanh tiến độ
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as f:
        def emit(b: bytes) -> None:
            f.write(b)
            f.flush()
            sys.stdout.flush()
            getattr(sys.stdout, "buffer", sys.stdout).write(b)
            sys.stdout.flush()

        emit(f"\n=== {time.strftime('%F %T')}\n$ {line}\n".encode())
        with subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as p:
            while chunk := p.stdout.read1(65536):
                emit(chunk)
    if p.returncode:
        sys.exit(f"lỗi (mã {p.returncode}): {line}")


def train_finished(exp_dir: Path) -> bool:
    """train_done.json của training.train, hoặc dòng [done] trong train.log của các lần train trước khi có file đó."""
    if (exp_dir / "train_done.json").exists():
        return True
    log = exp_dir / "train.log"
    return log.exists() and "[done]" in log.read_text(encoding="utf-8", errors="ignore")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--hf", metavar="REPO", help="dataset Hugging Face chứa vi_spk_data_flac.tar và asr/transcripts.tsv")
    src.add_argument("--archive", type=Path, help="file .tar chứa raw/<spk_id>/... (kèm --transcripts)")
    ap.add_argument("--transcripts", help="transcripts.tsv trong dataset HF hoặc trên máy (mặc định asr/transcripts.tsv trên HF)")
    ap.add_argument("--smoke", action="store_true",
                    help="kiểm tra nhanh: 200 câu mỗi tập, trộn ít nguồn, 30 bước, ghi vào exp/smoke/")
    ap.add_argument("--stages", default=None, help=f"các bước, cách nhau bởi dấu phẩy: {','.join(STAGES)}")
    ap.add_argument("--config", type=Path, default=Path("conf/finetune.yaml"))
    ap.add_argument("--data-dir", type=Path, default=None, help="mặc định data/")
    ap.add_argument("--exp-dir", type=Path, default=None,
                    help="mặc định exp_dir trong config (Colab đã mount Drive: trên Drive, Kaggle: trong /kaggle/working)")
    ap.add_argument("--compare", nargs="*", default=[], metavar="MODEL",
                    help="model thêm vào bảng so sánh (repo HF hoặc thư mục; thư mục không có thì bỏ qua)")
    ap.add_argument("--eval-limit", type=int, default=None, help="số câu test họp, 0 = tất cả (mặc định 2000, 100 khi --smoke)")
    ap.add_argument("--set", action="append", default=[], metavar="KHOÁ=GIÁ_TRỊ", help="ghi đè cấu hình, như training.train")
    ap.add_argument("--no-resume", action="store_true", help="train lại từ đầu, bỏ qua checkpoint trong exp-dir")
    args = ap.parse_args()

    smoke = args.smoke
    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else (
        SMOKE_STAGES if smoke else DEFAULT_STAGES)
    if unknown := set(stages) - set(STAGES):
        sys.exit(f"bước không hợp lệ: {', '.join(sorted(unknown))}")

    # Đường dẫn người dùng đưa vào tính theo thư mục hiện tại; các bước con chạy trong thư mục repo
    config = args.config.resolve() if args.config.exists() else ROOT / args.config
    from qwen3_asr_vi.core.config import load_config  # sau argparse để --help chạy được trước khi cài thư viện
    overrides = (SMOKE_SET if smoke else []) + args.set
    cfg = load_config(config, overrides)

    data = args.data_dir.resolve() if args.data_dir else Path("data")
    suffix = "_smoke" if smoke else ""   # chạy thử không ghi đè dữ liệu của lần train thật
    asr_dir = data / f"asr{suffix}" if smoke or args.data_dir else Path(cfg["data"]["asr_dir"])
    mix_dir = data / f"mix{suffix}" if smoke or args.data_dir else Path(cfg["data"]["mix_dir"])
    if args.exp_dir:
        exp_dir = args.exp_dir.resolve()
    elif smoke:
        exp_dir = ROOT / "exp/smoke"
    elif (root := persistent_root()) and not Path(cfg["exp_dir"]).is_absolute():
        exp_dir = root / Path(cfg["exp_dir"]).name
    else:
        exp_dir = ROOT / cfg["exp_dir"]
    overrides += [f"data.asr_dir={asr_dir}", f"data.mix_dir={mix_dir}", f"exp_dir={exp_dir}"]
    limit = args.eval_limit if args.eval_limit is not None else (100 if smoke else 2000)
    base, log, py = cfg["model"]["pretrained"], exp_dir / "pipeline.log", sys.executable

    def step(module: str, *a) -> None:
        run([py, "-m", f"qwen3_asr_vi.{module}", *a], log)

    def evaluate(out: Path, test: Path, models: list, *a) -> None:
        if (out / "summary.json").exists() and not trained:
            print(f"đã đo: {out / 'summary.json'}")
            return
        step("evaluation.evaluate", "--data", test, "--models", *models, "--out-dir", out, *a)

    print(f"python {sys.version.split()[0]} ({py}), thư mục {ROOT}")
    print(f"bước: {', '.join(stages)} | dữ liệu {data} | kết quả {exp_dir}", flush=True)
    t0 = time.time()
    trained = False   # vừa train xong trong lần chạy này: kết quả đánh giá cũ (nếu có) không còn đúng

    if "data" in stages:
        if args.hf or args.archive:
            source = ["--hf", args.hf] if args.hf else ["--archive", args.archive.resolve()]
            if args.transcripts:
                t = Path(args.transcripts)
                source += ["--transcripts", t.resolve() if t.is_file() else t]
            step("data.fetch", *source, "--out", data)
        elif not (ROOT / data / "raw").is_dir():
            sys.exit(f"không có {data / 'raw'}: thêm --hf REPO hoặc --archive FILE")

    if "prepare" in stages:
        step("data.prepare", "--transcripts", data / "transcripts.tsv", "--raw-dir", data / "raw", "--out-dir", asr_dir,
             "--limit", 200 if smoke else 0)

    if "mix" in stages:
        names = [n for n, h in cfg["data"]["mix"].items() if h != 0] + list(cfg["data"]["dev"] or {})
        names = [n for n in dict.fromkeys(names) if n != "meeting"]
        if names:
            step("data.train_mix", "--meeting", asr_dir / "train.jsonl", "--out", mix_dir, "--sets", *names)

    meeting = [asr_dir / "test.jsonl"]
    if "baseline" in stages:
        evaluate(exp_dir / "eval_base", *meeting, [base], "--train-file", asr_dir / "train.jsonl", "--limit", limit)

    if "train" in stages:
        if train_finished(exp_dir) and not args.no_resume:
            print(f"đã train xong ở {exp_dir} (--no-resume để train lại)")
        else:
            cmd = ["--config", config]
            for o in overrides:
                cmd += ["--set", o]
            step("training.train", *cmd, *(["--no-resume"] if args.no_resume else []))
            if not (exp_dir / "train_done.json").exists():
                sys.exit("train dừng theo max_hours, chưa đủ bước: chạy lại lệnh này để train tiếp rồi đánh giá")
            trained = True

    models = [base, *(m for m in args.compare if Path(m).is_dir() or not Path(m).is_absolute()), exp_dir / "final"]
    if "eval" in stages:
        evaluate(exp_dir / "eval", *meeting, models, "--train-file", asr_dir / "train.jsonl", "--limit", limit)

    if "bench" in stages:
        from qwen3_asr_vi.data.public import LANG
        step("data.public", "--sets", *LANG, "--out", data / "public")
        for name, lang in LANG.items():
            evaluate(exp_dir / "eval_public" / name, data / "public" / name / "test.jsonl", models, "--language", lang,
                     *(["--limit", 100] if smoke else []))

    print(f"\nxong sau {(time.time() - t0) / 60:.1f} phút; kết quả trong {exp_dir}")
    for f in sorted(exp_dir.glob("eval*/**/summary.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            print(f"{f.parent.relative_to(exp_dir).as_posix():24s} {str(r['model'])[-44:]:44s} WER {r['wer']:6.2f}"
                  + (f"  CS-WER {r['cs_wer']:6.2f}" if r.get("cs_wer") is not None else ""))


if __name__ == "__main__":
    main()
