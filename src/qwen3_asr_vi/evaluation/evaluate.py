#!/usr/bin/env python3
"""WER/CER của một hoặc nhiều model Qwen3-ASR trên JSONL của data.prepare / data.public (model gốc và bản fine-tune).

Text được chuẩn hoá trước khi tính (NFC, chữ thường, bỏ dấu câu, số viết bằng chữ số đổi sang chữ: core.text.norm_wer);
wer_raw là WER khi không đổi số (cách tính của bản v1). Tiếng Việt có thêm vi_wer (lỗi trên từ tiếng Việt) và cs_wer
(lỗi trên từ tiếng Anh chen vào), xem core.metrics. Nếu cho --train-file, in thêm WER trên tập
con các câu có text không xuất hiện trong train (đo khả năng tổng quát, không phải học thuộc).
Kết quả từng câu ghi ra <out-dir>/<tên model>.tsv (utt_id, ref, hyp).

    python -m qwen3_asr_vi.evaluation.evaluate --data data/asr/test.jsonl --train-file data/asr/train.jsonl \\
        --models Qwen/Qwen3-ASR-0.6B exp/qwen3_asr_vi_v3/final --out-dir exp/qwen3_asr_vi_v3/eval
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import jiwer
import soundfile as sf
import torch

from qwen3_asr_vi.core.jsonl import read_jsonl
from qwen3_asr_vi.core.metrics import lang_errors
from qwen3_asr_vi.core.text import norm_text, norm_wer, transcript


def load_rows(path: Path) -> list[dict]:
    return [{**r, "ref": transcript(r["text"])} for r in read_jsonl(path)]


def pick_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def score(refs: list[str], hyps: list[str], language: str | None = "Vietnamese") -> tuple[float, float]:
    norm = (lambda x: norm_wer(x, language)) if language else norm_text
    pairs = [(norm(r), norm(h)) for r, h in zip(refs, hyps) if norm(r)]
    r, h = [p[0] for p in pairs], [p[1] for p in pairs]
    return 100 * jiwer.wer(r, h), 100 * jiwer.cer(r, h)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True, help="repo HF hoặc thư mục checkpoint")
    ap.add_argument("--train-file", type=Path, help="để tách tập con câu chưa thấy khi train")
    ap.add_argument("--out-dir", type=Path, default=Path("exp/qwen3_asr_vi_v3/eval"))
    ap.add_argument("--language", default="Vietnamese", help='"auto": để model tự nhận dạng ngôn ngữ')
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy ngẫu nhiên N câu (seed 0, giống nhau giữa các model)")
    ap.add_argument("--tok-per-sec", type=float, default=10.0,
                    help="giới hạn token sinh ra theo độ dài audio (chặn vòng lặp); 0: luôn 256 token như v1")
    args = ap.parse_args()

    from qwen_asr import Qwen3ASRModel

    rows = load_rows(args.data)
    if 0 < args.limit < len(rows):
        rows = random.Random(0).sample(rows, args.limit)
    rows.sort(key=lambda r: r.get("duration", 0))  # batch các câu dài gần nhau
    seen = {norm_text(r["ref"]) for r in load_rows(args.train_file)} if args.train_file else set()
    unseen = [i for i, r in enumerate(rows) if norm_text(r["ref"]) not in seen]
    lang = None if args.language == "auto" else args.language
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for m in args.models:
        asr = Qwen3ASRModel.from_pretrained(m, dtype=pick_dtype(),
                                            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                                            max_inference_batch_size=args.batch_size, max_new_tokens=256)
        hyps, t0 = [], time.time()
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            audio = [sf.read(r["audio"], dtype="float32") for r in batch]
            if args.tok_per_sec > 0:
                longest = max(len(a) / sr for a, sr in audio)
                asr.max_new_tokens = min(256, int(args.tok_per_sec * longest + 16))
            out = asr.transcribe(audio=[(a, sr) for a, sr in audio], language=lang)
            hyps += [o.text for o in out]
            print(f"\r{m}: {len(hyps)}/{len(rows)}", end="", flush=True)
        elapsed = time.time() - t0
        refs = [r["ref"] for r in rows]
        norm_lang = lang or "Vietnamese"
        wer, cer = score(refs, hyps, norm_lang)
        wer_raw, _ = score(refs, hyps, None)
        line = {"model": m, "n": len(rows), "wer": round(wer, 2), "cer": round(cer, 2), "wer_raw": round(wer_raw, 2),
                "rtf": round(elapsed / max(sum(r.get("duration", 0) for r in rows), 1e-9), 4)}
        if norm_lang == "Vietnamese":
            line.update(lang_errors([norm_wer(r, norm_lang) for r in refs], [norm_wer(h, norm_lang) for h in hyps]))
        if seen:
            uw, uc = score([refs[i] for i in unseen], [hyps[i] for i in unseen], norm_lang)
            line.update(n_unseen=len(unseen), wer_unseen=round(uw, 2), cer_unseen=round(uc, 2))
        print("\n" + json.dumps(line, ensure_ascii=False))
        results.append(line)
        name = m.strip("/").replace("/", "__")
        with (args.out_dir / f"{name}.tsv").open("w", encoding="utf-8") as f:
            f.write("utt_id\tref\thyp\n")
            for r, h in zip(rows, hyps):
                f.write(f"{r.get('utt_id', '')}\t{r['ref']}\t{' '.join(h.split())}\n")
        del asr
        torch.cuda.empty_cache()

    cs = any(r.get("cs_wer") is not None for r in results)

    def fmt(v) -> str:
        return f"{v:7.2f}" if v is not None else f"{'-':>7s}"

    print(f"\n{'model':50s} {'WER':>7s} {'CER':>7s}" + (f" {'VI-WER':>7s} {'CS-WER':>7s}" if cs else "")
          + (f" {'WER*':>7s} {'CER*':>7s}" if seen else ""))
    for r in results:
        print(f"{r['model'][-50:]:50s} {r['wer']:7.2f} {r['cer']:7.2f}"
              + (f" {fmt(r.get('vi_wer'))} {fmt(r.get('cs_wer'))}" if cs else "")
              + (f" {r['wer_unseen']:7.2f} {r['cer_unseen']:7.2f}" if seen else ""))
    if cs:
        print(f"VI-WER / CS-WER: lỗi trên {results[0].get('n_vi_words')} từ tiếng Việt / "
              f"{results[0].get('n_en_words')} từ tiếng Anh trong ref")
    if seen:
        print(f"* chỉ tính {len(unseen)}/{len(rows)} câu có text không có trong train")
    (args.out_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
