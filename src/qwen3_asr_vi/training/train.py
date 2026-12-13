#!/usr/bin/env python3
# Dựa trên finetuning/qwen3_asr_sft.py của QwenLM/Qwen3-ASR (Apache-2.0, Copyright 2026 The Alibaba Qwen team).
"""Fine-tune Qwen3-ASR (SFT) trên JSONL {"audio", "text", "duration"}, cấu hình trong conf/finetune.yaml.

- Dữ liệu: data/asr (data.prepare) trộn với data/mix (data.train_mix). data.mix cho số giờ lấy từ mỗi nguồn trong một
  epoch (MixSampler), gom batch theo độ dài. Dòng có "audio" là danh sách thì ghép các file (cách nhau 0.1-0.5 s);
  "__noise__" là câu không có tiếng nói.
- Chọn checkpoint theo WER trung bình khi sinh văn bản thật trên các tập data.dev; giới hạn token theo độ dài audio
  như evaluation.evaluate. Tập dev và test không được tăng cường audio.
- Lưu checkpoint mỗi eval.steps bước, chạy lại thì train tiếp từ checkpoint mới nhất trong exp_dir. Model cuối nạp
  được ngay bằng Qwen3ASRModel.from_pretrained ở <exp_dir>/final.

Khác script gốc của Qwen:
- Chọn dtype theo GPU: bf16 (L4/A100) train thẳng bf16 như bản gốc; T4 không có bf16 nên giữ trọng số fp32 và
  dùng fp16 autocast (bản gốc nạp fp16 + bật fp16 thì GradScaler báo lỗi "unscale FP16 gradients").
- Sửa che nhãn khi processor đệm bên trái, và loss không bị nhân gradient_accumulation_steps (xem Collator, SFTTrainer).
- Chỉ tính logits ở phần nhãn, đóng băng hoặc đặt lr riêng cho audio encoder, LoRA, dừng theo giờ.

Ví dụ:
    python -m qwen3_asr_vi.training.train --config conf/finetune.yaml
    python -m qwen3_asr_vi.training.train --set exp_dir=/content/drive/MyDrive/qwen3_asr_vi_v4 --set optim.epochs=2
    python -m qwen3_asr_vi.training.train --set data.batch_size=4 --set optim.grad_ckpt=true            # GPU ít VRAM
    python -m qwen3_asr_vi.training.train --set "data.mix={meeting: null}" --set "data.dev={}"          # chỉ dữ liệu họp
    torchrun --nproc_per_node 2 -m qwen3_asr_vi.training.train                                         # nhiều GPU
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments

from qwen3_asr_vi.core.audio import SR, load_audio
from qwen3_asr_vi.core.config import load_config
from qwen3_asr_vi.core.jsonl import read_jsonl
from qwen3_asr_vi.core.metrics import lang_errors
from qwen3_asr_vi.core.paths import ROOT
from qwen3_asr_vi.core.text import TAG, norm_wer, transcript
from qwen3_asr_vi.training.augment import Augmenter

EFFECTIVE_BATCH = 64   # số câu mỗi bước optimizer khi optim.grad_accum = auto
PROCESSOR_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
                   "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.json",
                   "merges.txt", "vocab.json"]
_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


# ---------------------------------------------------------------- model và checkpoint
def patch_outer_forward(model):
    """Trainer gọi model(...): chuyển thẳng vào thinker (phần tính loss)."""
    if not hasattr(model, "thinker"):
        raise RuntimeError("model không có .thinker: phiên bản qwen-asr không tương thích")

    def _slice_hidden(module, args):
        k = getattr(model.thinker, "_logits_keep", None)
        return (args[0][:, -k:],) + tuple(args[1:]) if k else None

    model.thinker.lm_head.register_forward_pre_hook(_slice_hidden)

    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return

    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None,
                labels=None, **kwargs):
        kwargs.pop("num_items_in_batch", None)
        # Chỉ tính logits (vocab ~152k) ở K vị trí cuối: nhãn nằm cuối mỗi dòng (đệm trái), nên không cần logits của
        # phần audio/prompt. Tính logits cả chuỗi rồi đổi sang fp32 tốn vài GB với batch audio dài.
        keep = None
        if labels is not None:
            pos = (labels != -100).any(0).nonzero()
            keep = min(labels.shape[1], labels.shape[1] - int(pos[0]) + 1) if len(pos) else 2
        self.thinker._logits_keep = keep
        try:
            out = self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask,
                                       input_features=input_features, feature_attention_mask=feature_attention_mask,
                                       labels=None, use_cache=False, **kwargs)
        finally:
            self.thinker._logits_keep = None
        if labels is not None:
            logits = out.logits[:, :-1].float()          # vị trí t dự đoán token t+1
            tgt = labels[:, -(logits.shape[1]):].to(logits.device)
            out["loss"] = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                            ignore_index=-100)
        return out

    cls.forward = forward
    cls._forward_patched = True


def find_latest_checkpoint(output_dir: str) -> str | None:
    if not os.path.isdir(output_dir):
        return None
    ckpts = [(int(m.group(1)), os.path.join(output_dir, d)) for d in os.listdir(output_dir)
             if (m := _CKPT_RE.match(d)) and os.path.isdir(os.path.join(output_dir, d))]
    return max(ckpts)[1] if ckpts else None


def resolve_local_dir(model_path: str) -> str:
    """Thư mục chứa file processor/tokenizer của model gốc (tải từ Hub nếu cần) để chép vào mỗi checkpoint."""
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download
    return snapshot_download(model_path, allow_patterns=["*.json", "*.txt"])


def copy_processor_files(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    for fn in PROCESSOR_FILES:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src) and not (fn == "config.json" and os.path.exists(os.path.join(dst_dir, fn))):
            shutil.copy2(src, os.path.join(dst_dir, fn))


# ---------------------------------------------------------------- dữ liệu
class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class MixSampler(torch.utils.data.Sampler):
    """Mỗi epoch lấy từ mỗi nguồn số câu ứng với số giờ yêu cầu (lặp lại nếu nguồn ít hơn), rồi gom theo độ dài:
    trộn đều, chia megabatch, sắp xếp trong megabatch theo độ dài, xáo thứ tự các batch."""

    def __init__(self, groups: list[np.ndarray], hours: list[float | None], durations: np.ndarray, batch: int,
                 seed: int):
        self.groups, self.dur, self.batch, self.seed, self.epoch = groups, durations, batch, seed, 0
        self.n = [len(g) if h is None else max(1, int(round(h * 3600 / float(np.mean(durations[g])))))
                  for g, h in zip(groups, hours)]

    def __len__(self):
        return sum(self.n)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        picks = []
        for g, n in zip(self.groups, self.n):
            reps = -(-n // len(g))
            picks.append(np.concatenate([rng.permutation(g) for _ in range(reps)])[:n])
        idx = rng.permutation(np.concatenate(picks))
        mega = self.batch * 50
        idx = np.concatenate([m[np.argsort(-self.dur[m], kind="stable")] for m in np.array_split(
            idx, max(1, -(-len(idx) // mega)))])
        batches = [idx[i:i + self.batch] for i in range(0, len(idx), self.batch)]
        order = rng.permutation(len(batches))
        longest = int(np.argmax([self.dur[b].max() for b in batches]))   # batch dài nhất chạy đầu: thiếu VRAM thì
        order = np.concatenate([[longest], order[order != longest]])      # lỗi ngay, không phải sau vài giờ
        for b in order:
            yield from batches[b].tolist()


@dataclass
class Collator:
    processor: Any
    prefix_text: str
    sampling_rate: int = SR
    augment: Augmenter | None = None

    def load(self, f: dict[str, Any]) -> np.ndarray:
        a = f["audio"]
        if a == "__noise__":
            if self.augment is not None:
                return self.augment.noise_only(float(f["duration"]))
            return np.zeros(int(float(f["duration"]) * self.sampling_rate), np.float32)
        if isinstance(a, list):   # ghép các lượt nói liền nhau
            parts = []
            for i, path in enumerate(a):
                if i:
                    parts.append(np.zeros(int(random.uniform(0.1, 0.5) * self.sampling_rate), np.float32))
                parts.append(load_audio(path, self.sampling_rate))
            return np.concatenate(parts)
        return load_audio(a, self.sampling_rate)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        eos = self.processor.tokenizer.eos_token or ""
        audios = [self.load(f) for f in features]
        if self.augment is not None:
            clean = [x for x, f in zip(audios, features) if f["audio"] != "__noise__"]
            audios = [x if f["audio"] == "__noise__" else self.augment(x, [o for o in clean if o is not x])
                      for x, f in zip(audios, features)]
        prefix = [self.prefix_text] * len(features)
        full = [self.prefix_text + f["text"] + eos for f in features]
        full_inputs = self.processor(text=full, audio=audios, return_tensors="pt", padding=True, truncation=False)
        prefix_inputs = self.processor(text=prefix, audio=audios, return_tensors="pt", padding=True, truncation=False)
        # chỉ tính loss trên phần trả lời "language X<asr_text>...<eos>": đó là n token thật cuối cùng của mỗi câu,
        # n = độ dài câu đầy đủ - độ dài prefix. Processor của Qwen3-ASR đệm bên TRÁI (dù tokenizer ghi "right"),
        # nên không thể che nhãn theo vị trí tính từ 0 như script gốc; cách này đúng với cả hai phía đệm.
        ids, mask = full_inputs["input_ids"], full_inputs["attention_mask"]
        labels = torch.full_like(ids, -100)
        for i, pl in enumerate(prefix_inputs["attention_mask"].sum(dim=1).tolist()):
            real = mask[i].nonzero().squeeze(-1)
            tgt = real[pl:] if len(real) > pl else real[:0]
            labels[i, tgt] = ids[i, tgt]
        full_inputs["labels"] = labels
        return full_inputs


# ---------------------------------------------------------------- trainer
class SFTTrainer(Trainer):
    group_lengths: list[float] | None = None  # độ dài (giây) từng câu train: gom batch theo độ dài
    mix_sampler: MixSampler | None = None
    dev_sets: list[tuple] | None = None        # [(tên, các dòng, ngôn ngữ)]: chọn checkpoint theo WER
    prefix_text: str = ""
    processor: Any = None
    tok_per_sec: float = 10.0
    audio_lr: float | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # forward nhận **kwargs nên Trainer tưởng model tự chuẩn hoá loss theo num_items_in_batch và không chia
        # cho gradient_accumulation_steps (loss log ra bị nhân grad_acc). Loss ở đây là trung bình mỗi batch.
        self.model_accepts_loss_kwargs = False

    def _get_train_sampler(self, train_dataset=None):
        if self.mix_sampler is not None:
            return self.mix_sampler
        if self.group_lengths is not None:
            from transformers.trainer_pt_utils import LengthGroupedSampler
            return LengthGroupedSampler(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                                        lengths=self.group_lengths)
        return super()._get_train_sampler(train_dataset)

    def get_eval_dataloader(self, eval_dataset=None):
        # eval_loss không tăng cường audio: DataLoader dùng bản sao collator không có augment
        collator = self.data_collator
        if getattr(collator, "augment", None) is not None:
            self.data_collator = dataclasses.replace(collator, augment=None)
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.data_collator = collator

    def create_optimizer(self):
        if self.audio_lr is None or self.optimizer is not None:
            return super().create_optimizer()
        decay, no_decay, audio = [], [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "audio_tower" in n:
                audio.append(p)
            elif p.ndim < 2 or "norm" in n or n.endswith(".bias"):
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": decay, "weight_decay": self.args.weight_decay},
                  {"params": no_decay, "weight_decay": 0.0},
                  {"params": audio, "weight_decay": self.args.weight_decay, "lr": self.audio_lr}]
        cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, self.model)
        self.optimizer = cls([g for g in groups if g["params"]], **kwargs)
        return self.optimizer

    @torch.no_grad()
    def transcribe(self, rows, lang: str, batch_size: int) -> list[str]:
        model = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        hyps = []
        prompt = self.prefix_text + f"language {lang}{TAG}"
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            audios = [load_audio(r["audio"]) for r in batch]
            inputs = self.processor(text=[prompt] * len(batch), audio=audios, return_tensors="pt", padding=True)
            inputs = self._prepare_inputs(dict(inputs))
            longest = max(len(a) for a in audios) / SR
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.args.fp16):
                out = model.generate(**inputs, max_new_tokens=min(256, int(self.tok_per_sec * longest + 16)))
            seq = out.sequences if hasattr(out, "sequences") else out
            hyps += self.processor.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
        return hyps

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if not self.dev_sets:
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        import jiwer
        was_training = self.model.training
        self.model.eval()
        metrics, t0 = {}, time.time()
        for name, rows, lang in self.dev_sets:
            hyps = self.transcribe(rows, lang, self.args.per_device_eval_batch_size)
            pairs = [(norm_wer(transcript(r["text"]), lang), norm_wer(h, lang))
                     for r, h in zip(rows, hyps)]
            pairs = [(r, h) for r, h in pairs if r]
            metrics[f"{metric_key_prefix}_wer_{name}"] = round(100 * jiwer.wer([p[0] for p in pairs],
                                                                                 [p[1] for p in pairs]), 2)
            if lang == "Vietnamese":   # chỉ để theo dõi, không dùng chọn checkpoint
                le = lang_errors([p[0] for p in pairs], [p[1] for p in pairs])
                if le.get("cs_wer") is not None and le["n_en_words"] >= 20:
                    metrics[f"{metric_key_prefix}_cswer_{name}"] = le["cs_wer"]
                    metrics[f"{metric_key_prefix}_viwer_{name}"] = le["vi_wer"]
        metrics[f"{metric_key_prefix}_wer"] = round(float(np.mean([metrics[f"{metric_key_prefix}_wer_{n}"]
                                                                   for n, _, _ in self.dev_sets])), 2)
        metrics[f"{metric_key_prefix}_runtime"] = round(time.time() - t0, 1)
        self.model.train(was_training)
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics

    def log(self, logs, *args, **kwargs):
        if torch.cuda.is_available() and "loss" in logs:
            logs["mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        super().log(logs, *args, **kwargs)

    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        dtype = getattr(self.model, "dtype", None)
        if dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=dtype)
        return inputs


class CopyProcessorFilesCallback(TrainerCallback):
    """Mỗi checkpoint nạp được ngay bằng Qwen3ASRModel.from_pretrained."""

    def __init__(self, src_dir: str):
        self.src_dir = src_dir

    def on_save(self, args, state, control, **kwargs):
        if args.process_index == 0:
            copy_processor_files(self.src_dir, os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))
        return control


class TimeLimitCallback(TrainerCallback):
    """Dừng sau max_hours (tính từ lúc bắt đầu train), lưu checkpoint để lần chạy sau tiếp tục."""

    def __init__(self, max_hours: float):
        self.deadline = time.time() + max_hours * 3600 if max_hours > 0 else None

    def on_step_end(self, args, state, control, **kwargs):
        if self.deadline and time.time() > self.deadline:
            print(f"[time limit] dừng ở bước {state.global_step}, lưu checkpoint")
            control.should_evaluate = bool(args.eval_strategy != "no")
            control.should_save = True
            control.should_training_stop = True
        return control


# ---------------------------------------------------------------- cấu hình theo GPU
def auto_batch(cfg: dict) -> tuple[int, int, int, str]:
    """(batch, grad_accum, batch khi đo dev, optimizer); giá trị "auto" chọn theo VRAM."""
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    batch, accum, eval_batch, optim = (cfg["data"]["batch_size"], cfg["optim"]["grad_accum"],
                                       cfg["eval"]["batch_size"], cfg["optim"]["optimizer"])
    if batch == "auto":
        batch = 32 if mem > 60 else 16 if mem > 30 else 8 if mem > 20 else 4
    if accum == "auto":
        accum = max(1, EFFECTIVE_BATCH // batch)
    if eval_batch == "auto":
        eval_batch = 2 * batch
    if optim == "auto":   # T4/L4: Adam 8-bit, checkpoint cũng nhẹ hơn
        optim = "adamw_torch" if not mem else "adamw_torch_fused" if mem > 30 else "adamw_bnb_8bit"
    name = torch.cuda.get_device_name(0) if mem else "CPU"
    print(f"[batch] {name} {mem:.0f} GB -> {batch} x {accum}, {optim}")
    return batch, accum, eval_batch, optim


def pick_precision(name: str) -> str:
    if name != "auto":
        return name
    if not torch.cuda.is_available():
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def build_model(cfg: dict, dtype: torch.dtype):
    """-> (model đã vá forward, processor); LoRA và đóng băng audio encoder theo cấu hình."""
    lora_r, audio_lr = cfg["model"]["lora_r"], cfg["optim"]["audio_lr"]
    wrapper = Qwen3ASRModel.from_pretrained(cfg["model"]["pretrained"], dtype=dtype, device_map=None)
    model, processor = wrapper.model, wrapper.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    if lora_r > 0:
        from peft import LoraConfig, get_peft_model
        lora = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, bias="none",
                          target_modules=r".*thinker\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
        model = get_peft_model(model, lora)
    base = model.get_base_model() if lora_r > 0 else model
    if lora_r > 0 or audio_lr == 0:   # LoRA đóng băng mọi trọng số gốc: mở lại audio encoder nếu có lr
        for prm in base.thinker.audio_tower.parameters():
            prm.requires_grad_(audio_lr != 0)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[params] train {n_train / 1e6:.0f}M / {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")
    return model, processor


def load_mix(cfg: dict, batch: int, accum: int) -> tuple[ListDataset, MixSampler]:
    """Gộp các nguồn trong data.mix; "meeting" nằm ở asr_dir, các nguồn khác ở mix_dir/<tên>."""
    d = cfg["data"]
    rows, groups, hours = [], [], []
    for name, h in d["mix"].items():
        if h == 0:
            continue
        path = Path(d["asr_dir"]) / "train.jsonl" if name == "meeting" else Path(d["mix_dir"]) / name / "train.jsonl"
        r = read_jsonl(path)
        n0 = len(r)
        r = [x for x in r if float(x.get("duration", 0)) <= d["max_seconds"]]
        if len(r) < n0:
            print(f"[mix] {name}: bỏ {n0 - len(r)} câu dài hơn {d['max_seconds']:g} s")
        groups.append(np.arange(len(rows), len(rows) + len(r)))
        hours.append(h)
        rows += r
        print(f"[mix] {name}: {len(r)} câu, {sum(float(x['duration']) for x in r) / 3600:.1f} giờ"
              + (f" -> lấy {h} giờ/epoch" if h is not None else ""))
    durations = np.array([float(r.get("duration", 5.0)) for r in rows])
    sampler = MixSampler(groups, hours, durations, batch, cfg["seed"])
    print(f"[mix] {len(sampler)} câu/epoch, ~{sum(durations[g].mean() * n for g, n in zip(groups, sampler.n)) / 3600:.1f}"
          f" giờ, {len(sampler) // (batch * accum)} bước/epoch")
    return ListDataset(rows), sampler


def load_dev(cfg: dict) -> tuple[list[tuple], ListDataset]:
    """-> ([(tên, các dòng, ngôn ngữ)], dataset cho Trainer). data.dev rỗng: chỉ đo eval_loss trên val của dữ liệu họp."""
    d = cfg["data"]
    dev_sets = []
    for name, lang in (d["dev"] or {}).items():
        r = read_jsonl(Path(d["asr_dir"]) / "val.jsonl" if name == "meeting" else Path(d["mix_dir"]) / name / "dev.jsonl")
        r = random.Random(0).sample(r, min(d["dev_n"], len(r)))
        dev_sets.append((name, sorted(r, key=lambda x: float(x.get("duration", 0))), lang))
    # Trainer luôn cần eval_dataset; WER dùng dev_sets
    return dev_sets, ListDataset(dev_sets[0][1] if dev_sets else read_jsonl(Path(d["asr_dir"]) / "val.jsonl"))


# ---------------------------------------------------------------- train
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "conf/finetune.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KHOÁ=GIÁ_TRỊ", help="ghi đè cấu hình, vd optim.lr=2.0e-5")
    ap.add_argument("--no-resume", action="store_true", help="train lại từ đầu, bỏ qua checkpoint trong exp_dir")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    opt, exp_dir = cfg["optim"], str(cfg["exp_dir"])

    precision = pick_precision(opt["precision"])
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    print(f"[precision] {precision}, trọng số {dtype}")
    batch, accum, eval_batch, optimizer = auto_batch(cfg)
    model, processor = build_model(cfg, dtype)

    # prompt cố định: system rỗng + audio, kết thúc ở "<|im_start|>assistant\n"; nhãn bắt đầu bằng "language X<asr_text>"
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    prefix_text = processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]

    train_ds, sampler = load_mix(cfg, batch, accum)
    dev_sets, eval_ds = load_dev(cfg)
    metric = "eval_wer" if dev_sets else "eval_loss"
    resume = None if args.no_resume else find_latest_checkpoint(exp_dir)

    targs = TrainingArguments(
        output_dir=exp_dir,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=eval_batch,
        gradient_accumulation_steps=accum,
        learning_rate=float(opt["lr"]),
        num_train_epochs=opt["epochs"],
        max_steps=opt["max_steps"],
        warmup_ratio=float(opt["warmup_ratio"]),
        weight_decay=float(opt["weight_decay"]),
        lr_scheduler_type=opt["scheduler"],
        optim=optimizer,
        logging_steps=cfg["log_steps"],
        eval_strategy="steps",
        eval_steps=cfg["eval"]["steps"],
        eval_on_start=bool(cfg["eval"]["at_start"] and not resume),
        save_strategy="steps",
        save_steps=cfg["eval"]["steps"],
        save_total_limit=cfg["save_total_limit"],
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        greater_is_better=False,
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        gradient_checkpointing=bool(opt["grad_ckpt"]),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=cfg["data"]["num_workers"],
        dataloader_pin_memory=True,
        dataloader_persistent_workers=cfg["data"]["num_workers"] > 0,
        remove_unused_columns=False,
        prediction_loss_only=True,  # eval chỉ cần loss, không giữ logits (vocab ~150k) trong bộ nhớ
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=cfg["seed"],
    )
    base_dir = resolve_local_dir(cfg["model"]["pretrained"])
    trainer = SFTTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(processor, prefix_text, SR, Augmenter(SR) if cfg["data"]["augment"] else None),
        processing_class=processor.tokenizer,
        callbacks=[CopyProcessorFilesCallback(base_dir), TimeLimitCallback(float(opt["max_hours"]))],
    )
    trainer.mix_sampler, trainer.dev_sets, trainer.prefix_text = sampler, dev_sets, prefix_text
    trainer.processor, trainer.tok_per_sec = processor, float(cfg["eval"]["tok_per_sec"])
    if opt["audio_lr"]:
        trainer.audio_lr = float(opt["audio_lr"])
    main_process = trainer.is_world_process_zero()
    done = Path(exp_dir) / "train_done.json"
    if main_process:
        done.unlink(missing_ok=True)
        if resume:
            print(f"[resume] {resume}")
    trainer.train(resume_from_checkpoint=resume)

    final = os.path.join(exp_dir, "final")
    if cfg["model"]["lora_r"] > 0:   # gộp LoRA vào trọng số để nạp được như model thường
        if main_process:
            trainer.model.merge_and_unload().save_pretrained(final, safe_serialization=True)
    else:
        trainer.save_model(final)
    if not main_process:
        return
    copy_processor_files(base_dir, final)
    state = trainer.state
    if state.best_model_checkpoint:
        print(f"[best] {state.best_model_checkpoint} {metric}={state.best_metric:.4f}")
    if state.global_step < state.max_steps:
        print(f"[time limit] mới train {state.global_step}/{state.max_steps} bước: chạy lại để train tiếp")
        return
    done.write_text(json.dumps({"steps": state.global_step, "best_checkpoint": state.best_model_checkpoint, "metric": metric,
                                "value": state.best_metric, "config": cfg}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] model -> {final}")


if __name__ == "__main__":
    main()
