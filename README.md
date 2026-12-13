# qwen3-asr-vi

<p align="center">
  <a href="https://huggingface.co/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E" alt="Hugging Face Model"></a>
  &nbsp;
  <a href="https://colab.research.google.com/github/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04/blob/main/notebooks/colab_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Demo trên Colab"></a>
  &nbsp;
  <img src="https://img.shields.io/badge/params-0.6B-005CED" alt="0.6B tham số">
  &nbsp;
  <img src="https://img.shields.io/badge/CS--WER%20(ViEn--CS)-46.1%20%E2%86%92%2034.0-brightgreen" alt="CS-WER 46.1 còn 34.0">
  &nbsp;
  <img src="https://img.shields.io/badge/language-Vietnamese%20%2B%20English-red" alt="Tiếng Việt và tiếng Anh">
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  &nbsp;
  <a href="https://github.com/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04/actions/workflows/ci.yml"><img src="https://github.com/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

Fine-tune [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) để nhận dạng **tiếng Việt có chen tiếng Anh**
(code-switching): tên sản phẩm, thuật ngữ công việc/kỹ thuật như *GPU*, *deadline*, *fine-tuning*. Dùng chung dữ liệu
với [campplus-vi-spk](https://github.com/hoannh2004/campplus-vi-spk) (speaker embedding tiếng Việt).

| | Link |
|---|---|
| Model (model card có bảng kết quả) | [hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04](https://huggingface.co/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04) |
| Chạy thử model: tải file lên, ghi âm, Gradio (GPU T4 miễn phí) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04/blob/main/notebooks/colab_demo.ipynb) — [`notebooks/colab_demo.ipynb`](notebooks/colab_demo.ipynb) |
| Trọn quy trình fine-tune trên Colab (L4/A100) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04/blob/main/notebooks/colab_finetune.ipynb) — [`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb) |
| Fine-tune trên server GPU, Kaggle hoặc Docker | [Môi trường chạy](#môi-trường-chạy) bên dưới |
| Dữ liệu họp | dataset private trên Hugging Face, không công khai (dữ liệu giọng nói cá nhân) |

## Kết quả

WER (%), thấp hơn là tốt hơn. **CS-WER**: lỗi chỉ tính trên các từ tiếng Anh chen vào câu tiếng Việt. Không tập test nào
được dùng khi train.

| Tập test | Câu | Model gốc | **Fine-tune (v3)** |
|---|---:|---:|---:|
| ViEn-CS (ghi âm thật từ web) — **CS-WER** | 610 | 46.13 | **33.97** |
| ViEn-CS — WER | 610 | **12.07** | 12.83 |
| Họp nội bộ (100 giọng chưa thấy) — **CS-WER** | 2,000 | 49.31 | **23.34** |
| Họp nội bộ — WER | 2,000 | 10.68 | **6.56** |
| VIVOS | 760 | 10.35 | **9.98** |
| Common Voice 17 vi | 1,274 | 16.06 | **15.77** |
| FLEURS vi | 857 | **8.45** | 9.49 |
| LibriSpeech test-clean (tiếng Anh) | 2,620 | **2.30** | 2.52 |
| FLEURS en (tiếng Anh) | 647 | 4.49 | **4.30** |

Lỗi trên từ tiếng Anh giảm rõ; với tiếng Việt chung và tiếng Anh thì ngang model gốc (chênh nhiều nhất ~1 điểm). Cách
tính và so sánh giữa các bản v1, v2, v3: [Lịch sử thí nghiệm](#lịch-sử-thí-nghiệm).

## Dùng nhanh

```bash
pip install -U qwen-asr "huggingface_hub<1"   # qwen-asr ghim transformers 4.57.6, bản này cần huggingface_hub < 1
```

```python
import torch
from qwen_asr import Qwen3ASRModel

asr = Qwen3ASRModel.from_pretrained("hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04",
                                    dtype=torch.bfloat16, device_map="cuda:0")   # T4: torch.float16
result = asr.transcribe(audio="audio.wav", language="Vietnamese")
print(result[0].text)
```

Truyền `language="Vietnamese"` như lúc train (`"English"` cho audio tiếng Anh, `None` để model tự nhận ngôn ngữ).
Audio 16 kHz mono; tần số khác được `qwen_asr` tự đổi. Model train trên câu 0.5-30 s: audio dài hơn nên cắt nhỏ.
Chạy được trên CPU (`device_map="cpu"`, `dtype=torch.float32`) nhưng chậm.

Dòng lệnh và giao diện web ([`inference/transcribe.py`](src/qwen3_asr_vi/inference/transcribe.py), sau khi
`pip install -e .`; file này cũng chạy độc lập được, chỉ cần `qwen-asr`):

```bash
qwen3-asr-vi audio1.wav audio2.mp3                      # in transcript từng file
qwen3-asr-vi audio.wav --language auto --compare        # tự nhận ngôn ngữ, so sánh với model gốc
qwen3-asr-vi --gradio                                   # giao diện web ở http://127.0.0.1:7860
qwen3-asr-vi --gradio --share                           # thêm link công khai tạm thời (*.gradio.live)
qwen3-asr-vi audio.wav --model exp/qwen3_asr_vi_v3/final   # checkpoint của bạn
```

Giới hạn số token sinh theo độ dài audio (10 token/giây + 16) như lúc đánh giá, để chặn vòng lặp.

## Dữ liệu

**Họp nội bộ**: 55,629 lượt nói (~58 giờ) của 600 giọng, cắt từ hội thoại họp mô phỏng, cùng bộ với campplus-vi-spk.
Text có nhiều thuật ngữ tiếng Anh (GPU, deadline, fine-tuning, runtime...). Audio (`vi_spk_data_flac.tar`) và transcript
(`asr/transcripts.tsv`) nằm trong dataset private `hoannh2004/vi-spk-data`.

Split giữ đúng như khi train CAM++ (theo speaker, seed 1234):

| Split | Speaker | Câu | Giờ |
|---|---:|---:|---:|
| train | 450 | 37,365 (đã bỏ 5,044 câu trùng text với val/test) | 42.0 |
| val | 50 | 3,901 | 4.3 |
| test | 100 | 9,317 | 9.7 |

Speaker val/test không có trong train, nhưng các cuộc họp dùng chung nên ~13% câu test trùng nguyên văn một câu trong
train. `data.prepare` mặc định bỏ các câu train đó (`--keep-overlap` để giữ), và `evaluation.evaluate` in thêm WER trên
tập câu có text chưa thấy khi train.

**Trộn vào train** (`data.train_mix`, số giờ mỗi epoch ở `data.mix` trong [`conf/finetune.yaml`](conf/finetune.yaml)):
họp 14 + đoạn ghép nhiều lượt 3, VIVOS 7, Common Voice 2, FLEURS vi 7, ViEn-CS (phần ghi âm thật) 6.5, FLEURS en 5,
tạp âm/khoảng lặng 0.6.

**Test công khai** (`data.public`): VIVOS, Common Voice 17, FLEURS vi; Việt chen Anh: ViEn-CS-Speech, cắt thành đoạn
15-30 s theo mốc phụ đề; tiếng Anh (ép ngôn ngữ `English`): LibriSpeech test-clean, FLEURS en.

## Cấu trúc repo

```
qwen3-asr-vi/
├── pyproject.toml                    # package qwen3_asr_vi, thư viện, extras [train], [data], [all], các lệnh
├── requirements.txt                  # giống pip install -e ".[all]"
├── requirements-dev.txt              # test, lint (không cần GPU/torch)
├── environment.yml                   # môi trường conda / mamba
├── Dockerfile, docker-compose.yml    # image GPU; dữ liệu và kết quả gắn bằng volume
├── conf/finetune.yaml                # cấu hình fine-tune (mọi khoá ghi đè được bằng --set)
├── scripts/                          # chỉ là lối vào từ shell
│   ├── setup.sh                      # venv + PyTorch + pip install -e ".[all]"
│   ├── smoke_test.sh                 # 200 câu, 30 bước: kiểm tra trước khi train thật
│   └── finetune.sh                   # trọn quy trình (gọi python -m qwen3_asr_vi.pipeline)
├── src/qwen3_asr_vi/                 # code Python, mỗi vai trò một gói con
│   ├── pipeline.py                   # data -> prepare -> mix -> train -> eval -> bench bằng một lệnh
│   ├── core/                         # dùng chung: audio, JSONL, chuẩn hoá text, VI-WER/CS-WER, cấu hình, đường dẫn
│   ├── data/                         # transcripts, fetch, prepare, train_mix (dữ liệu trộn), public (6 tập test)
│   ├── training/                     # train (SFT, trộn nguồn, chọn checkpoint theo WER dev), augment
│   ├── evaluation/evaluate.py        # WER/CER, VI-WER, CS-WER của nhiều model
│   ├── inference/transcribe.py       # nhận dạng file audio hoặc giao diện web Gradio (chạy độc lập)
│   ├── hub/push.py                   # đổi sang bf16, viết model card, push lên Hugging Face
│   └── notebooks/                    # sinh notebooks/*.ipynb
├── notebooks/                        # colab_demo, colab_finetune (được sinh ra, đừng sửa trực tiếp)
├── tests/                            # pytest: metric, chuẩn hoá text, cấu hình, chia tập
├── .github/workflows/ci.yml          # test nhiều phiên bản Python/hệ điều hành, notebook, shellcheck, build Docker
├── data/                             # KHÔNG commit: audio, transcript, JSONL
└── exp/                              # KHÔNG commit: checkpoint, log, kết quả
```

## Môi trường chạy

Mọi môi trường chạy cùng một code và cùng một pipeline, chỉ khác cách cài. Train/đánh giá cần GPU NVIDIA; máy local cá
nhân chỉ dùng để sinh transcript và chạy thử model. Dataset họp là private nên cần token: `HF_TOKEN` hoặc
`huggingface-cli login`.

| Môi trường | Cài đặt | Chạy thử | Fine-tune |
|---|---|---|---|
| Server GPU (venv) | `bash scripts/setup.sh` | `bash scripts/smoke_test.sh --hf hoannh2004/vi-spk-data` | `bash scripts/finetune.sh --hf hoannh2004/vi-spk-data` |
| conda / mamba | `conda env create -f environment.yml` | `python -m qwen3_asr_vi.pipeline --smoke --hf hoannh2004/vi-spk-data` | `python -m qwen3_asr_vi.pipeline --hf hoannh2004/vi-spk-data` |
| Docker + GPU NVIDIA | `docker compose build` (cần [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)) | `docker compose run --rm finetune --smoke --hf hoannh2004/vi-spk-data` | `docker compose run --rm finetune --hf hoannh2004/vi-spk-data` |
| Google Colab | mở [`colab_finetune.ipynb`](https://colab.research.google.com/github/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04/blob/main/notebooks/colab_finetune.ipynb), secret `HF` | `QUICK_TEST = True` | chạy các ô từ trên xuống |
| Kaggle (GPU, bật Internet) | clone repo vào `/tmp`, `pip install -e ".[all]"` | như server GPU | như server GPU |

- **Nơi lưu kết quả**: `exp_dir` trong cấu hình (`exp/qwen3_asr_vi_v3`), đổi bằng `--set exp_dir=...` hoặc `--exp-dir`.
  Trên Colab đã mount Drive thì pipeline tự lưu vào `MyDrive/qwen3_asr_vi_v3`, trên Kaggle vào `/kaggle/working`.
  `--smoke` luôn ghi vào `exp/smoke/`. Mọi bước ghi log vào `<exp_dir>/pipeline.log`.
- **Chạy tiếp**: chạy lại cùng lệnh; bước đã xong thì bỏ qua, train tiếp từ checkpoint mới nhất (`--no-resume` để train
  lại từ đầu). `--set optim.max_hours=3` dừng êm trước khi phiên Colab hết giờ.
- **Dung lượng**: dữ liệu ~15-20 GB, mỗi checkpoint vài GB (giữ 2 cái, luôn có cái tốt nhất), nên nơi lưu kết quả cần
  trống ~10 GB. Kaggle chỉ giữ 20 GB ở `/kaggle/working`: để repo và dữ liệu ở `/tmp`.
- **GPU**: batch, optimizer và precision tự chọn theo VRAM (`auto`), batch hiệu dụng luôn là 64 câu:

| GPU | Precision | Batch × grad acc | Optimizer |
|---|---|---|---|
| T4 16 GB | fp16 autocast, trọng số fp32 | 4 × 16 | Adam 8-bit |
| L4 24 GB | bf16 | 8 × 8 | Adam 8-bit |
| A100 40/80 GB | bf16 | 16 × 4 / 32 × 2 | AdamW fused |

### Colab qua SSH (tuỳ chọn, Colab trả phí)

Để train/đánh giá từ máy mình mà không giữ ô notebook mở: chạy ô **SSH** trong notebook (khoá công khai của máy mình
trong `SSH_PUBKEY`; ô dựng một sshd riêng ở `127.0.0.1:2200`, chỉ đăng nhập bằng khoá, và một tunnel Cloudflare
tạm thời), rồi ở máy mình (cần `cloudflared`):

```
Host colab
    HostName <host ô SSH in ra>.trycloudflare.com
    User root
    IdentityFile ~/.ssh/colab_ed25519
    ProxyCommand cloudflared access ssh --hostname %h
```

```bash
ssh colab 'git clone -q https://github.com/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04.git /content/qwen3-asr-vi && pip install -q -e "/content/qwen3-asr-vi[all]"'
ssh colab 'cd /content/qwen3-asr-vi && nohup setsid bash scripts/finetune.sh --hf hoannh2004/vi-spk-data >/dev/null 2>&1 </dev/null &'
```

Vẫn phải mount Drive và đổi loại GPU trên giao diện Colab; đổi GPU là máy mới nên phải chạy lại ô SSH (host đổi). Token
HF đặt ở `/root/.cache/huggingface/token` của runtime.

## Từng bước

`scripts/finetune.sh` / `python -m qwen3_asr_vi.pipeline` chạy các bước này; mỗi bước cũng chạy riêng được (sau
`pip install -e ".[all]"`, từ thư mục gốc của repo):

```bash
# 0. (một lần, ở máy có dữ liệu gốc) transcript từ labels.jsonl, khớp với từng câu qua inode của hardlink
python -m qwen3_asr_vi.data.transcripts ../omnivoice_tts_vi_kaggle/v6_374759308 \
    ../omnivoice_tts_vi_kaggle/v7_375991050 ../omnivoice_tts_vi_kaggle/v10_377873796 \
    --data-dir ../campplus-vi-spk/data --out data/transcripts.tsv
huggingface-cli upload hoannh2004/vi-spk-data data/transcripts.tsv asr/transcripts.tsv --repo-type dataset

# 1. Dữ liệu họp: dataset private trên HF, hoặc file tar có sẵn (--archive, --transcripts)
python -m qwen3_asr_vi.data.fetch --hf hoannh2004/vi-spk-data
python -m qwen3_asr_vi.data.prepare --transcripts data/transcripts.tsv --raw-dir data/raw --out-dir data/asr

# 2. Dữ liệu công khai để trộn vào train, và tập dev (cần ffmpeg)
python -m qwen3_asr_vi.data.train_mix --meeting data/asr/train.jsonl --out data/mix \
    --sets meeting_concat vivos cv fleurs viencs fleurs_en noise

# 3. Fine-tune; đổi cấu hình bằng --set, chạy lại thì train tiếp
python -m qwen3_asr_vi.training.train --config conf/finetune.yaml
python -m qwen3_asr_vi.training.train --set exp_dir=exp/qwen3_asr_vi_v4 --set optim.lr=2.0e-5 --set data.mix.vivos=5

# 4. Đánh giá trên test họp và các tập công khai
python -m qwen3_asr_vi.evaluation.evaluate --data data/asr/test.jsonl --train-file data/asr/train.jsonl --limit 2000 \
    --models Qwen/Qwen3-ASR-0.6B exp/qwen3_asr_vi_v3/final --out-dir exp/qwen3_asr_vi_v3/eval
python -m qwen3_asr_vi.data.public --sets vivos cv fleurs viencs librispeech fleurs_en --out data/public
python -m qwen3_asr_vi.evaluation.evaluate --data data/public/viencs/test.jsonl --language Vietnamese \
    --models Qwen/Qwen3-ASR-0.6B exp/qwen3_asr_vi_v3/final --out-dir exp/qwen3_asr_vi_v3/eval_public/viencs

# 5. Push lên Hugging Face (pipeline không tự push)
python -m qwen3_asr_vi.hub.push exp/qwen3_asr_vi_v3/final <user>/<repo> --summary exp/qwen3_asr_vi_v3/eval/summary.json \
    --public viencs=exp/qwen3_asr_vi_v3/eval_public/viencs/summary.json
```

Các bước hay dùng cũng có lệnh riêng: `qwen3-asr-vi`, `qwen3-asr-vi-pipeline`, `qwen3-asr-vi-train`, `qwen3-asr-vi-eval`.

Mỗi câu train là một lượt chat của Qwen3-ASR: system rỗng, user chứa audio, assistant trả lời
`language Vietnamese<asr_text><transcript>`. Loss chỉ tính trên phần trả lời. Text giữ nguyên chữ hoa, dấu câu và số như
transcript gốc; WER/CER được tính sau khi chuẩn hoá (chữ thường, bỏ dấu câu, số đổi sang chữ).

## Notebook

- **Demo** ([`colab_demo.ipynb`](notebooks/colab_demo.ipynb)): chọn GPU **T4**, chạy các ô từ trên xuống, không cần token.
  Tải file audio của bạn lên và in transcript, hoặc mở giao diện Gradio để ghi âm; `COMPARE = True` để xem kết quả của
  model gốc bên cạnh.
- **Fine-tune** ([`colab_finetune.ipynb`](notebooks/colab_finetune.ipynb)): clone repo, `pip install -e .`, rồi chạy các
  bước của pipeline. Cần secret `HF` (đọc dataset private, quyền ghi nếu push). Nên chạy một lần với `QUICK_TEST = True`
  trước. Đổi cấu hình bằng danh sách `OVERRIDES`.

Notebook được sinh ra: sửa `src/qwen3_asr_vi/notebooks/` (hoặc `inference/transcribe.py` với demo), rồi chạy
`python -m qwen3_asr_vi.notebooks.build_finetune` và `python -m qwen3_asr_vi.notebooks.build_demo` (CI báo lỗi nếu
notebook cũ).

## Kiểm tra

```bash
pip install -r requirements-dev.txt && ruff check . && pytest -q   # không cần GPU/torch
```

CI chạy các lệnh này trên Python 3.10-3.13 (Ubuntu) và 3.12 (macOS, Windows), kiểm tra notebook khớp với code,
`shellcheck`, và build image Docker.

## Lịch sử thí nghiệm

### Chạy thử (QUICK_TEST, L4, 2026-12-05)

200 câu train, 30 bước (~4 phút): eval_loss 1.14 (model gốc) → 0.25; WER trên 100 câu test 9.80% → 6.71%
(CER 6.44% → 4.50%). Model gốc viết thường, không dấu câu; sau fine-tune có dấu câu và chữ hoa như transcript.
Tốc độ ~7.3 s/bước (64 câu) trên L4, nên 2 epoch đầy đủ (~1,170 bước) mất khoảng 2.5 giờ.

Hai lỗi của script fine-tune gốc của Qwen đã sửa trong `training/train.py`:
- Processor của Qwen3-ASR đệm bên **trái**, nên che nhãn theo vị trí từ 0 làm loss tính cả phần prompt/audio
  (eval_loss 4.4 thay vì 0.25). Giờ nhãn là n token thật cuối cùng của mỗi câu.
- `forward(**kwargs)` khiến Trainer không chia loss cho `grad_acc` (loss log ra bị nhân 8).

### Train thật (L4, 2026-12-05)

2 epoch, 1,168 bước, batch 8 × 8, lr 2e-5, ~2 giờ 48 phút. eval_loss trên val: 0.115 (bước 500) → 0.098 (bước 1000,
checkpoint tốt nhất, được giữ làm `final`). Đánh giá trên 2,000 câu test ngẫu nhiên (seed 0):

| Model | WER | CER |
|---|---:|---:|
| Qwen/Qwen3-ASR-0.6B | 12.83 | 8.32 |
| fine-tune (v1) | **4.99** | **3.75** |

Vì `data.prepare` đã bỏ các câu train trùng text với test, toàn bộ câu test đều là text chưa thấy khi train
(cột "unseen" bằng cột chính).

Trên 6 tập công khai thì v1 **kém hơn** model gốc ở mọi tập (WER %, cách chuẩn hoá cũ: chưa đổi chữ số):

| Model | VIVOS (760) | CV17 vi (1,274) | FLEURS vi (857) | ViEn-CS (610) | LibriSpeech clean (2,620) | FLEURS en (647) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3-ASR-0.6B | 10.22 | 16.02 | 9.15 | 15.06 | 2.29 | 4.98 |
| fine-tune (v1) | 22.71 | 23.85 | 25.41 | 20.08 | 3.18 | 7.27 |

Phân tích từng câu VIVOS: phần lớn câu bằng hoặc tốt hơn model gốc, nhưng một số câu model **bịa thêm câu kiểu hội
thoại họp** ("em sẽ kiểm tra…", "mảng quảng cáo…") hoặc lặp vô hạn, kéo WER lên (504 lỗi chèn từ). Model đã quá
khớp với miền họp: chỉ một kiểu văn bản, audio sạch không có khoảng lặng/tạp âm. Ngoài ra số được viết bằng chữ số
("9 18" thay cho "chín mươi tám") như transcript train, trong khi VIVOS viết bằng chữ. Hướng sửa cho v2: trộn dữ liệu
công khai (tiếng Việt và một phần tiếng Anh) vào train, thêm tạp âm/khoảng lặng, lr thấp hơn hoặc ít bước hơn.

### v2: trộn dữ liệu công khai

- **Dữ liệu** (`data.train_mix`): mỗi epoch lấy ~48 giờ: họp 14 giờ + 3 giờ đoạn ghép 2-5 lượt
  nói liền nhau (12-28 s), VIVOS 6, Common Voice 2, FLEURS vi 5, VLSP 2020 (4 phần, ~12 giờ) 8, ViEn-CS (chỉ phần ghi
  âm thật) 4, FLEURS en 5, câu chỉ có tạp âm/khoảng lặng 0.6 (nhãn rỗng `language None`). Không dùng tập test
  công khai nào.
- **Tăng cường audio** (`training/augment.py`): khoảng lặng có nền nhiễu ở hai đầu, nhiễu màu / tiếng nói lẫn (SNR 5-30 dB),
  vang, tốc độ 0.9/1.1, băng thông điện thoại, âm lượng. Không làm câu dài quá 30 s.
- **Train**: 3 epoch, lr 1e-5, cosine, chỉ train phần LLM (audio encoder đóng băng). Mỗi 250 bước đo WER khi sinh văn
  bản thật trên 4 tập dev (họp, CV dev, FLEURS vi/en dev, 250 câu mỗi tập; bước 0 là model gốc), giữ checkpoint có
  WER trung bình thấp nhất.
- **WER**: từ v2 đổi số viết bằng chữ số sang chữ trước khi tính (num2words), để "98" và "chín mươi tám" khớp nhau;
  cột `wer_raw` là cách tính cũ. Số token sinh tối đa theo độ dài audio (10 token/giây + 16) để chặn vòng lặp.
- **VI-WER / CS-WER** (`core/metrics.py`, tính cho mọi tập tiếng Việt): mỗi từ trong ref là tiếng Việt nếu là âm tiết
  tiếng Việt hợp lệ (phụ âm đầu + vần + phụ âm cuối, sau khi bỏ dấu), còn lại là tiếng Anh chen vào ("deadline",
  "gpu", "nvidia"...). Căn ref/hyp như WER thường; lỗi thay thế/xoá tính cho ngôn ngữ của từ trong ref, lỗi chèn tính
  cho ngôn ngữ của từ được chèn. VI-WER = lỗi trên từ Việt / số từ Việt, CS-WER = lỗi trên từ Anh / số từ Anh.
  Hạn chế: từ Anh có dạng giống âm tiết Việt ("an", "ban", "chat") bị tính là Việt; chữ cái đơn ("x", "s") và vài
  địa danh ("Lắk") bị tính là Anh. Ví dụ trên ViEn-CS (2,302 từ Anh): model gốc VI-WER 10.34, CS-WER 46.18; v1
  17.31 / 46.00. Lỗi từ Anh chủ yếu là tên riêng/sản phẩm viết theo phiên âm (nvidia → envidia, gas → ga).

Chạy thử 30 bước (2026-12-05, 100 câu mỗi tập, chỉ trộn họp + Common Voice + tạp âm) cho thấy hai điều:
- Chỉ sau 15 bước với lr rất nhỏ, WER test họp giảm (10.55 → 8.22) nhưng VIVOS và CV tăng (8.92 → 12.62,
  14.03 → 17.50). Trên VIVOS model gốc viết thường không dấu câu, model fine-tune chuyển sang viết hoa có dấu câu
  như transcript họp ở 92/100 câu, và gần như toàn bộ lỗi tăng thêm nằm ở các câu này. Vì vậy v2 giảm tỷ lệ dữ liệu
  họp (46% → 36%) và trộn VIVOS/VLSP (viết thường) cùng CV/FLEURS (viết hoa).
- Đóng băng audio encoder tốt hơn một chút trên cả ba tập (họp 7.75, VIVOS 12.33, CV 17.08), tốn ít VRAM hơn
  (15.7 so với 19.0 GB với batch 8), nên v2 dùng `optim.audio_lr: 0`.

#### Kết quả v2 (L4, 2026-12-05)

1,410 bước (3 epoch, 469 bước/epoch, ~1 giờ 30 phút, đỉnh VRAM 16.2 GB). WER trung bình trên dev: 8.93 (model gốc,
bước 0) → 8.43 / 8.22 / 8.30 / **8.19** (bước 1000, được chọn) / 8.21. Đánh giá (WER %, chuẩn hoá mới có đổi số):

| Tập | Model gốc | v1 | v2 |
|---|---:|---:|---:|
| Họp (2,000 câu): WER | 10.68 | **4.17** | 6.51 |
| Họp: VI-WER | 9.45 | **3.94** | 5.98 |
| Họp: CS-WER (947 từ Anh) | 49.31 | **11.51** | 23.23 |
| VIVOS (760) | 10.22 | 18.52 | **10.01** |
| CV17 vi (1,274) | 15.98 | 23.67 | **15.19** |
| FLEURS vi (857) | **8.50** | 22.38 | 9.69 |
| ViEn-CS (610): WER | **12.18** | 18.10 | 18.30 |
| ViEn-CS: VI-WER | **10.34** | 16.61 | 14.25 |
| ViEn-CS: CS-WER (2,302 từ Anh) | 46.18 | **45.70** | 93.57 |
| LibriSpeech clean (2,620) | **2.29** | 2.87 | 2.46 |
| FLEURS en (647) | 4.59 | 5.97 | **4.34** |

v2 không còn tụt mạnh như v1 trên tiếng Việt chung (VIVOS, CV tốt hơn model gốc), nhưng **CS-WER trên ViEn-CS tăng
gấp đôi**: v2 phiên âm từ tiếng Anh sang âm tiết Việt (google → "gô", oppo → "ôpô", gas → "ga", carbon → "bôn").
Nguyên nhân: transcript VLSP 2020 viết từ nước ngoài theo phiên âm ("vi đê ô", "diu túp", "phây búc",
"rô đi gô đu téc tê"), và VLSP chiếm 8/48 giờ mỗi epoch. Ngoài ra vẫn còn vài câu lặp kiểu hội thoại họp trên audio
dài ("em có một cái ý tưởng hay là…" lặp lại). Chưa đẩy v2 lên HF.

Ngoài ra `training/train.py` chỉ tính logits ở phần nhãn cuối chuỗi (không tính cho phần audio/prompt), tránh thiếu VRAM
với batch audio dài, và chạy batch dài nhất ở bước đầu tiên để lỗi thiếu VRAM (nếu có) hiện ngay.

### v3: bỏ VLSP 2020

**Đang là bản trên Hugging Face** (đẩy lên 2026-12-10, thay v1; v1 vẫn ở commit `6c57647` của repo HF).

- **Dữ liệu**: như v2 nhưng bỏ hẳn VLSP 2020 (transcript phiên âm từ tiếng Anh, nguyên nhân CS-WER của v2 tăng gấp
  đôi), bù bằng nguồn giữ nguyên chính tả tiếng Anh. Mỗi epoch ~45 giờ (`data.mix` trong `conf/finetune.yaml`): họp 14 + đoạn ghép 3, VIVOS 7,
  Common Voice 2, FLEURS vi 7, ViEn-CS (phần ghi âm thật) 6.5, FLEURS en 5, tạp âm/khoảng lặng 0.6.
- **Train**: 3 epoch, lr 1e-5, audio encoder đóng băng, 1,377 bước. WER trung bình trên 4 tập dev: 8.93 (model gốc,
  bước 0) → **7.89** ở bước 750 (được chọn làm `final`).

Đánh giá (WER %, chuẩn hoá có đổi số; test họp đo 2026-12-08, tập công khai đo lại cho model gốc, v1, v3 trên T4 ngày
2026-12-10; cột v2 lấy từ [Kết quả v2](#kết-quả-v2-l4-2026-12-05)):

| Tập | Model gốc | v1 | v2 | v3 |
|---|---:|---:|---:|---:|
| Họp (2,000 câu): WER | 10.68 | **4.17** | 6.51 | 6.56 |
| Họp: VI-WER | 9.45 | **3.94** | 5.98 | 6.03 |
| Họp: CS-WER (947 từ Anh) | 49.31 | **11.51** | 23.23 | 23.34 |
| VIVOS (760) | 10.35 | 18.19 | 10.01 | **9.98** |
| CV17 vi (1,274) | 16.06 | 23.86 | **15.19** | 15.77 |
| FLEURS vi (857) | **8.45** | 23.12 | 9.69 | 9.49 |
| ViEn-CS (610): WER | **12.07** | 17.40 | 18.30 | 12.83 |
| ViEn-CS: VI-WER | **10.23** | 15.81 | 14.25 | 11.69 |
| ViEn-CS: CS-WER (2,302 từ Anh) | 46.13 | 46.87 | 93.57 | **33.97** |
| LibriSpeech clean (2,620) | **2.30** | 2.87 | 2.46 | 2.52 |
| FLEURS en (647) | 4.49 | 5.88 | 4.34 | **4.30** |

- Bỏ VLSP sửa được lỗi của v2: CS-WER trên ViEn-CS từ 93.57 xuống **33.97**, thấp nhất trong mọi bản và thấp hơn model
  gốc 26%.
- Tiếng Việt chung và tiếng Anh: ngang model gốc (VIVOS, CV, FLEURS en tốt hơn chút; FLEURS vi, ViEn-CS VI-WER,
  LibriSpeech kém hơn chút), không còn tụt mạnh như v1.
- Trên miền họp, v3 kém v1 (v1 chỉ học dữ liệu họp) nhưng vẫn giảm WER 39% và CS-WER 53% so với model gốc.

## Giấy phép

Code: [Apache-2.0](LICENSE). `src/qwen3_asr_vi/training/train.py` dựa trên `finetuning/qwen3_asr_sft.py` của
[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) (Apache-2.0); model gốc `Qwen/Qwen3-ASR-0.6B` cũng Apache-2.0.

Dữ liệu không nằm trong repo và có giấy phép riêng: bộ dữ liệu họp `hoannh2004/vi-spk-data` là dữ liệu giọng nói cá
nhân, private, không phân phối lại; VIVOS (CC BY-NC-SA 4.0), Common Voice 17 (CC0), FLEURS (CC BY 4.0),
ViEn-CS-Speech (CC BY-NC 4.0), LibriSpeech (CC BY 4.0). Model train có dùng ViEn-CS và VIVOS (giấy phép phi thương
mại): cân nhắc điều này trước khi dùng model cho mục đích thương mại.

## Trích dẫn

Nếu dùng model hoặc code này, hãy trích dẫn repo ([`CITATION.cff`](CITATION.cff), hoặc nút "Cite this repository" trên
GitHub) và [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR).
