#!/usr/bin/env python3
"""Sinh notebook fine-tune cho Colab (notebooks/colab_finetune.ipynb).

Notebook clone repo từ GitHub, `pip install -e .` rồi chạy qwen3_asr_vi.pipeline. Sửa ở đây rồi chạy lại:

    python -m qwen3_asr_vi.notebooks.build_finetune
"""
from __future__ import annotations

from qwen3_asr_vi.notebooks.build_demo import BASE_MODEL, HF_MODEL_REPO, code, md, write_notebook

REPO_URL = "https://github.com/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04.git"
REPO_REF = "main"
WORK = "/content/qwen3-asr-vi"
HF_DATA_REPO = "hoannh2004/vi-spk-data"   # dataset PRIVATE của campplus-vi-spk: vi_spk_data_flac.tar, asr/transcripts.tsv


def cells() -> list[dict]:
    return [
        md(f"""
# Fine-tune Qwen3-ASR-0.6B cho tiếng Việt chen tiếng Anh (Colab)

Model gốc [`{BASE_MODEL}`](https://huggingface.co/{BASE_MODEL}) → [`{HF_MODEL_REPO}`](https://huggingface.co/{HF_MODEL_REPO}).

Chạy lần lượt từ trên xuống (Runtime → Change runtime type → **L4** hoặc **A100**; T4 chạy được nhưng chậm hơn,
không có bf16 nên train fp16 trên trọng số fp32 với Adam 8-bit):

1. **Cấu hình**, rồi ô **token Hugging Face** (Colab Secrets 🔑, bật *Notebook access*), phải **bấm chạy bằng tay**.
2. **Code**: clone [Qwen3-ASR-0.6B-vi-en-cs-hn04]({REPO_URL.removesuffix('.git')}) và `pip install -e .`.
3. **Dữ liệu**: hội thoại họp (dataset private `{HF_DATA_REPO}`, 55.6k lượt nói, ~58 giờ, 600 giọng, chia theo speaker)
   và dữ liệu công khai để trộn vào train (VIVOS, Common Voice, FLEURS vi/en, ViEn-CS).
4. **Mốc so sánh**: WER của model gốc trên test họp.
5. **Train**: cấu hình ở `conf/finetune.yaml`. Checkpoint mỗi 250 bước, chọn theo WER trên các tập dev; `USE_DRIVE = True`
   thì khi Colab ngắt, chạy lại notebook sẽ train tiếp từ checkpoint mới nhất trên Drive.
6. **Đánh giá**: model gốc và bản fine-tune trên test họp, thử vài câu, rồi 6 tập test công khai.
7. **Push** lên Hugging Face (tuỳ chọn).

*Notebook này được sinh bởi `python -m qwen3_asr_vi.notebooks.build_finetune`, đừng sửa trực tiếp ở đây.*
"""),
        md("## 1. Cấu hình"),
        code(f"""
HF_DATA_REPO  = "{HF_DATA_REPO}"
HF_MODEL_REPO = "{HF_MODEL_REPO}"
HF_SECRET     = "HF"      # tên secret chứa token HF trong Colab Secrets
TRANSCRIPTS   = "asr/transcripts.tsv"   # file trong HF_DATA_REPO, hoặc đường dẫn trên Drive (/content/drive/...)
REPO_REF      = "{REPO_REF}"    # nhánh / tag / commit của repo
WORK          = "{WORK}"
RUN           = "v3"      # tên lần train: kết quả ở MyDrive/qwen3_asr_vi_<RUN>
USE_DRIVE     = True      # lưu checkpoint lên Drive: Colab ngắt thì chạy lại notebook để train tiếp
QUICK_TEST    = False     # True: ít dữ liệu, 30 bước, để kiểm tra pipeline trước khi train thật
EVAL_LIMIT    = 2000      # số câu test họp (ngẫu nhiên, cố định) để tính WER; 0 = toàn bộ 9.3k câu
PUSH_TO_HF    = False     # True: push model cuối lên HF_MODEL_REPO ở mục 7
COMPARE       = ["/content/drive/MyDrive/qwen3_asr_vi_exp/final"]   # model thêm vào bảng so sánh (không có thì bỏ qua)
# Ghi đè conf/finetune.yaml (mặc định là cấu hình của v3), ví dụ:
#   "optim.epochs=2", "optim.lr=2.0e-5", "data.mix.vivos=5", "data.mix.viencs=0", "optim.max_hours=3", "model.lora_r=16"
OVERRIDES     = []

EXP_DIR = (f"{{WORK}}/exp/smoke" if QUICK_TEST else
           ("/content/drive/MyDrive/" if USE_DRIVE else f"{{WORK}}/exp/") + f"qwen3_asr_vi_{{RUN}}")
print("QUICK_TEST =", QUICK_TEST, "| EXP_DIR =", EXP_DIR)
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
if (USE_DRIVE and not QUICK_TEST) or TRANSCRIPTS.startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
"""),
        md("## Token Hugging Face (bấm chạy tay)\n"
           "Colab chỉ trả secret khi ô được chạy từ giao diện. Token cần quyền đọc dataset private, quyền ghi nếu push model."),
        code("""
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get(HF_SECRET).strip()
print("đã nạp HF_TOKEN")
"""),
        md("## SSH vào runtime (tuỳ chọn)\n"
           "Chạy lệnh dài (train, đánh giá) từ máy mình qua SSH thay vì giữ ô mở. Chỉ đăng nhập bằng khoá (tắt mật khẩu), "
           "qua tunnel Cloudflare tạm thời (`trycloudflare.com`, không cần tài khoản). Máy mình cần `cloudflared`, rồi:\n"
           "`ssh -o ProxyCommand='cloudflared access ssh --hostname %h' root@<host in ra>`. "
           "Đổi loại GPU là Colab cấp máy mới: phải chạy lại ô này. Colab bản miễn phí không cho SSH."),
        code('''
SSH_PUBKEY = ""   # khoá công khai của máy mình (ssh-ed25519 ...); để trống thì bỏ qua
import os, re, subprocess, time
if SSH_PUBKEY:
    subprocess.run("apt-get -qq update && apt-get -qq install -y openssh-server > /dev/null", shell=True, check=True)
    os.makedirs("/root/.ssh", mode=0o700, exist_ok=True); os.makedirs("/run/sshd", exist_ok=True)
    with open("/root/.ssh/authorized_keys", "w") as f:
        f.write(SSH_PUBKEY.strip() + "\\n")
    os.chmod("/root/.ssh/authorized_keys", 0o600)
    # sshd riêng với file cấu hình riêng (ảnh Colab có sẵn sshd_config cổng 2222, không đụng tới)
    with open("/etc/ssh/sshd_colab.conf", "w") as f:
        f.write("Port 2200\\nListenAddress 127.0.0.1\\nPermitRootLogin prohibit-password\\nPubkeyAuthentication yes\\n"
                "PasswordAuthentication no\\nKbdInteractiveAuthentication no\\nUsePAM no\\n"
                "AuthorizedKeysFile .ssh/authorized_keys\\nPidFile /run/sshd_colab.pid\\n"
                "Subsystem sftp /usr/lib/openssh/sftp-server\\n")
    # shell SSH dùng cùng môi trường với notebook (PATH, CUDA...), trừ token
    with open("/root/.colab_env", "w") as f:
        for k, v in os.environ.items():
            if re.fullmatch(r"[A-Z_][A-Z0-9_]*", k) and "TOKEN" not in k and "SECRET" not in k:
                f.write(f"export {k}={v!r}\\n")
    rc = open("/root/.bashrc").read()
    if "colab_env" not in rc:   # đầu file: .bashrc của Ubuntu thoát sớm với shell không tương tác (ssh host lệnh)
        open("/root/.bashrc", "w").write("[ -f /root/.colab_env ] && . /root/.colab_env\\n" + rc)
    subprocess.run("ssh-keygen -A >/dev/null; [ -f /run/sshd_colab.pid ] && kill $(cat /run/sshd_colab.pid); "
                   "/usr/sbin/sshd -f /etc/ssh/sshd_colab.conf", shell=True, check=True)
    if not os.path.exists("/usr/local/bin/cloudflared"):
        subprocess.run("wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/"
                       "latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared", shell=True, check=True)
    # tunnel nhanh không cần tài khoản; Cloudflare trả 429 nếu tạo nhiều tunnel liền nhau: chờ rồi thử lại
    host = None
    for attempt in range(8):
        subprocess.run("pkill -f '^cloudflared tunnel'", shell=True)
        subprocess.Popen("cloudflared tunnel --no-autoupdate --url ssh://127.0.0.1:2200 > /content/cloudflared.log 2>&1",
                         shell=True)
        for _ in range(60):
            time.sleep(1)
            log = open("/content/cloudflared.log").read()
            m = re.search(r"https://([a-z0-9-]+\\.trycloudflare\\.com)", log)
            if m or "provisioning failed" in log:
                break
        if m:
            host = m.group(1); break
        print(f"tạo tunnel lỗi (lần {attempt + 1}/8): {log.strip().splitlines()[-1][:150]}; thử lại sau 90 s")
        time.sleep(90)
    print("SSH host:", host) if host else print(log[-2000:])
'''),
        md("## 2. Code của repo\n"
           "`qwen-asr` ghim `transformers==4.57.6`, bản này cần `huggingface_hub<1`. Nếu pip báo cần restart thì "
           "Runtime → Restart session rồi chạy lại từ mục 1."),
        code(f"""
import os, shlex
if not os.path.isdir(f"{{WORK}}/.git"):
    !git clone -q {REPO_URL} "{{WORK}}"
!git -C "{{WORK}}" fetch -q origin && git -C "{{WORK}}" checkout -q {{REPO_REF}} && (git -C "{{WORK}}" pull -q --ff-only || true)
!git -C "{{WORK}}" log --oneline -1
# torch có sẵn trên Colab: pip chỉ cài phần còn thiếu
!pip install -q -e "{{WORK}}[all]"
%cd {{WORK}}
args = ["python", "-m", "qwen3_asr_vi.pipeline", "--hf", HF_DATA_REPO, "--transcripts", TRANSCRIPTS, "--exp-dir", EXP_DIR,
        "--eval-limit", str(100 if QUICK_TEST else EVAL_LIMIT)] + (["--smoke"] if QUICK_TEST else [])
for o in OVERRIDES:
    args += ["--set", o]
args += ["--compare", *([] if QUICK_TEST else COMPARE)]
PIPELINE = shlex.join(args)   # mỗi mục bên dưới chạy một vài bước (--stages) của cùng lệnh này
print(PIPELINE)
"""),
        md("## 3. Dữ liệu\n"
           "Tải audio họp và transcript, sinh `train/val/test.jsonl`, rồi tải ~5 GB dữ liệu công khai và đổi sang wav 16 kHz "
           "(20-30 phút). Không dùng tập test nào của mục 6. Phần đã có thì bỏ qua."),
        code("""
%cd {WORK}
!{PIPELINE} --stages data,prepare,mix
"""),
        md("## 4. Mốc so sánh: model gốc (chưa fine-tune)"),
        code("""
%cd {WORK}
!{PIPELINE} --stages baseline
"""),
        md("## 5. Train\n"
           "Batch chọn theo VRAM, batch hiệu dụng 64 câu. Chạy lại ô này sau khi Colab ngắt: tự train tiếp từ "
           "checkpoint mới nhất trong `EXP_DIR`. Log có `eval_wer_<tập dev>`; checkpoint tốt nhất theo `eval_wer`."),
        code("""
# Train chạy TRỰC TIẾP trong ô (giữ ô mở). Hoặc dùng ô CHẠY NỀN bên dưới; chỉ chạy MỘT trong hai.
%cd {WORK}
!{PIPELINE} --stages train
"""),
        code("""
# CHẠY NỀN (ô trả về ngay): train, rồi tự đánh giá mục 6 (test họp + 6 tập công khai). Không tự push.
import subprocess
STAGES = "train,eval" if QUICK_TEST else "train,eval,bench"
proc = subprocess.Popen(shlex.split(f"{PIPELINE} --stages {STAGES}"), cwd=WORK, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, start_new_session=True)
print("PID", proc.pid, "| log:", f"{EXP_DIR}/pipeline.log")
"""),
        code("""
# Tiến độ của lần chạy nền: chạy lại ô này bất cứ lúc nào (WAIT giây: chờ trước khi đọc log)
import re, time
WAIT = 0
time.sleep(WAIT)
with open(f"{EXP_DIR}/pipeline.log", encoding="utf-8", errors="ignore") as f:
    lines = [l for l in re.split(r"[\\r\\n]+", f.read()) if l.strip()]
keep = [l for l in lines if re.search(r"^\\$|loss|eval_wer|mix|resume|best|done|lỗi|rror|Traceback|params|WER|it/s|s/it", l)]
print("\\n".join(keep[-15:]))
print("đang chạy:", proc.poll() is None if "proc" in globals() else "?")
!nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
"""),
        md("## 6. Đánh giá: model gốc, v1, bản mới\n"
           "WER đã đổi số viết bằng chữ số sang chữ (`wer_raw`: không đổi, như cách tính của v1). Giới hạn token sinh "
           "theo độ dài audio (chặn vòng lặp). Kết quả từng câu: `EXP_DIR/eval/*.tsv`. Bỏ qua phần đã đo."),
        code("""
%cd {WORK}
!{PIPELINE} --stages eval
"""),
        md("Thử vài câu test: transcript gốc (REF) và kết quả của model fine-tune (HYP)."),
        code("""
import json, random, sys
sys.path.insert(0, f"{WORK}/src")   # kernel đã chạy trước khi pip install -e: thêm src/ để import được
from qwen3_asr_vi.core.text import transcript
from qwen3_asr_vi.inference.transcribe import load, transcribe
asr = load(f"{EXP_DIR}/final")
with open(f"{WORK}/data/{'asr_smoke' if QUICK_TEST else 'asr'}/test.jsonl", encoding="utf-8") as f:
    rows = [json.loads(l) for l in f]
for r in random.Random(1).sample(rows, 5):
    print("REF:", transcript(r["text"])); print("HYP:", transcribe(asr, r["audio"])[1]); print()
"""),
        md("### Tập test công khai\n"
           "Không dùng khi train. Tiếng Việt: VIVOS, Common Voice 17, FLEURS vi. Việt chen Anh: "
           "ViEn-CS-Speech. Tiếng Anh (ép `English`): LibriSpeech test-clean, FLEURS en. Tải ~7.5 GB, đổi audio "
           "sang wav 16 kHz. Kết quả: `EXP_DIR/eval_public/<tên>/`. Chạy lại ô thì bỏ qua tập đã đo."),
        code("""
%cd {WORK}
!{PIPELINE} --stages bench
"""),
        md("## 7. Push lên Hugging Face (tuỳ chọn)\n"
           "Đổi trọng số sang bf16, kèm model card có bảng WER ở mục 6. Sửa `--train-desc` nếu cấu hình train khác v3."),
        code(f"""
import glob, os, shlex
%cd {{WORK}}
if PUSH_TO_HF:
    cmd = ["python", "-m", "qwen3_asr_vi.hub.push", f"{{EXP_DIR}}/final", HF_MODEL_REPO, "--base", "{BASE_MODEL}",
           "--summary", f"{{EXP_DIR}}/eval/summary.json", "--public"]
    for f in sorted(glob.glob(f"{{EXP_DIR}}/eval_public/*/summary.json")):
        cmd.append(f"{{os.path.basename(os.path.dirname(f))}}={{f}}")
    cmd = shlex.join(cmd)
    !{{cmd}}
else:
    print("PUSH_TO_HF = False: bỏ qua")
"""),
    ]


if __name__ == "__main__":
    write_notebook("colab_finetune.ipynb", cells(), "L4")
