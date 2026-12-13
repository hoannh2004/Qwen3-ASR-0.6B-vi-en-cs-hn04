"""Nhãn "language X<asr_text>..." của Qwen3-ASR và chuẩn hoá text để so khớp / tính WER."""
from __future__ import annotations

import re
import unicodedata

TAG = "<asr_text>"


def make_label(text: str, language: str = "Vietnamese") -> str:
    """Transcript -> phần trả lời mà model học sinh ra."""
    return f"language {language}{TAG}{text}"


def transcript(label: str) -> str:
    """Phần trả lời -> transcript (bỏ tiền tố ngôn ngữ)."""
    return label.split(TAG, 1)[-1]


def norm_text(s: str) -> str:
    """Chuẩn hoá để so khớp/tính WER: NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng."""
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s%]", " ", s)
    return " ".join(s.split())


def norm_wer(s: str, language: str = "Vietnamese") -> str:
    """Chuẩn hoá để tính WER: như norm_text, thêm đổi số viết bằng chữ số sang chữ (num2words), để "98" và
    "chín mươi tám" khớp nhau (tiếng Anh: năm 1100-2099 đọc kiểu "nineteen ninety"). Không có num2words thì giữ số."""
    s = unicodedata.normalize("NFC", s)
    en = language == "English"
    try:
        from num2words import num2words
    except ImportError:
        return norm_text(s)
    lang = "en" if en else "vi"
    if en:   # năm đứng riêng (không thuộc 1,250 hay 3.1415)
        s = re.sub(r"(?<![\d,.])(1[1-9]\d\d|20\d\d)(?![\d]|[,.]\d)",
                   lambda m: " " + num2words(int(m.group()), lang=lang, to="year") + " ", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)" if en else r"(?<=\d)\.(?=\d{3}\b)", "", s)   # dấu phân cách nghìn
    s = s.replace("%", " percent " if en else " phần trăm ")
    s = re.sub(r"\d{1,15}", lambda m: " " + num2words(int(m.group()), lang=lang) + " ", s)
    return norm_text(s)
