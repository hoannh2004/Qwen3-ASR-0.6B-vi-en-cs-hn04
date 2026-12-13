"""Đọc audio 16 kHz mono và đổi định dạng bằng ffmpeg."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """-> float32 mono; chỉ resample khi file khác tần số (dữ liệu đã chuẩn bị là 16 kHz)."""
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    return wav


def to_wav16k(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    str(dst)], check=True)
