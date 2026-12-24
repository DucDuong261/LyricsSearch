"""
Module: audio_utils.py
======================
Tiện ích âm thanh dùng chung: giải mã file MỘT lần, chọn đoạn nhiều năng lượng nhất.
"""

import numpy as np

from lyricssearch.config import SAMPLE_RATE


def load_audio(path, sr=SAMPLE_RATE):
    """Giải mã file → mono float32 ở tần số sr. Ưu tiên soundfile (nhanh), fallback librosa."""
    import librosa
    try:
        import soundfile as sf
        y, file_sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        return np.ascontiguousarray(y, dtype=np.float32)
    except Exception:
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y.astype(np.float32)


def best_window(y, sr=SAMPLE_RATE, max_sec=15.0):
    """
    Nếu y dài hơn max_sec, trả về đoạn max_sec giây có tổng năng lượng (RMS²) lớn nhất —
    thường là đoạn có giọng hát rõ nhất. Ngắn hơn thì giữ nguyên.
    """
    n = int(max_sec * sr)
    if len(y) <= n:
        return y
    hop = sr // 10  # khung 100ms
    frames = len(y) // hop
    energy = np.square(y[: frames * hop].reshape(frames, hop)).sum(axis=1)
    win = n // hop
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    sums = csum[win:] - csum[:-win]
    start = int(np.argmax(sums)) * hop
    return y[start:start + n]


def peak_normalize(y, target=0.95):
    """Chuẩn hóa biên độ — ghi âm mic thường nhỏ, Whisper/CLAP ổn định hơn khi biên độ đủ."""
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 1e-4:
        return y
    return (y * (target / peak)).astype(np.float32)
