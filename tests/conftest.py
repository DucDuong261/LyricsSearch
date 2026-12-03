"""Fixture dung chung cho bo kiem thu. Sinh tin hieu tong hop de test khong phu thuoc du lieu that."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 16000


def make_music(duration=10.0, sr=SR, seed=0, f0=220.0):
    """Tin hieu giong nhac: chuoi not co hoa am, bao hinh suy giam."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sr)) / sr
    y = np.zeros_like(t)
    note_len = 0.5
    for k in range(int(duration / note_len)):
        f = f0 * 2 ** (rng.integers(0, 12) / 12)
        seg = (t >= k * note_len) & (t < (k + 1) * note_len)
        tt = t[seg] - k * note_len
        env = np.exp(-4 * tt)
        y[seg] = env * sum(np.sin(2 * np.pi * f * h * tt) / h for h in (1, 2, 3))
    y /= max(1e-9, np.abs(y).max())
    return (0.5 * y).astype(np.float32)


@pytest.fixture
def music():
    return make_music()


@pytest.fixture
def wav_path(tmp_path, music):
    p = tmp_path / "music.wav"
    sf.write(p, music, SR)
    return str(p)


@pytest.fixture
def short_wav(tmp_path):
    p = tmp_path / "short.wav"
    sf.write(p, make_music(2.0), SR)
    return str(p)


def snippet_files(limit=None):
    d = ROOT / "dataset" / "snippets"
    files = sorted(d.glob("*.wav")) if d.exists() else []
    return files[:limit] if limit else files
