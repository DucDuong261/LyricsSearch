"""TC-AU: kiem thu audio_utils (giai ma, chon cua so nang luong, chuan hoa dinh)."""
import numpy as np
import pytest
import soundfile as sf

from lyricssearch.audio_utils import load_audio, best_window, peak_normalize
from tests.conftest import make_music, SR


def test_au01_load_resamples_to_16k_mono(tmp_path):
    sr0 = 44100
    y = make_music(3.0, sr=sr0)
    stereo = np.stack([y, y * 0.5], axis=1)
    p = tmp_path / "st.wav"
    sf.write(p, stereo, sr0)
    out = load_audio(str(p))
    assert out.ndim == 1 and out.dtype == np.float32
    assert abs(len(out) - 3 * SR) <= 2


def test_au02_load_missing_file_raises(tmp_path):
    with pytest.raises(Exception):
        load_audio(str(tmp_path / "nope.wav"))


def test_au03_best_window_keeps_short_signal():
    y = make_music(5.0)
    assert np.array_equal(best_window(y, SR, 15.0), y)


def test_au04_best_window_length_exact():
    y = make_music(40.0)
    out = best_window(y, SR, 15.0)
    assert len(out) == 15 * SR


def test_au05_best_window_selects_loud_region():
    y = np.zeros(30 * SR, dtype=np.float32)
    burst = make_music(5.0)
    y[20 * SR:25 * SR] = burst
    out = best_window(y, SR, 6.0)
    assert np.square(out).sum() >= 0.98 * np.square(burst).sum()


def test_au06_best_window_non_multiple_of_hop():
    y = make_music(20.0, sr=SR)
    out = best_window(y, SR, 7.3)
    assert len(out) == int(7.3 * SR)


def test_au07_peak_normalize_target():
    y = make_music(2.0) * 0.1
    out = peak_normalize(y, 0.95)
    assert abs(np.abs(out).max() - 0.95) < 1e-3


def test_au08_peak_normalize_silence_unchanged():
    y = np.zeros(1000, dtype=np.float32)
    assert np.array_equal(peak_normalize(y), y)


def test_au09_peak_normalize_empty():
    assert len(peak_normalize(np.array([], dtype=np.float32))) == 0
