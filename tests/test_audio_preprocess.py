"""TC-PP: kiem thu tien xu ly tin hieu (khu nhieu, chuan hoa RMS, VAD)."""
import numpy as np

from tests.conftest import make_music, SR


def _snr_db(clean, noisy):
    noise = noisy - clean
    return 10 * np.log10(np.sum(clean ** 2) / np.sum(noise ** 2))


def test_pp01_module_imports():
    """Module phai import duoc tren moi truong cai tu requirements.txt."""
    from lyricssearch import audio_preprocess  # noqa: F401


def test_pp02_normalize_hits_target_rms():
    from lyricssearch.audio_preprocess import normalize_audio
    y = make_music(3.0) * 0.05
    out = normalize_audio(y, target_rms=0.1)
    assert abs(np.sqrt(np.mean(out ** 2)) - 0.1) < 5e-3


def test_pp03_normalize_clips_to_unit_range():
    from lyricssearch.audio_preprocess import normalize_audio
    y = np.zeros(SR, dtype=np.float32)
    y[100] = 1.0
    out = normalize_audio(y, target_rms=0.1)
    assert np.abs(out).max() <= 1.0


def test_pp04_normalize_silence():
    from lyricssearch.audio_preprocess import normalize_audio
    y = np.zeros(1000, dtype=np.float32)
    assert np.array_equal(normalize_audio(y), y)


def test_pp05_vad_finds_segment_between_silences():
    from lyricssearch.audio_preprocess import detect_voice_segments
    y = np.zeros(6 * SR, dtype=np.float32)
    y[2 * SR:4 * SR] = make_music(2.0)
    segs = detect_voice_segments(y, SR)
    assert len(segs) == 1
    s, e = segs[0]
    assert abs(s - 2.0) < 0.3 and abs(e - 4.0) < 0.3


def test_pp06_vad_all_silence_returns_empty():
    from lyricssearch.audio_preprocess import detect_voice_segments
    assert detect_voice_segments(np.zeros(3 * SR, dtype=np.float32), SR) == []


def test_pp07_vad_drops_too_short_segments():
    from lyricssearch.audio_preprocess import detect_voice_segments
    y = np.zeros(4 * SR, dtype=np.float32)
    n = int(0.2 * SR)
    y[SR:SR + n] = 0.8 * np.sin(2 * np.pi * 440 * np.arange(n) / SR)
    assert detect_voice_segments(y, SR, min_duration=0.5) == []


def test_pp08_extract_voice_only_shortens_signal():
    from lyricssearch.audio_preprocess import extract_voice_only
    y = np.zeros(6 * SR, dtype=np.float32)
    y[2 * SR:4 * SR] = make_music(2.0)
    out = extract_voice_only(y, SR)
    assert 1.5 * SR < len(out) < 2.8 * SR


def test_pp09_denoise_never_degrades_clean_signal():
    """DEF-03: voi tin hieu kha sach (SNR ~9 dB) khu nhieu khong duoc lam SNR giam."""
    from lyricssearch.audio_preprocess import reduce_noise
    clean = make_music(5.0)
    rng = np.random.default_rng(1)
    noisy = (clean + 0.05 * rng.standard_normal(len(clean))).astype(np.float32)
    den = reduce_noise(noisy, SR)
    assert _snr_db(clean, den) >= _snr_db(clean, noisy) - 0.1


def test_pp11_denoise_improves_noisy_signal():
    from lyricssearch.audio_preprocess import reduce_noise
    clean = make_music(5.0)
    rng = np.random.default_rng(1)
    noisy = (clean + 0.1 * rng.standard_normal(len(clean))).astype(np.float32)
    den = reduce_noise(noisy, SR)
    assert _snr_db(clean, den) > _snr_db(clean, noisy) + 1.0


def test_pp10_preprocess_pipeline_info(wav_path, tmp_path):
    from lyricssearch.audio_preprocess import preprocess_audio
    out_path = str(tmp_path / "out.wav")
    y, sr, info = preprocess_audio(wav_path, SR, save_path=out_path)
    assert sr == SR and len(y) > 0
    for k in ("original_rms", "final_rms", "voice_ratio", "total_duration", "voice_segments"):
        assert k in info
    assert 0.0 <= info["voice_ratio"] <= 1.0
    assert (tmp_path / "out.wav").exists()
