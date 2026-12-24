"""TC-AN: kiem thu trich xuat dac trung tin hieu (Mel, MFCC, Chroma, RMS, ZCR)."""
import numpy as np
import soundfile as sf

from lyricssearch.audio_analysis import extract_audio_features, get_feature_summary
from tests.conftest import SR


def test_an01_feature_shapes(wav_path):
    f = extract_audio_features(wav_path)
    T = f["mfccs"].shape[1]
    assert f["mfccs"].shape == (13, T)
    assert f["chroma"].shape == (12, T)
    assert f["mel_spec_db"].shape == (128, T)
    assert len(f["rms"]) == T and len(f["zcr"]) == T and len(f["spectral_centroid"]) == T


def test_an02_duration_and_sr(wav_path):
    f = extract_audio_features(wav_path)
    assert f["sr"] == SR
    assert abs(f["duration"] - 10.0) < 0.05


def test_an03_value_ranges(wav_path):
    f = extract_audio_features(wav_path)
    assert (f["zcr"] >= 0).all() and (f["zcr"] <= 1).all()
    assert (f["rms"] >= 0).all()
    assert f["mel_spec_db"].max() <= 1e-6


def test_an04_summary_keys(wav_path):
    s = get_feature_summary(extract_audio_features(wav_path))
    assert {"sample_rate", "duration", "mfcc_shape", "mel_spec_shape"} <= set(s)


def test_an05_pure_tone_centroid_near_frequency(tmp_path):
    t = np.arange(3 * SR) / SR
    p = tmp_path / "tone.wav"
    sf.write(p, (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), SR)
    f = extract_audio_features(str(p))
    assert abs(np.median(f["spectral_centroid"]) - 1000) < 80
