"""TC-EN: kiem thu audio_encoder. Phan nhe (khong can mo hinh) va phan cham (CLAP that)."""
import numpy as np
import pytest

pytest.importorskip("laion_clap")
from lyricssearch import audio_encoder  # noqa: E402
from tests.conftest import snippet_files, make_music, SR  # noqa: E402


def test_en01_validate_duration_short(short_wav):
    ok, dur, msg = audio_encoder.validate_audio_duration(short_wav, min_duration=5.0)
    assert not ok and abs(dur - 2.0) < 0.05 and "quá ngắn" in msg


def test_en02_validate_duration_ok(wav_path):
    ok, dur, _ = audio_encoder.validate_audio_duration(wav_path, min_duration=5.0)
    assert ok and abs(dur - 10.0) < 0.05


def test_en03_validate_duration_missing_file(tmp_path):
    ok, dur, msg = audio_encoder.validate_audio_duration(str(tmp_path / "none.wav"))
    assert not ok and dur == 0.0 and "Lỗi" in msg


def test_en04_search_skips_when_qdrant_down(monkeypatch, music):
    monkeypatch.setattr(audio_encoder, "qdrant_available", lambda: False)
    res, msg = audio_encoder.search_by_audio_array(music, SR)
    assert res == [] and "Qdrant" in msg


def test_en05_qdrant_unreachable_marks_down(monkeypatch):
    from lyricssearch import config
    monkeypatch.setattr(config, "QDRANT_PORT", 1)
    monkeypatch.setattr(audio_encoder, "_qdrant_down_until", 0.0)
    assert audio_encoder.qdrant_available() is False
    assert audio_encoder._qdrant_down_until > 0.0     # trang thai loi duoc ghi nho


@pytest.mark.slow
def test_en06_embedding_shape_and_unit_scale(music):
    e = audio_encoder.encode_audio_array(music, SR)
    assert e.shape == (512,) and np.isfinite(e).all() and np.linalg.norm(e) > 0


@pytest.mark.slow
def test_en07_same_clip_embeds_identically(music):
    a = audio_encoder.encode_audio_array(music, SR)
    b = audio_encoder.encode_audio_array(music.copy(), SR)
    assert np.allclose(a, b, atol=1e-4)


@pytest.mark.slow
def test_en08_embedding_invariant_to_loudness(music):
    """DEF-06: dao dong am luong khong duoc lam doi huong vector (cosine > 0.99)."""
    a = audio_encoder.encode_audio_array(music, SR)
    b = audio_encoder.encode_audio_array(music * 0.3, SR)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.99


@pytest.mark.slow
def test_en09_self_retrieval_top1_on_real_snippets():
    files = snippet_files(12)
    if len(files) < 12:
        pytest.skip("thieu dataset/snippets")
    import librosa
    E = []
    for f in files:
        y, _ = librosa.load(f, sr=SR, mono=True)
        e = audio_encoder.encode_audio_array(y[:10 * SR], SR)
        E.append(e / np.linalg.norm(e))
    E = np.stack(E)
    hits = sum(int(np.argmax(E @ E[i]) == i) for i in range(len(files)))
    assert hits == len(files)
