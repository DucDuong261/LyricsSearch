"""TC-SV / TC-AS: kiem thu ham tien ich cua server va ASR (khong can mo hinh)."""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.api


def test_sv01_resolve_path_relative_becomes_absolute():
    import webapp.server as srv
    p = srv._resolve_path("dataset/snippets/a.wav")
    assert os.path.isabs(p) and p.replace("\\", "/").endswith("dataset/snippets/a.wav")


def test_sv02_resolve_path_backslash_normalised():
    """Dau gach cheo nguoc trong duong dan tho (do Windows ghi) phai duoc doi thanh '/'."""
    import webapp.server as srv
    p = srv._resolve_path("dataset\\snippets\\a.wav")
    assert "dataset\\snippets" not in p and p.endswith("dataset/snippets/a.wav")


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_sv03_resolve_path_invalid_returns_empty(bad):
    import webapp.server as srv
    assert srv._resolve_path(bad) == ""


def test_sv04_audio_url_outside_dataset_is_none(tmp_path):
    import webapp.server as srv
    f = tmp_path / "x.wav"
    f.write_bytes(b"x")
    assert srv._audio_url(str(f)) is None


def test_sv05_audio_url_missing_file_is_none():
    import webapp.server as srv
    assert srv._audio_url("") is None
    assert srv._audio_url("Z:/khong/ton/tai.wav") is None


def test_sv06_serialize_converts_numpy_and_drops_paths():
    import webapp.server as srv
    out = srv._serialize({"title": "t", "score": np.float32(0.5), "n": np.int64(3),
                          "audio_path": "x", "ref_entry": object()})
    assert out["score"] == 0.5 and isinstance(out["score"], float)
    assert isinstance(out["n"], int)
    assert "audio_path" not in out and "ref_entry" not in out and "audio_url" in out


def test_sv07_lyrics_payload_keeps_close_runner_up_only():
    import webapp.server as srv
    thr = srv.LYRICS_SEARCH_THRESHOLD
    res = [{"score": thr + 0.2}, {"score": thr + 0.15}, {"score": thr - 0.2}]
    out = srv._lyrics_payload(res)
    assert len(out["results"]) == 2


def test_sv08_lyrics_payload_empty_results_message():
    import webapp.server as srv
    assert "error" in srv._lyrics_payload([])


def test_sv09_clean_removes_warning_emoji():
    import webapp.server as srv
    assert srv._clean("\u26a0\ufe0f Qua ngan") == "Qua ngan"


def test_as01_collapse_repeats_trims_hallucination():
    from lyricssearch.asr_engine import collapse_repeats
    assert collapse_repeats("em oi em oi em oi em oi") == "em oi em oi"


def test_as02_collapse_repeats_keeps_normal_text():
    from lyricssearch.asr_engine import collapse_repeats
    s = "toi nho em rat nhieu"
    assert collapse_repeats(s) == s


def test_as03_collapse_repeats_short_and_empty():
    from lyricssearch.asr_engine import collapse_repeats
    assert collapse_repeats("") == ""
    assert collapse_repeats(None) == ""
    assert collapse_repeats("a b") == "a b"


def test_sv06_audio_url_remaps_foreign_absolute_path(tmp_path, monkeypatch):
    """Duong dan tuyet doi cua may khac (D:/... luu trong DB) duoc anh xa theo ten tep vao dataset/snippets."""
    import webapp.server as srv
    snip = tmp_path / "snippets"
    snip.mkdir()
    (snip / "abc.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(srv, "DATASET_DIR", tmp_path)
    url = srv._audio_url("D:/Bob/TaiLieuHoc/LyricsSearch/dataset/snippets/abc.wav")
    assert url == "/media/snippets/abc.wav"
    assert srv._audio_url("D:/khac/khong_co.wav") is None
