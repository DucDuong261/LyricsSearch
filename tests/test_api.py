"""TC-API: kiem thu API Starlette voi mo hinh gia (khong can MongoDB, Whisper, CLAP)."""
import glob
import os
import tempfile

import pytest
from starlette.testclient import TestClient

pytestmark = pytest.mark.api


class FakeRetriever:
    def __init__(self, score=0.9):
        self.score = score

    def search(self, text, top_k=3, **kw):
        return [{"video_id": "vid1", "title": "Bai A", "artist": "Ca si A", "matched_line": text,
                 "score": self.score, "lyrics_score": self.score, "audio_path": "", "full_lyrics": "loi"}]


@pytest.fixture
def client(monkeypatch):
    import webapp.server as srv
    monkeypatch.setitem(srv._state, "ready", True)
    monkeypatch.setitem(srv._models, "retriever", FakeRetriever())
    return TestClient(srv.app), srv


def test_api01_status_endpoint(client):
    c, _ = client
    r = c.get("/api/status")
    assert r.status_code == 200 and "ready" in r.json()


def test_api02_not_ready_returns_503(monkeypatch):
    import webapp.server as srv
    monkeypatch.setitem(srv._state, "ready", False)
    r = TestClient(srv.app).post("/api/search/text", json={"query": "mot cau hat"})
    assert r.status_code == 503


def test_api03_short_text_query_rejected(client):
    c, _ = client
    assert c.post("/api/search/text", json={"query": "ab"}).status_code == 400


def test_api04_text_search_ok(client):
    c, _ = client
    r = c.post("/api/search/text", json={"query": "ben em bao lau"})
    assert r.status_code == 200
    assert r.json()["results"][0]["title"] == "Bai A"


def test_api05_below_threshold_returns_error_message(client, monkeypatch):
    c, srv = client
    monkeypatch.setitem(srv._models, "retriever", FakeRetriever(score=0.3))
    body = c.post("/api/search/text", json={"query": "mot cau hat la"}).json()
    assert "error" in body and "results" not in body


def test_api06_invalid_audio_mode_404(client):
    c, _ = client
    assert c.post("/api/search/audio/unknown", files={"audio": ("a.wav", b"x")}).status_code == 404


def test_api07_missing_audio_field_400(client):
    c, _ = client
    assert c.post("/api/search/audio/hybrid", data={"x": "1"}).status_code == 400


def test_api08_corrupt_audio_reports_error_not_500(client):
    c, _ = client
    r = c.post("/api/search/audio/lyrics", files={"audio": ("bad.wav", b"this is not audio")})
    assert r.status_code == 200 and "error" in r.json()


def test_api09_too_short_audio_message(client, short_wav):
    c, _ = client
    with open(short_wav, "rb") as f:
        r = c.post("/api/search/audio/lyrics", files={"audio": ("s.wav", f.read())})
    assert "quá ngắn" in r.json().get("error", "")


def test_api10_upload_temp_file_removed(client, short_wav):
    c, _ = client
    pat = os.path.join(tempfile.gettempdir(), "*.wav")
    before = set(glob.glob(pat))
    with open(short_wav, "rb") as f:
        c.post("/api/search/audio/lyrics", files={"audio": ("s.wav", f.read())})
    assert set(glob.glob(pat)) <= before
