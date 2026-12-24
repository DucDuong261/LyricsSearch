"""TC-FU / TC-CF: kiem thu hop nhat diem va cau hinh he thong."""
import math
import re

import pytest

from lyricssearch import config
from lyricssearch.hybrid_engine import _fuse
from tests.conftest import ROOT


def _lyr(vid, s):
    return {"video_id": vid, "title": vid, "artist": "a", "audio_path": "",
            "lyrics_score": s, "score": s, "matched_line": ""}


def _aud(vid, s):
    return {"video_id": vid, "title": vid, "artist": "a", "audio_path": "", "audio_score": s}


def test_fu01_both_branches_formula():
    r = _fuse([_lyr("x", 0.8)], [_aud("x", 0.6)], True)[0]
    expected = config.HYBRID_WEIGHT_LYRICS * 0.8 + config.HYBRID_WEIGHT_AUDIO * 0.6 + config.HYBRID_AGREEMENT_BONUS
    assert math.isclose(r["final_score"], expected, rel_tol=1e-9) and r["source"] == "both"


def test_fu02_lyrics_only_penalty():
    r = _fuse([_lyr("x", 0.8)], [], True)[0]
    assert math.isclose(r["final_score"], 0.72, rel_tol=1e-9)


def test_fu03_audio_only_penalty():
    r = _fuse([], [_aud("y", 0.8)], True)[0]
    assert math.isclose(r["final_score"], 0.76, rel_tol=1e-9)


def test_fu04_score_clipped_to_unit():
    r = _fuse([_lyr("x", 1.0)], [_aud("x", 1.0)], True)[0]
    assert r["final_score"] <= 1.0


def test_fu05_ranking_descending():
    res = _fuse([_lyr("a", 0.9), _lyr("b", 0.5)], [_aud("b", 0.9)], True)
    scores = [x["final_score"] for x in res]
    assert scores == sorted(scores, reverse=True)


def test_fu06_agreement_beats_single_branch():
    res = _fuse([_lyr("a", 0.7), _lyr("b", 0.7)], [_aud("b", 0.7)], True)
    assert res[0]["video_id"] == "b"


def test_fu07_no_valid_lyrics_uses_audio_only_weights():
    r = _fuse([_lyr("x", 0.99)], [_aud("x", 0.5)], False)[0]
    assert math.isclose(r["final_score"], 0.5 + config.HYBRID_AGREEMENT_BONUS, rel_tol=1e-9)


def test_cf01_hybrid_weights_sum_to_one():
    assert math.isclose(config.HYBRID_WEIGHT_LYRICS + config.HYBRID_WEIGHT_AUDIO, 1.0)


def test_cf02_retriever_weights_sum_to_one():
    s = config.RETRIEVER_WEIGHT_SBERT + config.RETRIEVER_WEIGHT_NGRAM + config.RETRIEVER_WEIGHT_FUZZY
    assert math.isclose(s, 1.0)


def test_cf03_min_less_than_max_query():
    assert config.MIN_AUDIO_DURATION < config.MAX_QUERY_DURATION


def test_cf04_clap_model_name_matches_loaded_checkpoint():
    """Ten mo hinh trong config phai mo ta dung kien truc ma audio_encoder that su nap."""
    src = (ROOT / "lyricssearch" / "audio_encoder.py").read_text(encoding="utf-8")
    amodel = re.search(r"amodel\s*=\s*['\"]([^'\"]+)['\"]", src).group(1)
    assert amodel.lower() in config.CLAP_MODEL.lower()


def test_cf05_requirements_cover_imports():
    """Moi thu vien ben thu ba duoc import boi module cua he thong phai co trong requirements.txt."""
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8", errors="ignore").lower().replace("_", "-")
    for mod in ("noisereduce", "librosa", "soundfile", "laion-clap", "faiss", "starlette"):
        assert mod in req, f"{mod} thieu trong requirements.txt"
