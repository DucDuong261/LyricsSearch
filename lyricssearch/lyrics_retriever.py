"""
Module: lyrics_retriever.py
===========================
Tìm bài hát từ văn bản (transcript Whisper hoặc người dùng gõ) — CHỊU LỖI ASR.

Ba tín hiệu được kết hợp ở cấp BÀI HÁT (không chỉ chunk đơn lẻ):
  1. SBERT + FAISS (ngữ nghĩa)            — bắt được câu diễn đạt gần nghĩa
  2. N-gram ký tự (TF-IDF, char_wb 2-4)   — chịu lỗi chính tả, sai dấu, sai 1-2 âm tiết
  3. Khớp mờ cục bộ (rapidfuzz.partial_ratio) trên toàn bộ lời của bài ứng viên

Tín hiệu 2 và 3 chạy trên "khóa ngữ âm": bỏ dấu thanh + dấu mũ, gộp các phụ âm
mà Whisper/giọng vùng miền hay nhầm (tr/ch, s/x, r/d/gi, n/ng cuối, c/t cuối...).

Toàn bộ thông tin bài hát được nạp sẵn vào RAM (~2k bài) → không truy vấn MongoDB
trong lúc tìm kiếm.
"""

import re
import time
import unicodedata

import numpy as np

from lyricssearch.config import (
    RETRIEVER_WEIGHT_SBERT, RETRIEVER_WEIGHT_NGRAM, RETRIEVER_WEIGHT_FUZZY,
    RETRIEVER_WINDOW_LINES, RETRIEVER_CANDIDATES, PROJECT_ROOT,
)

BASE_DIR = str(PROJECT_ROOT)
_LRC_TAG = re.compile(r"\[\d+:\d+(?:\.\d+)?\]")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")

# Gộp phụ âm đầu dễ nhầm (thứ tự quan trọng: dài trước ngắn)
_INITIALS = [
    ("ngh", "ng"), ("gh", "g"), ("tr", "ch"), ("gi", "d"), ("qu", "cu"),
    ("ph", "f"), ("r", "d"), ("s", "x"), ("k", "c"),
]
# Gộp âm cuối dễ nhầm (giọng Nam / lỗi ASR)
_FINALS = [("nh", "n"), ("ng", "n"), ("c", "t"), ("ch", "t")]


def fold(text):
    """Chữ thường, bỏ toàn bộ dấu tiếng Việt, đ→d, chỉ giữ a-z0-9 và khoảng trắng."""
    text = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return _SPACES.sub(" ", _NON_ALNUM.sub(" ", text)).strip()


def has_diacritics(text):
    """True nếu văn bản có dấu tiếng Việt (đ, dấu thanh, dấu mũ...)."""
    t = (text or "").lower()
    return any(ch == "đ" or unicodedata.decomposition(ch) for ch in t if ch.isalpha())


def _phonetic_syllable(s):
    for a, b in _INITIALS:
        if s.startswith(a):
            rest = s[len(a):]
            if a == "gi" and not rest:  # "gì" → "di"
                rest = "i"
            s = b + rest
            break
    for a, b in _FINALS:
        if len(s) > len(a) + 1 and s.endswith(a):
            s = s[: -len(a)] + b
            break
    return s.replace("y", "i")


def phonetic_key(text):
    """Khóa ngữ âm dùng cho so khớp chịu lỗi."""
    return " ".join(_phonetic_syllable(s) for s in fold(text).split())


def _lyric_lines(full_text):
    text = _LRC_TAG.sub("", full_text or "")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _resolve_path(raw_path):
    import os
    if not isinstance(raw_path, str) or not raw_path.strip():
        return ""
    p = raw_path.replace("\\", "/")
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)


class LyricsRetriever:
    def __init__(self, sbert_model, faiss_index, chunk_mapping, tracks_col,
                 weights=None, window_lines=RETRIEVER_WINDOW_LINES):
        self.sbert = sbert_model
        self.index = faiss_index
        self.mapping = chunk_mapping
        self.weights = weights or (RETRIEVER_WEIGHT_SBERT, RETRIEVER_WEIGHT_NGRAM, RETRIEVER_WEIGHT_FUZZY)
        self.window_lines = window_lines
        self._build(tracks_col)

    # ------------------------------------------------------------------ build
    def _build(self, tracks_col):
        from sklearn.feature_extraction.text import TfidfVectorizer

        t0 = time.perf_counter()
        self.songs = {}          # song_id -> info
        self.song_ids = []       # idx -> song_id
        self.song_idx = {}       # song_id -> idx
        win_texts, win_keys, win_song = [], [], []

        cursor = tracks_col.find({}, {"metadata.title": 1, "metadata.artist": 1,
                                      "snippet.path": 1, "lyrics.full_text": 1})
        for t in cursor:
            sid = t["_id"]
            full = (t.get("lyrics") or {}).get("full_text") or ""
            lines = _lyric_lines(full)
            if not lines:
                continue
            meta = t.get("metadata") or {}
            artist = meta.get("artist", ["Unknown"])
            idx = len(self.song_ids)
            self.song_ids.append(sid)
            self.song_idx[sid] = idx
            self.songs[sid] = {
                "title": meta.get("title", sid),
                "artist": ", ".join(artist) if isinstance(artist, list) else str(artist),
                "audio_path": _resolve_path((t.get("snippet") or {}).get("path")),
                "full_lyrics": full,
                "key": phonetic_key(" ".join(lines)),
            }
            w = self.window_lines
            for i in range(max(1, len(lines) - w + 1)):
                chunk = " ".join(lines[i:i + w])
                win_texts.append(chunk)
                win_keys.append(phonetic_key(chunk))
                win_song.append(idx)

        # song idx -> các id vector FAISS (để tính SBERT chính xác cho ứng viên)
        chunks = {}
        for i, m in enumerate(self.mapping):
            idx = self.song_idx.get(m.get("mongo_id"))
            if idx is not None:
                chunks.setdefault(idx, []).append(i)
        self.song_chunks = {k: np.asarray(v, dtype=np.int64) for k, v in chunks.items()}

        self.win_texts = win_texts
        self.win_song = np.asarray(win_song, dtype=np.int32)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                          sublinear_tf=True, dtype=np.float32)
        self.win_matrix = self.vectorizer.fit_transform(win_keys)  # L2-normalized rows
        self.build_seconds = time.perf_counter() - t0

    # ------------------------------------------------------------------ signals
    def _sbert_scores(self, text, fetch_k=100):
        n = len(self.song_ids)
        best = np.zeros(n, dtype=np.float32)
        line = {}
        vec = np.asarray(self.sbert.encode([text], normalize_embeddings=True), dtype="float32")
        k = min(fetch_k, self.index.ntotal)
        dist, ind = self.index.search(vec, k)
        for d, i in zip(dist[0], ind[0]):
            if i < 0:
                continue
            m = self.mapping[i]
            idx = self.song_idx.get(m["mongo_id"])
            if idx is not None and d > best[idx]:
                best[idx] = d
                line[idx] = m.get("matched_line", "")
        self._query_vec = vec[0]
        return np.clip(best, 0, 1), line

    def _exact_sbert(self, idx_list, best, line):
        """Tính SBERT chính xác cho ứng viên không lọt top-k FAISS (tránh điểm 0 oan)."""
        missing = [i for i in idx_list if best[i] <= 0 and i in self.song_chunks]
        if not missing:
            return
        ids = np.concatenate([self.song_chunks[i] for i in missing])
        vecs = self.index.reconstruct_batch(ids)
        sims = vecs @ self._query_vec
        pos = 0
        for i in missing:
            n = len(self.song_chunks[i])
            seg = sims[pos:pos + n]
            j = int(np.argmax(seg))
            best[i] = max(0.0, float(seg[j]))
            line.setdefault(i, self.mapping[int(self.song_chunks[i][j])].get("matched_line", ""))
            pos += n

    def _ngram_scores(self, key):
        n = len(self.song_ids)
        best = np.zeros(n, dtype=np.float32)
        q = self.vectorizer.transform([key])
        if q.nnz == 0:
            return best, {}
        sims = (self.win_matrix @ q.T).toarray().ravel()
        np.maximum.at(best, self.win_song, sims)
        # dòng khớp nhất cho mỗi bài (chỉ cần cho top bài)
        top_wins = np.argsort(-sims)[:200]
        line = {}
        for w in top_wins:
            s = int(self.win_song[w])
            line.setdefault(s, self.win_texts[w])
        return best, line

    def _fuzzy_scores(self, key, candidates):
        from rapidfuzz import fuzz
        out = {}
        for idx in candidates:
            song_key = self.songs[self.song_ids[idx]]["key"]
            out[idx] = fuzz.partial_ratio(key, song_key) / 100.0
        return out

    # ------------------------------------------------------------------ search
    def search(self, text, top_k=3, candidates=RETRIEVER_CANDIDATES, return_signals=False):
        """
        Trả về list dict (đã sắp xếp giảm dần theo 'score'):
          video_id, title, artist, matched_line, score, signals{sbert,ngram,fuzzy},
          audio_path, full_lyrics
        """
        text = (text or "").strip()
        if not text or not self.song_ids:
            return []
        key = phonetic_key(text)
        s_sbert, line_sbert = self._sbert_scores(text)
        s_ngram, line_ngram = self._ngram_scores(key)

        cand = set(np.argsort(-s_sbert)[:candidates].tolist())
        cand |= set(np.argsort(-s_ngram)[:candidates].tolist())
        self._exact_sbert(cand, s_sbert, line_sbert)
        s_fuzzy = self._fuzzy_scores(key, cand) if key else {}

        w1, w2, w3 = self.weights
        if not has_diacritics(text):
            # Gõ không dấu: SBERT kém tin cậy → dồn trọng số sang 2 tín hiệu ngữ âm
            w1, w2, w3 = w1 * 0.35, w2 + w1 * 0.3, w3 + w1 * 0.35
        scored = []
        for idx in cand:
            f = s_fuzzy.get(idx, 0.0)
            score = w1 * float(s_sbert[idx]) + w2 * float(s_ngram[idx]) + w3 * f
            scored.append((score, idx, f))
        scored.sort(reverse=True)

        results, seen = [], set()
        for score, idx, f in scored:
            sid = self.song_ids[idx]
            info = self.songs[sid]
            sig = (info["title"].strip().lower(), info["artist"].strip().lower())
            if sig in seen:  # cùng bài, khác video_id
                continue
            seen.add(sig)
            matched = line_ngram.get(idx) if s_ngram[idx] >= s_sbert[idx] * 0.6 else None
            item = {
                "video_id": sid,
                "title": info["title"],
                "artist": info["artist"],
                "matched_line": matched or line_sbert.get(idx) or line_ngram.get(idx, ""),
                "score": float(np.clip(score, 0, 1)),
                "lyrics_score": float(np.clip(score, 0, 1)),
                "signals": {"sbert": float(s_sbert[idx]), "ngram": float(s_ngram[idx]), "fuzzy": float(f)},
                "audio_path": info["audio_path"],
                "full_lyrics": info["full_lyrics"],
            }
            results.append(item)
            if len(results) >= top_k:
                break
        return results
