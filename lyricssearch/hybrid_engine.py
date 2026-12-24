"""
Module: hybrid_engine.py
========================
Động cơ tìm kiếm âm nhạc lai (Dual-Modality Hybrid Fusion):
  1. Nhánh Lời:  ASR (faster-whisper) → LyricsRetriever (SBERT + n-gram + fuzzy)
  2. Nhánh Âm thanh: CLAP Audio Encoder → Qdrant

Tối ưu độ trễ trên CPU (không GPU):
  - Giải mã file MỘT lần (16 kHz), tái sử dụng mảng cho cả 2 nhánh.
  - Cắt truy vấn dài về đoạn MAX_QUERY_DURATION giây nhiều năng lượng nhất.
  - Chạy TUẦN TỰ thay vì song song: Whisper và CLAP cùng tranh CPU nên song song
    không nhanh hơn. Nếu nhánh lời đã đủ chắc chắn → BỎ QUA CLAP.
  - Ghi thời gian từng bước vào dict `timings` (nếu được truyền vào).
"""

import time

import numpy as np

from lyricssearch.audio_utils import load_audio, best_window, peak_normalize
from lyricssearch.config import (
    SAMPLE_RATE, MAX_QUERY_DURATION, MIN_AUDIO_DURATION,
    HYBRID_WEIGHT_LYRICS, HYBRID_WEIGHT_AUDIO, HYBRID_AGREEMENT_BONUS,
    HYBRID_SKIP_AUDIO_SCORE, HYBRID_SKIP_AUDIO_MARGIN,
)

NOISE_TEXT = "Nhiễu/Không nghe rõ"


def transcribe_array(whisper_model, audio, sr=SAMPLE_RATE):
    """Hỗ trợ cả ASREngine mới lẫn transformers.pipeline cũ."""
    if hasattr(whisper_model, "transcribe"):
        return whisper_model.transcribe(audio, sr)["text"].strip()
    return whisper_model({"array": audio, "sampling_rate": sr})["text"].strip()


def _legacy_lyrics_candidates(text, sbert_model, index, chunk_mapping, tracks_col, top_k=15):
    """Đường cũ (chỉ SBERT + FAISS) — dùng khi không truyền LyricsRetriever."""
    from lyricssearch.lyrics_retriever import _resolve_path
    query_vector = sbert_model.encode([text], normalize_embeddings=True)
    fetch_k = min(40, index.ntotal)
    distances, indices = index.search(np.array(query_vector).astype("float32"), fetch_k)
    best = {}
    for d, i in zip(distances[0], indices[0]):
        m = chunk_mapping[i]
        if m["mongo_id"] not in best:
            best[m["mongo_id"]] = (float(d), m.get("matched_line", ""))
    ids = list(best)[:top_k]
    docs = {t["_id"]: t for t in tracks_col.find({"_id": {"$in": ids}})}
    out, seen = [], set()
    for sid in ids:
        t = docs.get(sid)
        if not t:
            continue
        meta = t.get("metadata", {})
        artist = meta.get("artist", ["Unknown"])
        artist = ", ".join(artist) if isinstance(artist, list) else str(artist)
        sig = (meta.get("title", sid).strip().lower(), artist.strip().lower())
        if sig in seen:
            continue
        seen.add(sig)
        out.append({
            "video_id": sid, "title": meta.get("title", sid), "artist": artist,
            "matched_line": best[sid][1], "lyrics_score": best[sid][0], "score": best[sid][0],
            "audio_path": _resolve_path(t.get("snippet", {}).get("path")),
            "full_lyrics": t.get("lyrics", {}).get("full_text", ""),
        })
    return out


def _fuse(lyrics_candidates, audio_candidates, has_valid_lyrics):
    w_lyrics, w_audio = (HYBRID_WEIGHT_LYRICS, HYBRID_WEIGHT_AUDIO) if has_valid_lyrics else (0.0, 1.0)
    combined = {}
    for item in lyrics_candidates:
        combined[item["video_id"]] = {
            "video_id": item["video_id"], "title": item["title"], "artist": item["artist"],
            "audio_path": item["audio_path"], "full_lyrics": item.get("full_lyrics", ""),
            "matched_line": item.get("matched_line", ""),
            "lyrics_score": item["lyrics_score"], "audio_score": 0.0, "source": "lyrics_only",
        }
    for item in audio_candidates:
        vid = item["video_id"]
        if vid in combined:
            entry = combined[vid]
            entry["audio_score"] = item["audio_score"]
            entry["source"] = "both"
            if not entry["audio_path"]:
                entry["audio_path"] = item["audio_path"]
        else:
            combined[vid] = {
                "video_id": vid, "title": item["title"], "artist": item["artist"],
                "audio_path": item["audio_path"], "full_lyrics": item.get("full_lyrics", ""),
                "matched_line": "", "lyrics_score": 0.0, "audio_score": item["audio_score"],
                "source": "audio_only",
            }

    fused = []
    for item in combined.values():
        s_l, s_a = item["lyrics_score"], item["audio_score"]
        if item["source"] == "both":
            final = w_lyrics * s_l + w_audio * s_a + HYBRID_AGREEMENT_BONUS
            desc = f"Khớp cả Lời ({s_l*100:.1f}%) & Audio ({s_a*100:.1f}%)"
        elif item["source"] == "lyrics_only":
            final = s_l * 0.9
            desc = f"Khớp theo Lời bài hát ({s_l*100:.1f}%)"
        else:
            final = s_a * 0.95
            desc = f"Khớp theo Audio Encoder ({s_a*100:.1f}%)"
        item["final_score"] = item["score"] = float(np.clip(final, 0.0, 1.0))
        item["fusion_desc"] = desc
        fused.append(item)
    fused.sort(key=lambda x: x["final_score"], reverse=True)
    return fused


def search_hybrid(audio_path, whisper_model, sbert_model, index, chunk_mapping, tracks_col,
                  top_k=3, min_duration=MIN_AUDIO_DURATION, retriever=None, timings=None,
                  allow_skip_audio=True, skip_audio_if_unloaded=False):
    """
    Returns:
        results: List[dict] — Kết quả đã xếp hạng
        transcription: str — Văn bản ASR nhận diện
        msg: str — Thông báo trạng thái
    """
    timings = timings if timings is not None else {}
    t_start = time.perf_counter()

    # 0. Giải mã 1 lần + kiểm tra thời lượng
    try:
        y = load_audio(audio_path, SAMPLE_RATE)
    except Exception as e:
        return [], None, f"⚠️ Lỗi đọc file âm thanh: {e}"
    duration = len(y) / SAMPLE_RATE
    if duration < min_duration:
        return [], None, (
            f"⚠️ Đoạn âm thanh quá ngắn ({duration:.1f}s). "
            f"Vui lòng thu âm hoặc cung cấp ít nhất {min_duration:.1f} giây để AI nhận diện chính xác!"
        )
    y = peak_normalize(best_window(y, SAMPLE_RATE, MAX_QUERY_DURATION))
    timings["decode"] = time.perf_counter() - t_start

    # 1. Nhánh lời
    t = time.perf_counter()
    try:
        transcription = transcribe_array(whisper_model, y)
    except Exception as e:
        transcription = f"Lỗi nhánh lời: {e}"
    timings["asr"] = time.perf_counter() - t

    has_valid_lyrics = (
        isinstance(transcription, str) and len(transcription.strip()) >= 5
        and not transcription.startswith("Lỗi")
    )
    t = time.perf_counter()
    lyrics_candidates = []
    if has_valid_lyrics:
        if retriever is not None:
            lyrics_candidates = retriever.search(transcription, top_k=15)
        else:
            lyrics_candidates = _legacy_lyrics_candidates(
                transcription, sbert_model, index, chunk_mapping, tracks_col, top_k=15)
    elif not transcription.startswith("Lỗi"):
        transcription = transcription or NOISE_TEXT
    timings["lyrics_search"] = time.perf_counter() - t

    # 2. Nhánh audio — bỏ qua nếu nhánh lời đã đủ chắc chắn
    confident = False
    if lyrics_candidates:
        s1 = lyrics_candidates[0]["lyrics_score"]
        s2 = lyrics_candidates[1]["lyrics_score"] if len(lyrics_candidates) > 1 else 0.0
        confident = s1 >= HYBRID_SKIP_AUDIO_SCORE and (s1 - s2) >= HYBRID_SKIP_AUDIO_MARGIN
    # DEF-05: nhập muộn để _fuse và các hàm thuần dùng được khi chưa cài PyTorch/CLAP
    from lyricssearch import audio_encoder
    from lyricssearch.audio_encoder import search_by_audio_array
    audio_candidates = []
    t = time.perf_counter()
    skip_reason = None
    if allow_skip_audio and confident:
        skip_reason = "lyrics_confident"
    elif skip_audio_if_unloaded and audio_encoder._clap_model is None:
        skip_reason = "clap_loading"
    elif not audio_encoder.qdrant_available():
        skip_reason = "qdrant_down"
    if skip_reason is None:
        lookup = retriever.songs if retriever is not None else None
        audio_candidates, audio_msg = search_by_audio_array(y, SAMPLE_RATE, top_k=15, track_lookup=lookup)
        if not audio_candidates and audio_msg.startswith("Lỗi"):
            skip_reason = "audio_error"
    timings["audio_search"] = time.perf_counter() - t
    timings["audio_skipped"] = skip_reason or False

    fused = _fuse(lyrics_candidates, audio_candidates, has_valid_lyrics)
    timings["total"] = time.perf_counter() - t_start
    return fused[:top_k], transcription, f"Xử lý thành công ({timings['total']:.2f}s)"
