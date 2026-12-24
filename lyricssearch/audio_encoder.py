"""
Module: audio_encoder.py
========================
Audio Encoder sử dụng CLAP (Contrastive Language-Audio Pretraining)
để tạo audio embedding và tìm kiếm bài hát trong Qdrant.

Cung cấp:
  - load_clap_model()          — Load CLAP model (cached singleton)
  - encode_audio(audio_path)   — Tạo embedding từ file audio
  - search_by_audio(...)       — Tìm kiếm bài hát qua Qdrant
  - validate_audio_duration()  — Kiểm tra thời lượng audio đầu vào
"""

import contextlib
import io
import os
import threading
import time
import numpy as np
import librosa
import laion_clap

from lyricssearch.config import (
    get_qdrant_client, get_tracks_collection,
    QDRANT_COLLECTION, CLAP_SAMPLE_RATE,
    MIN_AUDIO_DURATION, SAMPLE_RATE, AUDIO_SEARCH_LIMIT,
    PROJECT_ROOT
)

BASE_DIR = str(PROJECT_ROOT)

# ==========================================
# 1. CLAP MODEL — SINGLETON CACHE
# ==========================================
_clap_model = None
_clap_lock = threading.Lock()
# Qdrant tắt → mỗi lần gọi mất ~7s mới báo lỗi. Ghi nhớ trạng thái lỗi để bỏ qua nhanh.
QDRANT_RETRY_AFTER = 60.0
_qdrant_down_until = 0.0


def load_clap_model():
    """
    Load CLAP model (Lazy Singleton, an toàn đa luồng).
    Lần gọi đầu tiên sẽ tải model (~600MB), các lần sau trả về instance đã có.
    """
    global _clap_model
    if _clap_model is None:
        with _clap_lock:
            if _clap_model is None:
                print("Đang tải mô hình CLAP Audio Encoder...")
                model = laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-tiny')
                with contextlib.redirect_stdout(io.StringIO()):  # load_ckpt in hàng trăm dòng
                    model.load_ckpt()
                _clap_model = model
                print("✅ CLAP Audio Encoder đã sẵn sàng!")
    return _clap_model


def qdrant_available():
    """Thử mở socket tới Qdrant (≤0.5s; bị từ chối thì trả lời ngay) thay vì chờ client timeout ~9s."""
    global _qdrant_down_until
    if time.monotonic() < _qdrant_down_until:
        return False
    import socket
    from lyricssearch.config import QDRANT_HOST, QDRANT_PORT
    try:
        socket.create_connection((QDRANT_HOST, QDRANT_PORT), timeout=0.3).close()
        return True
    except OSError:
        _qdrant_down_until = time.monotonic() + QDRANT_RETRY_AFTER
        return False


# ==========================================
# 2. KIỂM TRA THỜI LƯỢNG AUDIO
# ==========================================
def validate_audio_duration(audio_path, min_duration=MIN_AUDIO_DURATION):
    """
    Kiểm tra độ dài file âm thanh có đạt ngưỡng tối thiểu hay không.
    Trả về: (is_valid: bool, duration: float, message: str)
    """
    try:
        duration = librosa.get_duration(path=audio_path)
    except Exception:
        try:
            y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
            duration = float(len(y) / sr)
        except Exception as e:
            return False, 0.0, f"Lỗi đọc file âm thanh: {str(e)}"

    if duration < min_duration:
        msg = (
            f"⚠️ Đoạn âm thanh quá ngắn ({duration:.1f}s). "
            f"Vui lòng thu âm hoặc cung cấp ít nhất {min_duration:.1f} giây để AI nhận diện chính xác!"
        )
        return False, duration, msg

    return True, duration, "Hợp lệ"


# ==========================================
# 3. ENCODE AUDIO → EMBEDDING
# ==========================================
def encode_audio(audio_path):
    """
    Tạo audio embedding từ file audio bằng CLAP.
    
    Args:
        audio_path: Đường dẫn file audio (WAV, MP3)
    
    Returns:
        np.ndarray: Vector embedding 512 chiều
    """
    # Load audio ở tần số CLAP yêu cầu (48kHz)
    audio_data, sr = librosa.load(audio_path, sr=CLAP_SAMPLE_RATE, mono=True)
    return encode_audio_array(audio_data, CLAP_SAMPLE_RATE)


def encode_audio_array(audio, sr):
    """Như encode_audio nhưng nhận mảng đã giải mã sẵn (tránh đọc file nhiều lần)."""
    model = load_clap_model()
    audio = np.asarray(audio, dtype=np.float32)
    if sr != CLAP_SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=CLAP_SAMPLE_RATE)
    # DEF-06: chuẩn hóa đỉnh để vector không phụ thuộc âm lượng (áp dụng cả lúc lập chỉ mục và truy vấn)
    from lyricssearch.audio_utils import peak_normalize
    audio = peak_normalize(audio)
    embedding = model.get_audio_embedding_from_data(x=[audio], use_tensor=False)
    return embedding[0]  # Vector 512 chiều


def warmup_clap():
    """Nạp CLAP và chạy thử 1 lần lúc khởi động server (tránh request đầu chậm 10-20s)."""
    encode_audio_array(np.zeros(CLAP_SAMPLE_RATE * 2, dtype=np.float32), CLAP_SAMPLE_RATE)


def search_by_audio_array(audio, sr, top_k=5, track_lookup=None):
    """
    Tìm kiếm bài hát từ mảng audio đã giải mã.
    track_lookup: dict {song_id: {"full_lyrics": ...}} nạp sẵn trong RAM (nếu có) để
    không phải truy vấn MongoDB từng bài; nếu None sẽ truy vấn Mongo 1 lần bằng $in.
    """
    global _qdrant_down_until
    if not qdrant_available():
        return [], "Qdrant không khả dụng (bỏ qua nhánh audio)"
    try:
        query_embedding = encode_audio_array(audio, sr)
        qdrant_client = get_qdrant_client()
        try:
            if hasattr(qdrant_client, "query_points"):
                hits = qdrant_client.query_points(
                    collection_name=QDRANT_COLLECTION, query=query_embedding.tolist(), limit=top_k
                ).points
            else:
                hits = qdrant_client.search(
                    collection_name=QDRANT_COLLECTION, query_vector=query_embedding.tolist(), limit=top_k
                )
        except Exception as e:
            _qdrant_down_until = time.monotonic() + QDRANT_RETRY_AFTER
            return [], f"Lỗi kết nối Qdrant: {e}"

        ids = [h.payload.get("song_id", "") for h in hits]
        if track_lookup is None:
            docs = get_tracks_collection().find(
                {"_id": {"$in": ids}}, {"lyrics.full_text": 1}
            )
            track_lookup = {d["_id"]: {"full_lyrics": d.get("lyrics", {}).get("full_text", "")} for d in docs}

        results = []
        for hit in hits:
            payload = hit.payload
            song_id = payload.get("song_id", "")
            raw_path = payload.get("audio_path", "")
            if isinstance(raw_path, str) and raw_path.strip():
                safe_path = raw_path.replace('\\', '/')
                if not os.path.isabs(safe_path):
                    safe_path = os.path.join(BASE_DIR, safe_path)
            else:
                safe_path = ""
            info = track_lookup.get(song_id) or {}
            results.append({
                "video_id": song_id,
                "title": payload.get("title", "Unknown"),
                "artist": payload.get("artist", "Unknown"),
                "audio_score": float(hit.score),
                "audio_path": safe_path,
                "full_lyrics": info.get("full_lyrics", ""),
            })
        return results, f"Tìm thấy {len(results)} kết quả (Audio Encoder)"
    except Exception as e:
        return [], f"Lỗi Audio Encoder: {str(e)}"


# ==========================================
# 4. TÌM KIẾM BÀI HÁT QUA AUDIO (QDRANT)
# ==========================================
def search_by_audio(audio_path, top_k=5, min_duration=MIN_AUDIO_DURATION):
    """
    Tìm kiếm bài hát bằng audio embedding thông qua Qdrant.
    
    Luồng: Audio file → CLAP Encoder → Embedding → Qdrant Cosine Search
    
    Args:
        audio_path: Đường dẫn file audio đầu vào
        top_k: Số lượng kết quả trả về
        min_duration: Thời lượng tối thiểu (giây)
    
    Returns:
        results: List[dict] — Danh sách bài hát khớp nhất
        msg: str — Thông báo trạng thái
    """
    # Kiểm tra thời lượng
    is_valid, duration, msg = validate_audio_duration(audio_path, min_duration)
    if not is_valid:
        return [], msg
    
    try:
        # Encode audio đầu vào
        query_embedding = encode_audio(audio_path)
        
        # Tìm kiếm trong Qdrant
        qdrant_client = get_qdrant_client()
        if hasattr(qdrant_client, "query_points"):
            query_res = qdrant_client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=query_embedding.tolist(),
                limit=top_k
            )
            search_results = query_res.points
        else:
            search_results = qdrant_client.search(
                collection_name=QDRANT_COLLECTION,
                query_vector=query_embedding.tolist(),
                limit=top_k
            )
        
        # Chuyển đổi kết quả
        tracks_col = get_tracks_collection()
        results = []
        
        for hit in search_results:
            payload = hit.payload
            song_id = payload.get("song_id", "")
            
            # Lấy thêm thông tin từ MongoDB
            track = tracks_col.find_one({"_id": song_id})
            
            # Xử lý đường dẫn audio
            raw_path = payload.get("audio_path", "")
            if isinstance(raw_path, str) and raw_path.strip():
                safe_path = raw_path.replace('\\', '/')
                if not os.path.isabs(safe_path):
                    safe_path = os.path.join(BASE_DIR, safe_path)
            else:
                safe_path = ""
            
            result = {
                "video_id": song_id,
                "title": payload.get("title", "Unknown"),
                "artist": payload.get("artist", "Unknown"),
                "audio_score": float(hit.score),  # Cosine similarity từ Qdrant
                "audio_path": safe_path,
                "full_lyrics": track.get("lyrics", {}).get("full_text", "") if track else ""
            }
            results.append(result)
        
        return results, f"Tìm thấy {len(results)} kết quả (Audio Encoder)"
        
    except Exception as e:
        return [], f"Lỗi Audio Encoder: {str(e)}"
