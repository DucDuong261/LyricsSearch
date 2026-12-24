"""
webapp/server.py — Backend cho giao diện web AI Music Matcher (SPA)
====================================================================
Thay thế lớp giao diện Streamlit bằng một API nhẹ (Starlette) + frontend tĩnh
(webapp/static). Toàn bộ logic AI tái sử dụng các engine sẵn có:
  - hybrid_engine.search_hybrid        — Hybrid Fusion (Lời hát + Audio CLAP/Qdrant)
  - pipeline.data_agent.MusicDataAgent — Thu thập nhạc mới
  - audio_analysis                     — Phân tích tín hiệu
  - Whisper + SBERT + FAISS            — Tìm kiếm qua lời hát

Chạy:  python -m uvicorn webapp.server:app --port 8000
"""

import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

# Windows console/uvicorn mặc định cp1252 → print tiếng Việt (vd trong audio_encoder) ném UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp import auth  # noqa: E402
from lyricssearch.config import (  # noqa: E402
    get_tracks_collection, DATASET_DIR,
    FAISS_INDEX_PATH, ID_MAPPING_PATH,
    WHISPER_MODEL, WHISPER_LANGUAGE, SBERT_MODEL,
    MIN_AUDIO_DURATION, LYRICS_SEARCH_THRESHOLD
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
BASE_DIR = str(ROOT)

# ==========================================
# 1. LOAD AI (nạp nền khi server khởi động)
# ==========================================
_state = {"ready": False, "error": None, "stage": "Đang khởi động..."}
_models = {}
# Whisper/FAISS không an toàn khi gọi song song → tuần tự hóa các lượt suy luận
_infer_lock = threading.Lock()


def _load_all_systems():
    try:
        from sentence_transformers import SentenceTransformer
        from lyricssearch.asr_engine import ASREngine

        _state["stage"] = "Đang nạp Whisper..."
        _models["whisper"] = ASREngine()
        _models["whisper"].warmup()
        _state["asr"] = _models["whisper"].label
        _state["stage"] = "Đang nạp SBERT & FAISS..."
        _models["sbert"] = SentenceTransformer(SBERT_MODEL, device="cpu")
        _models["tracks"] = get_tracks_collection()
        _state["stage"] = "Đang dựng chỉ mục lời chịu lỗi..."
        _load_lyrics_index()
        _state["ready"] = True
        _state["stage"] = "Sẵn sàng"
    except Exception as e:  # pragma: no cover - hiển thị lỗi lên UI
        _state["error"] = str(e)
        _state["stage"] = "Lỗi khi nạp mô hình"
        return
    # CLAP nặng (~600MB): nạp sẵn ngay sau khi nhánh lời đã dùng được,
    # để request hybrid đầu tiên không phải chờ thêm 10-20s.
    try:
        from lyricssearch.audio_encoder import warmup_clap
        warmup_clap()  # không giữ _infer_lock: CLAP có khóa nạp riêng, request lời không phải chờ
        _state["clap_ready"] = True
    except Exception as e:  # CLAP lỗi không chặn tìm kiếm qua lời
        _state["clap_error"] = str(e)


def _load_lyrics_index():
    """Nạp (hoặc nạp lại sau khi AI Agent cập nhật) FAISS index + chỉ mục chịu lỗi."""
    import faiss
    from lyricssearch.lyrics_retriever import LyricsRetriever
    _models["index"] = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(str(ID_MAPPING_PATH), "r", encoding="utf-8") as f:
        _models["mapping"] = json.load(f)
    _models["retriever"] = LyricsRetriever(
        _models["sbert"], _models["index"], _models["mapping"], _models["tracks"])


@asynccontextmanager
async def lifespan(app):
    auth.bootstrap_admin()
    threading.Thread(target=_load_all_systems, daemon=True).start()
    yield


# ==========================================
# 2. TIỆN ÍCH
# ==========================================
def _resolve_path(raw_path):
    if not isinstance(raw_path, str) or not raw_path.strip():
        return ""
    safe_path = raw_path.replace("\\", "/")
    if not os.path.isabs(safe_path):
        safe_path = os.path.join(BASE_DIR, safe_path)
    return safe_path


def _remap_dataset_path(path):
    """Đường dẫn tuyệt đối lưu trong DB có thể thuộc máy khác (vd. D:/... khi chạy trong Docker):
    nếu không tồn tại, thử tìm theo tên tệp trong dataset/snippets rồi dataset/full_audio."""
    if not path:
        return path
    if os.path.exists(path):
        return path
    name = os.path.basename(str(path).replace("\\", "/"))
    for sub in ("snippets", "full_audio"):
        cand = DATASET_DIR / sub / name
        if name and cand.exists():
            return str(cand)
    return path


def _audio_url(path):
    """Chuyển đường dẫn file trong dataset/ thành URL /media/... (None nếu ngoài dataset)."""
    path = _remap_dataset_path(path)
    if not path or not os.path.exists(path):
        return None
    try:
        rel = Path(path).resolve().relative_to(DATASET_DIR.resolve())
    except ValueError:
        return None
    return "/media/" + rel.as_posix()


def _fig_to_data_url(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# Biểu đồ matplotlib theo tông tối để khớp giao diện
_DARK_RC = {
    "figure.facecolor": "#181818", "axes.facecolor": "#181818",
    "savefig.facecolor": "#181818", "axes.edgecolor": "#3e3e3e",
    "axes.labelcolor": "#b3b3b3", "text.color": "#ffffff",
    "xtick.color": "#b3b3b3", "ytick.color": "#b3b3b3",
    "grid.color": "#3e3e3e", "legend.facecolor": "#242424",
    "legend.edgecolor": "#3e3e3e", "font.family": "DejaVu Sans",
}


def _plot(fn, *args, **kwargs):
    with plt.rc_context(_DARK_RC):
        return _fig_to_data_url(fn(*args, **kwargs))


def _serialize(item):
    """Bỏ các trường numpy nặng (ref_entry) và thêm audio_url."""
    out = {}
    for k, v in item.items():
        if k in ("ref_entry", "audio_path"):
            continue
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        out[k] = v
    out["audio_url"] = _audio_url(item.get("audio_path", ""))
    return out


def _save_upload(data, suffix=".wav"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


def _clean(msg):
    """Bỏ biểu tượng cảnh báo ở đầu thông báo của engine (UI tự hiển thị icon)."""
    return msg.replace("⚠️", "").strip()


def _not_ready():
    msg = _state["error"] or "Mô hình AI đang được nạp, vui lòng đợi trong giây lát."
    return JSONResponse({"error": msg}, status_code=503)


# ==========================================
# 3. LOGIC TÌM KIẾM (tương đương demoweb.py)
# ==========================================
def search_from_text(query_text, top_k=3):
    """Tìm theo lời: SBERT + n-gram ngữ âm + khớp mờ (xem lyrics_retriever.py)."""
    return _models["retriever"].search(query_text, top_k=top_k)


def _lyrics_payload(results, transcription=None):
    threshold = LYRICS_SEARCH_THRESHOLD
    payload = {"mode": "lyrics", "transcription": transcription, "threshold": threshold}
    if not results:
        payload["error"] = "Rất tiếc, hệ thống không trả về kết quả nào!"
        return payload
    best = results[0]["score"]
    if best < threshold:
        payload["error"] = (
            f"Không tìm thấy bài hát phù hợp. Độ tin cậy cao nhất chỉ đạt {best:.2f}, "
            f"thấp hơn ngưỡng {threshold:.2f}."
        )
        return payload
    keep = [results[0]] + [r for r in results[1:] if r["score"] >= threshold - 0.1]
    payload["results"] = [_serialize(r) for r in keep]
    return payload


def _round_timings(t):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()}


def _run_audio_search(mode, audio_path):
    import time
    from lyricssearch.audio_utils import load_audio, best_window, peak_normalize
    from lyricssearch.config import MAX_QUERY_DURATION

    if mode == "hybrid":
        from lyricssearch.hybrid_engine import search_hybrid
        timings = {}
        results, trans, msg = search_hybrid(
            audio_path, _models["whisper"], _models["sbert"], _models["index"],
            _models["mapping"], _models["tracks"], top_k=3, min_duration=MIN_AUDIO_DURATION,
            retriever=_models["retriever"], timings=timings,
            skip_audio_if_unloaded=True,
        )
        print(f"[hybrid] {_round_timings(timings)}", flush=True)
        if msg.startswith("⚠️"):
            return {"mode": mode, "error": _clean(msg)}
        if not results:
            return {"mode": mode, "error": "Không tìm thấy bài hát phù hợp!"}
        clean_trans = trans if trans and trans != "Nhiễu/Không nghe rõ" and not trans.startswith("Lỗi") else None
        return {"mode": mode, "transcription": clean_trans, "elapsed": msg,
                "timings": _round_timings(timings),
                "results": [_serialize(r) for r in results]}

    # mode == "lyrics"
    t0 = time.perf_counter()
    try:
        y = load_audio(audio_path)
    except Exception as e:
        return {"mode": mode, "error": f"Lỗi đọc file âm thanh: {e}"}
    duration = len(y) / 16000
    if duration < MIN_AUDIO_DURATION:
        return {"mode": mode, "error": (
            f"Đoạn âm thanh quá ngắn ({duration:.1f}s). Vui lòng thu âm hoặc cung cấp "
            f"ít nhất {MIN_AUDIO_DURATION:.1f} giây để AI nhận diện chính xác!")}
    y = peak_normalize(best_window(y, 16000, MAX_QUERY_DURATION))
    timings = {"decode": time.perf_counter() - t0}
    asr = _models["whisper"].transcribe(y)
    text = asr["text"]
    timings["asr"] = asr["elapsed"]
    if not text or len(text) < 5:
        return {"mode": mode, "error": "AI không nghe rõ lời bài hát hoặc đoạn thu âm quá ồn. Vui lòng thử lại!"}
    t = time.perf_counter()
    payload = _lyrics_payload(search_from_text(text), transcription=text)
    timings["lyrics_search"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0
    print(f"[lyrics] {_round_timings(timings)}", flush=True)
    payload["timings"] = _round_timings(timings)
    return payload


def _run_agent(limit, source, query):
    """Chạy AI Data Agent, gom log in ra để hiển thị trên giao diện."""
    from pipeline.data_agent import MusicDataAgent
    col = get_tracks_collection()
    before = col.count_documents({})
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            MusicDataAgent(dry_run=False).run_full_pipeline(limit=limit, source=source, query=query)
    except Exception as e:
        return {"error": f"AI Data Agent gặp lỗi: {e}", "log": log.getvalue()[-6000:]}
    if _state["ready"]:
        _load_lyrics_index()
    after = col.count_documents({})
    return {"before": before, "after": after, "added": after - before, "log": log.getvalue()[-6000:]}


# ==========================================
# 4. API ENDPOINTS
# ==========================================
async def index_page(request):
    return FileResponse(STATIC_DIR / "index.html")


async def status(request):
    """Trạng thái tối thiểu cho mọi người (đèn "AI sẵn sàng"); chi tiết ở /api/admin/system."""
    keys = ("ready", "stage", "error")
    return JSONResponse({**{k: _state.get(k) for k in keys}, "min_duration": MIN_AUDIO_DURATION})


async def search_text(request):
    if not _state["ready"]:
        return _not_ready()
    body = await request.json()
    query = (body.get("query") or "").strip()
    if len(query) < 3:
        return JSONResponse({"error": "Vui lòng nhập lời bài hát dài hơn một chút!"}, status_code=400)

    def work():
        with _infer_lock:
            return _lyrics_payload(search_from_text(query))
    return JSONResponse(await run_in_threadpool(work))


async def search_audio(request):
    mode = request.path_params["mode"]
    if mode not in ("hybrid", "lyrics"):
        return JSONResponse({"error": "Chế độ không hợp lệ"}, status_code=404)
    if not _state["ready"]:
        return _not_ready()
    form = await request.form()
    upload = form.get("audio")
    if upload is None:
        return JSONResponse({"error": "Thiếu file âm thanh"}, status_code=400)
    suffix = os.path.splitext(upload.filename or "")[1].lower() or ".wav"
    tmp_path = _save_upload(await upload.read(), suffix=suffix)

    def work():
        try:
            with _infer_lock:
                return _run_audio_search(mode, tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return JSONResponse(await run_in_threadpool(work))


@auth.require(auth.P_AGENT)
async def run_agent(request):
    body = await request.json()
    limit = max(3, min(50, int(body.get("limit") or 10)))
    source = body.get("source") if body.get("source") in ("all", "charts", "search") else "all"
    query = (body.get("query") or "").strip() or None

    def work():
        with _infer_lock:
            return _run_agent(limit, source, query)
    return JSONResponse(await run_in_threadpool(work))


async def list_tracks(request):
    q = (request.query_params.get("q") or "").strip()
    filt = {"snippet.path": {"$ne": None}}
    if q:
        import re
        rx = {"$regex": re.escape(q), "$options": "i"}
        filt["$or"] = [{"metadata.title": rx}, {"metadata.artist": rx}]

    def work():
        col = get_tracks_collection()
        cur = col.find(filt, {"metadata.title": 1, "metadata.artist": 1, "snippet.path": 1}).limit(40)
        return [{
            "id": str(t["_id"]),
            "title": t["metadata"]["title"],
            "artist": ", ".join(t["metadata"]["artist"]) if isinstance(t["metadata"]["artist"], list) else str(t["metadata"]["artist"]),
        } for t in cur]
    return JSONResponse({"tracks": await run_in_threadpool(work)})


def _analyze_file(path, title):
    from lyricssearch.audio_analysis import extract_audio_features, plot_full_analysis, get_feature_summary
    features = extract_audio_features(path)
    return {
        "title": title,
        "summary": get_feature_summary(features),
        "plot": _plot(plot_full_analysis, features, title=title),
    }


async def analyze(request):
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/"):
        form = await request.form()
        upload = form.get("audio")
        if upload is None:
            return JSONResponse({"error": "Thiếu file âm thanh"}, status_code=400)
        tmp_path = _save_upload(await upload.read(), suffix=os.path.splitext(upload.filename or "")[1] or ".wav")

        def work():
            try:
                return _analyze_file(tmp_path, upload.filename or "File tải lên")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        return JSONResponse(await run_in_threadpool(work))

    body = await request.json()
    track_id = body.get("track_id")

    def work():
        track = get_tracks_collection().find_one({"_id": track_id})
        if not track:
            return {"error": "Không tìm thấy bài hát"}
        path = _remap_dataset_path(_resolve_path(track.get("snippet", {}).get("path")))
        if not os.path.exists(path):
            return {"error": f"Không tìm thấy file audio: {path}"}
        artist = track["metadata"]["artist"]
        title = f"{track['metadata']['title']} - {', '.join(artist) if isinstance(artist, list) else artist}"
        result = _analyze_file(path, title)
        result["audio_url"] = _audio_url(path)
        return result
    return JSONResponse(await run_in_threadpool(work))


@auth.require(auth.P_STATS)
async def wer_stats(request):
    path = DATASET_DIR / "wer_evaluation_results.json"
    if not path.exists():
        return JSONResponse({"error": "Chưa có kết quả đánh giá. Chạy `python -m lyricssearch.evaluation` trước."}, status_code=404)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return JSONResponse({
        "statistics": data["statistics"],
        "wer_values": [r["wer"] for r in data["per_track_results"]],
    })


# ==========================================
# 5. TÀI KHOẢN & PHÂN QUYỀN
# ==========================================
def _client_ip(request):
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


async def _json_body(request):
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _me_payload(user):
    return {"user": auth.UserStore.public(user),
            "permissions": sorted(auth.permissions_for(user)),
            "registration_open": os.getenv("ALLOW_REGISTRATION", "1") != "0"}


async def auth_me(request):
    return JSONResponse(_me_payload(auth.current_user(request)))


async def auth_login(request):
    body = await _json_body(request)
    username = str(body.get("username") or "").strip()
    password = str(body.get("password") or "")
    ip = _client_ip(request)
    wait = auth.throttle().retry_after(ip, username)
    if wait:
        return JSONResponse({"error": f"Sai mật khẩu quá nhiều lần. Thử lại sau {wait} giây."},
                            status_code=429, headers={"Retry-After": str(wait)})
    user = await run_in_threadpool(auth.store().authenticate, username, password)
    if user is None:
        auth.throttle().fail(ip, username)
        return JSONResponse({"error": "Tên đăng nhập hoặc mật khẩu không đúng."}, status_code=401)
    auth.throttle().reset(ip, username)
    resp = JSONResponse(_me_payload(user))
    auth.set_session_cookie(resp, request, user)
    return resp


async def auth_register(request):
    if os.getenv("ALLOW_REGISTRATION", "1") == "0":
        return JSONResponse({"error": "Hệ thống đang tạm khóa đăng ký tài khoản mới."}, status_code=403)
    body = await _json_body(request)
    try:
        # Vai trò luôn là "user": client không thể tự đăng ký làm admin
        user = await run_in_threadpool(auth.store().create, str(body.get("username") or "").strip(),
                                       str(body.get("password") or ""), "user")
    except auth.AuthError as e:
        return JSONResponse({"error": str(e)}, status_code=e.status)
    resp = JSONResponse(_me_payload(user), status_code=201)
    auth.set_session_cookie(resp, request, user)
    return resp


async def auth_logout(request):
    resp = JSONResponse({"ok": True})
    auth.clear_session_cookie(resp)
    return resp


@auth.require(auth.P_USERS)
async def admin_users(request):
    return JSONResponse({"users": auth.store().list(), "me": auth.current_user(request)["id"]})


@auth.require(auth.P_USERS)
async def admin_user_detail(request):
    actor = auth.current_user(request)
    user_id = request.path_params["user_id"]
    try:
        if request.method == "DELETE":
            auth.store().delete(actor, user_id)
            return JSONResponse({"ok": True})
        body = await _json_body(request)
        user = auth.store().set_role(actor, user_id, body.get("role"))
    except auth.AuthError as e:
        return JSONResponse({"error": str(e)}, status_code=e.status)
    return JSONResponse({"user": auth.UserStore.public(user)})


@auth.require(auth.P_SYSTEM)
async def admin_system(request):
    def work():
        info = {**_state, "min_duration": MIN_AUDIO_DURATION}
        users = auth.store().list()
        info["accounts"] = {"total": len(users), "admins": sum(u["role"] == "admin" for u in users)}
        try:
            info["tracks"] = get_tracks_collection().count_documents({})
        except Exception as e:  # MongoDB chưa chạy
            info["tracks_error"] = str(e)
        if "mapping" in _models:
            info["lyrics_vectors"] = len(_models["mapping"])
        return info
    return JSONResponse(await run_in_threadpool(work))


app = Starlette(
    routes=[
        Route("/", index_page),
        Route("/api/status", status),
        Route("/api/search/text", search_text, methods=["POST"]),
        Route("/api/search/audio/{mode}", search_audio, methods=["POST"]),
        Route("/api/agent", run_agent, methods=["POST"]),
        Route("/api/tracks", list_tracks),
        Route("/api/analyze", analyze, methods=["POST"]),
        Route("/api/wer", wer_stats),
        Route("/api/auth/me", auth_me),
        Route("/api/auth/login", auth_login, methods=["POST"]),
        Route("/api/auth/register", auth_register, methods=["POST"]),
        Route("/api/auth/logout", auth_logout, methods=["POST"]),
        Route("/api/admin/users", admin_users),
        Route("/api/admin/users/{user_id:int}", admin_user_detail, methods=["PATCH", "DELETE"]),
        Route("/api/admin/system", admin_system),
        Mount("/media", app=StaticFiles(directory=str(DATASET_DIR)), name="media"),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ],
    lifespan=lifespan,
)
