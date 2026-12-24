"""
pipeline/build_asr_labels.py — Tạo nhãn ASR từ lời đồng bộ thời gian (synced_lrc)
=================================================================================
Mục tiêu: có dữ liệu (audio, lời đúng) phủ TOÀN BỘ bài hát — không chỉ snippet 1:00-1:30 —
để (1) benchmark ASR/retrieval đúng thực tế, (2) fine-tune Whisper (LoRA) sau này.

Các bước (chạy lần lượt, mỗi bước có thể chạy lại — bỏ qua phần đã làm):

  python pipeline/build_asr_labels.py download [--limit N] [--workers 3]
      Tải audio ĐẦY ĐỦ của các bài có synced_lrc → dataset/full_audio/<id>.flac (16kHz mono)

  python pipeline/build_asr_labels.py verify [--limit N]
      (Khuyến nghị) Ước lượng độ lệch giữa mốc LRC và audio YouTube bằng ASR + word timestamps.
      Ghi offset/quality cho từng bài vào dataset/asr_labels/offsets.json

  python pipeline/build_asr_labels.py segment [--source full|snippet]
      Cắt cửa sổ theo ranh giới dòng LRC:
        - train.jsonl : cửa sổ <= 28s phủ liên tục toàn bộ lời (dùng fine-tune)
        - query.jsonl : cửa sổ 6-15s (giống truy vấn người dùng, dùng benchmark)
      --source snippet: chỉ dùng snippet 30s có sẵn (chạy được ngay, không cần tải)

Mỗi dòng JSONL: {song_id, split, audio, audio_offset, start, end, text, n_lines}
  - start/end: giây theo thời gian BÀI HÁT (đã cộng offset LRC nếu có)
  - audio_offset: thời điểm trong bài ứng với giây 0 của file audio
    (file full = 0; snippet = snippet.start_time)
Chia train/test THEO BÀI (≈10% bài làm test, cố định theo hash id) để tránh rò rỉ.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lyricssearch.config import get_tracks_collection, DATASET_DIR, PROJECT_ROOT, SAMPLE_RATE  # noqa: E402

FULL_AUDIO_DIR = DATASET_DIR / "full_audio"
LABEL_DIR = DATASET_DIR / "asr_labels"
OFFSETS_PATH = LABEL_DIR / "offsets.json"
PIPELINE_DIR = Path(__file__).resolve().parent

TRAIN_MAX_SEC = 28.0
QUERY_MIN_SEC, QUERY_MAX_SEC = 6.0, 15.0
PAD = 0.3  # đệm 2 đầu cửa sổ (giây)

_LRC_LINE = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]([^\[]*)")


# ---------------------------------------------------------------- utilities
def _fold(text):
    text = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text)).strip()


def _norm_title(title):
    t = re.sub(r"[\(\[\|].*$", "", title or "")          # bỏ (feat...), [MV], | Album...
    t = re.sub(r"(?i)\b(official|mv|music video|lyrics?|audio|visualizer)\b", "", t)
    if " - " in t:                                       # "Ca sĩ - Tên bài" → lấy phần dài hơn
        parts = [p for p in t.split(" - ") if p.strip()]
        t = max(parts, key=len) if parts else t
    return _fold(t)


def split_of(song_id, test_ratio=0.1):
    h = int(hashlib.md5(song_id.encode("utf-8")).hexdigest()[:8], 16)
    return "test" if (h % 1000) < test_ratio * 1000 else "train"


def parse_lrc(lrc):
    """→ list[(t_start, text)] sắp theo thời gian; dòng rỗng (đoạn nhạc) giữ text=''."""
    out = []
    for raw in (lrc or "").splitlines():
        tags = _LRC_LINE.findall(raw)
        if not tags:
            continue
        text = re.sub(r"\[\d+:\d+(?:\.\d+)?\]", "", raw).strip()
        for mm, ss, _ in tags:
            out.append((int(mm) * 60 + float(ss), text))
    out.sort(key=lambda x: x[0])
    return out


def lrc_lines_with_end(lrc):
    """Dòng có lời kèm thời điểm kết thúc ước lượng (không vượt dòng kế, có trần theo độ dài)."""
    items = parse_lrc(lrc)
    lines = []
    for i, (t, text) in enumerate(items):
        if not text:
            continue
        nxt = items[i + 1][0] if i + 1 < len(items) else t + 8.0
        est = 1.0 + 0.45 * len(text.split())          # ~0.45s/âm tiết khi hát
        lines.append({"start": t, "end": min(nxt, t + max(2.0, est * 1.6)), "text": text})
    return lines


def select_songs(tracks_col, verbose=True):
    """
    Bài có synced_lrc, LOẠI các nhóm lời trùng nhau nhưng tên bài khác nhau
    (dấu hiệu bị gán nhầm lời). Nhóm cùng tên (nhiều video của 1 bài) giữ 1 bản.
    """
    docs = list(tracks_col.find(
        {"lyrics.synced_lrc": {"$nin": [None, ""]}},
        {"metadata.title": 1, "metadata.artist": 1, "lyrics.synced_lrc": 1, "snippet": 1},
    ))
    groups = {}
    for d in docs:
        body = _fold(re.sub(r"\[\d+:\d+(?:\.\d+)?\]", " ", d["lyrics"]["synced_lrc"]))[:400]
        groups.setdefault(body, []).append(d)
    keep, dropped_conflict, dropped_dupe = [], 0, 0
    for g in groups.values():
        titles = {_norm_title(d.get("metadata", {}).get("title", "")) for d in g}
        if len(g) > 1 and len(titles) > 1:
            dropped_conflict += len(g)
            continue
        keep.append(g[0])
        dropped_dupe += len(g) - 1
    if verbose:
        print(f"Bài có synced_lrc: {len(docs)} | giữ: {len(keep)} | "
              f"loại (lời trùng, khác tên → nghi gán nhầm): {dropped_conflict} | "
              f"bỏ bản trùng cùng bài: {dropped_dupe}")
    return keep


def load_clip(item, sr=SAMPLE_RATE):
    """Đọc đúng đoạn [start, end] của một nhãn (không đọc cả file)."""
    import soundfile as sf
    path = item["audio"]
    if not os.path.isabs(path):
        path = str(PROJECT_ROOT / path)
    info = sf.info(path)
    a = max(0.0, item["start"] - item["audio_offset"])
    b = max(a, item["end"] - item["audio_offset"])
    y, file_sr = sf.read(path, start=int(a * info.samplerate), stop=int(b * info.samplerate),
                         dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if file_sr != sr:
        import librosa
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- download
def _ffmpeg_bin():
    local = PIPELINE_DIR / "ffmpeg.exe"
    return str(local) if local.exists() else (shutil.which("ffmpeg") or "ffmpeg")


def _ytdlp_cmd():
    exe = Path(sys.executable).parent / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp")
    return [str(exe)] if exe.exists() else [sys.executable, "-m", "yt_dlp"]


def _download_one(song_id, attempts=3):
    """YouTube hay trả 'Video unavailable'/rate-limit giả khi tải dồn dập → thử lại có chờ."""
    import time
    status = "error"
    for k in range(attempts):
        _, status = _download_once(song_id)
        if not status.startswith("error") or "Private video" in status:
            return song_id, status
        time.sleep(10 * (k + 1) ** 2)  # 10s, 40s, 90s
    return song_id, status


def _download_once(song_id):
    out = FULL_AUDIO_DIR / f"{song_id}.flac"
    if out.exists() and out.stat().st_size > 0:
        return song_id, "skip"
    tmp_pattern = str(FULL_AUDIO_DIR / f"tmp_{song_id}.%(ext)s")
    cmd = _ytdlp_cmd() + ["--quiet", "--no-warnings", "--no-playlist", "-f", "bestaudio",
                          "--sleep-requests", "1", "--sleep-interval", "2", "--max-sleep-interval", "5",
                          "-o", tmp_pattern]
    cookies = PIPELINE_DIR / "cookies.txt"
    if cookies.exists():
        cmd += ["--cookies", str(cookies)]
    cmd.append(f"https://www.youtube.com/watch?v={song_id}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
        tmp = next(iter(FULL_AUDIO_DIR.glob(f"tmp_{song_id}.*")), None)
        if tmp is None:
            return song_id, "error: không thấy file tạm"
        subprocess.run([_ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(tmp),
                        "-ar", str(SAMPLE_RATE), "-ac", "1", str(out)],
                       check=True, capture_output=True, text=True, timeout=600)
        tmp.unlink(missing_ok=True)
        return song_id, "ok"
    except Exception as e:
        for f in FULL_AUDIO_DIR.glob(f"tmp_{song_id}.*"):
            f.unlink(missing_ok=True)
        msg = getattr(e, "stderr", "") or str(e)
        return song_id, f"error: {msg.strip()[-200:]}"


def cmd_download(args):
    FULL_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    songs = select_songs(get_tracks_collection())
    ids = [d["_id"] for d in songs][: args.limit or None]
    ok = skip = err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_download_one, sid) for sid in ids]
        for i, fut in enumerate(as_completed(futs), 1):
            sid, status = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                err += 1
                print(f"  [{sid}] {status}")
            if i % 20 == 0 or i == len(ids):
                print(f"[{i}/{len(ids)}] ok={ok} skip={skip} lỗi={err}", flush=True)


# ---------------------------------------------------------------- verify offset
def _estimate_offset(engine, path, lines, probe_start, probe_len=30.0):
    """ASR có word timestamps trên 1 đoạn audio, khớp mờ với các dòng LRC → độ lệch (giây)."""
    import soundfile as sf
    from rapidfuzz import fuzz
    info = sf.info(path)
    a = max(0.0, probe_start)
    y, _ = sf.read(path, start=int(a * info.samplerate),
                   stop=int((a + probe_len) * info.samplerate), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    segs, _ = engine._model.transcribe(y, language=engine.language, beam_size=1, temperature=0.0,
                                       word_timestamps=True, condition_on_previous_text=False)
    words = [(_fold(w.word), w.start + a) for s in segs for w in (s.words or []) if _fold(w.word)]
    if not words:
        return None, 0.0
    deltas, tried = [], 0
    for ln in lines:
        if not (a - 8 <= ln["start"] <= a + probe_len):
            continue
        target = _fold(ln["text"])
        n = len(target.split())
        if n < 3:
            continue
        tried += 1
        best = (0, None)
        for k in range(0, max(1, len(words) - n + 1)):
            span = " ".join(w for w, _ in words[k:k + n])
            r = fuzz.ratio(target, span)
            if r > best[0]:
                best = (r, words[k][1])
        if best[0] >= 65:
            deltas.append(best[1] - ln["start"])
    if not deltas:
        return None, 0.0
    deltas.sort()
    return float(deltas[len(deltas) // 2]), len(deltas) / max(1, tried)


def cmd_verify(args):
    from lyricssearch.asr_engine import ASREngine
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    offsets = json.load(open(OFFSETS_PATH, encoding="utf-8")) if OFFSETS_PATH.exists() else {}
    engine = ASREngine()
    songs = select_songs(get_tracks_collection())
    todo = [d for d in songs if (FULL_AUDIO_DIR / f"{d['_id']}.flac").exists() and d["_id"] not in offsets]
    todo = todo[: args.limit or None]
    print(f"Cần kiểm tra lệch mốc: {len(todo)} bài")
    for i, d in enumerate(todo, 1):
        lines = lrc_lines_with_end(d["lyrics"]["synced_lrc"])
        if len(lines) < 4:
            continue
        path = str(FULL_AUDIO_DIR / f"{d['_id']}.flac")
        # Hai đoạn dò ở 1/3 và 2/3 bài; chỉ tin khi hai kết quả nhất quán
        probes = []
        for frac in (1 / 3, 2 / 3):
            try:
                probes.append(_estimate_offset(engine, path, lines, lines[int(len(lines) * frac)]["start"] - 2.0))
            except Exception as e:
                print(f"  [{d['_id']}] lỗi: {e}")
        found = [(o, q) for o, q in probes if o is not None]
        if len(found) == 2 and abs(found[0][0] - found[1][0]) <= 1.5:
            off, quality = (found[0][0] + found[1][0]) / 2, (found[0][1] + found[1][1]) / 2
        elif len(found) == 2:          # hai đoạn lệch khác nhau → LRC không khớp bản audio này
            off, quality = None, 0.0
        elif len(found) == 1:
            off, quality = found[0][0], found[0][1] / 2
        else:
            off, quality = None, 0.0
        offsets[d["_id"]] = {"offset": None if off is None else round(off, 2), "quality": round(quality, 2),
                             "probes": [None if o is None else round(o, 2) for o, _ in probes]}
        if i % 10 == 0 or i == len(todo):
            json.dump(offsets, open(OFFSETS_PATH, "w", encoding="utf-8"), indent=1)
            print(f"[{i}/{len(todo)}] lưu offsets", flush=True)
    json.dump(offsets, open(OFFSETS_PATH, "w", encoding="utf-8"), indent=1)


# ---------------------------------------------------------------- segment
def make_windows(lines, max_sec, min_sec=0.0):
    """Gom các dòng liên tiếp thành cửa sổ <= max_sec, phủ liên tục toàn bộ lời."""
    out, i = [], 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j + 1]["end"] - lines[i]["start"] + 2 * PAD <= max_sec:
            j += 1
        start, end = lines[i]["start"] - PAD, lines[j]["end"] + PAD
        if end - start >= min_sec:
            out.append((max(0.0, start), end, lines[i:j + 1]))
        i = j + 1
    return out


def cmd_segment(args):
    import soundfile as sf
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    offsets = json.load(open(OFFSETS_PATH, encoding="utf-8")) if OFFSETS_PATH.exists() else {}
    songs = select_songs(get_tracks_collection())
    suffix = "" if args.source == "full" else "_snippet"
    f_train = open(LABEL_DIR / f"train{suffix}.jsonl", "w", encoding="utf-8")
    f_query = open(LABEL_DIR / f"query{suffix}.jsonl", "w", encoding="utf-8")
    n_song = n_train = n_query = n_bad_offset = 0
    sec_train = 0.0
    for d in songs:
        sid = d["_id"]
        lines = lrc_lines_with_end(d["lyrics"]["synced_lrc"])
        if not lines:
            continue
        if args.source == "full":
            path = FULL_AUDIO_DIR / f"{sid}.flac"
            if not path.exists():
                continue
            audio_rel, audio_offset = path.relative_to(PROJECT_ROOT).as_posix(), 0.0
            dur = sf.info(str(path)).duration
            lo, hi = 0.0, dur
        else:
            snip = d.get("snippet") or {}
            raw = snip.get("path")
            if not raw:
                continue
            path = Path(raw.replace("\\", "/"))
            path = path if path.is_absolute() else PROJECT_ROOT / path
            if not path.exists():
                continue
            st = snip.get("start_time", 60)
            if isinstance(st, str) and ":" in st:
                mm, ss = st.split(":")
                st = int(mm) * 60 + float(ss)
            audio_rel, audio_offset = path.relative_to(PROJECT_ROOT).as_posix(), float(st or 60)
            lo, hi = audio_offset, audio_offset + sf.info(str(path)).duration

        off = offsets.get(sid)
        if off is not None:
            if off.get("offset") is None or off.get("quality", 0) < args.min_quality:
                n_bad_offset += 1
                continue
            shift = off["offset"]
            lines = [{**ln, "start": ln["start"] + shift, "end": ln["end"] + shift} for ln in lines]
        # chỉ giữ dòng nằm trọn trong audio
        lines = [ln for ln in lines if ln["start"] - PAD >= lo and ln["end"] + PAD <= hi]
        if not lines:
            continue
        split = split_of(sid)
        n_song += 1
        for f, max_sec, min_sec, kind in ((f_train, TRAIN_MAX_SEC, 2.0, "train"),
                                          (f_query, QUERY_MAX_SEC, QUERY_MIN_SEC, "query")):
            for start, end, grp in make_windows(lines, max_sec, min_sec):
                rec = {"song_id": sid, "split": split, "audio": audio_rel, "audio_offset": audio_offset,
                       "start": round(start, 2), "end": round(end, 2),
                       "text": " ".join(ln["text"] for ln in grp), "n_lines": len(grp),
                       "offset_verified": off is not None}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if kind == "train":
                    n_train += 1
                    sec_train += end - start
                else:
                    n_query += 1
    f_train.close()
    f_query.close()
    print(f"Nguồn: {args.source} | bài dùng được: {n_song} | loại do lệch mốc/không khớp: {n_bad_offset}")
    print(f"train{suffix}.jsonl: {n_train} cửa sổ ({sec_train/3600:.1f} giờ) | query{suffix}.jsonl: {n_query} cửa sổ")
    print(f"→ {LABEL_DIR}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("verify")
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("segment")
    p.add_argument("--source", choices=["full", "snippet"], default="full")
    p.add_argument("--min-quality", type=float, default=0.3,
                   help="Bỏ bài có tỉ lệ dòng LRC khớp ASR thấp hơn ngưỡng (chỉ áp dụng khi đã verify)")
    args = ap.parse_args()
    {"download": cmd_download, "verify": cmd_verify, "segment": cmd_segment}[args.cmd](args)


if __name__ == "__main__":
    main()
