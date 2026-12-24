"""
benchmark_asr.py — So sánh cấu hình ASR + retrieval trên nhãn lời đồng bộ thời gian
=====================================================================================
Đo cho mỗi cấu hình ASR:
  - Độ trễ ASR (trung bình, p90) trên clip giống truy vấn thật (6-15s)
  - WER / CER (có dấu) và WER bỏ dấu (so với lời LRC của đúng đoạn đó)
  - Top-1 / Top-3 tìm đúng bài: bộ cũ (chỉ SBERT) và LyricsRetriever mới
  - Dòng "oracle": dùng chính lời đúng làm truy vấn → trần của retrieval

Ví dụ:
  python -m scripts.benchmark_asr --asr fw:small hf:openai/whisper-small --n 60
  python -m scripts.benchmark_asr --asr fw:small fw:models/phowhisper-small-ct2 --n 150
  python -m scripts.benchmark_asr --labels dataset/asr_labels/query_snippet.jsonl --split all

Nhãn tạo bởi: python pipeline/build_asr_labels.py segment
Lưu ý: WER chỉ đáng tin trên bài đã verify lệch mốc (offset_verified=true);
top-k tìm bài thì không phụ thuộc lệch mốc.
"""

import argparse
import gc
import json
import random
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

from lyricssearch.config import (
    PROJECT_ROOT, DATASET_DIR, SBERT_MODEL, FAISS_INDEX_PATH, ID_MAPPING_PATH,
    get_tracks_collection,
)
from lyricssearch.lyrics_retriever import LyricsRetriever, fold
from pipeline.build_asr_labels import load_clip, load_jsonl

BENCH_DIR = DATASET_DIR / "benchmarks"


def norm_words(text):
    text = unicodedata.normalize("NFC", (text or "").lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


def error_rate(ref, hyp):
    from rapidfuzz.distance import Levenshtein
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(ref, hyp) / len(ref)


def make_engine(spec):
    from lyricssearch.asr_engine import ASREngine
    backend, _, model = spec.partition(":")
    backend = {"fw": "faster-whisper", "hf": "hf"}.get(backend, backend)
    return ASREngine(backend=backend, model=model or None)


def legacy_topk(retriever, text, k=3):
    """Bộ tìm cũ: SBERT + FAISS, xếp theo chunk, khử trùng theo bài."""
    vec = retriever.sbert.encode([text], normalize_embeddings=True)
    _, ind = retriever.index.search(np.asarray(vec, dtype="float32"), 60)
    out = []
    for i in ind[0]:
        sid = retriever.mapping[i]["mongo_id"]
        if sid not in out:
            out.append(sid)
        if len(out) >= k:
            break
    return out


def is_hit(retriever, label_sid, pred_ids):
    """Đúng nếu trùng id, hoặc bài dự đoán có lời y hệt (nhiều video của cùng bài)."""
    key = retriever.songs.get(label_sid, {}).get("key", "")[:400]
    for sid in pred_ids:
        if sid == label_sid or (key and retriever.songs.get(sid, {}).get("key", "")[:400] == key):
            return True
    return False


def summarize(rows, name):
    lat = np.array([r["latency"] for r in rows]) if rows and "latency" in rows[0] else None
    s = {
        "name": name, "n": len(rows),
        "wer": float(np.mean([r["wer"] for r in rows])),
        "cer": float(np.mean([r["cer"] for r in rows])),
        "wer_folded": float(np.mean([r["wer_folded"] for r in rows])),
        "legacy_top1": float(np.mean([r["legacy_top1"] for r in rows])),
        "legacy_top3": float(np.mean([r["legacy_top3"] for r in rows])),
        "new_top1": float(np.mean([r["new_top1"] for r in rows])),
        "new_top3": float(np.mean([r["new_top3"] for r in rows])),
    }
    if lat is not None:
        s.update(latency_mean=float(lat.mean()), latency_p90=float(np.percentile(lat, 90)),
                 audio_sec_mean=float(np.mean([r["audio_sec"] for r in rows])))
    good = [r["new_score"] for r in rows if r["new_top1"]]
    bad = [r["new_score"] for r in rows if not r["new_top1"]]
    s["score_correct_p10"] = float(np.percentile(good, 10)) if good else None
    s["score_wrong_p90"] = float(np.percentile(bad, 90)) if bad else None
    return s


def evaluate(retriever, items, clips, transcribe=None):
    rows = []
    for it, y in zip(items, clips):
        if transcribe is None:            # oracle: dùng lời đúng
            hyp, latency = it["text"], None
        else:
            out = transcribe(y)
            hyp, latency = out["text"], out["elapsed"]
        ref_w, hyp_w = norm_words(it["text"]), norm_words(hyp)
        new = retriever.search(hyp, top_k=3) if hyp.strip() else []
        new_ids = [r["video_id"] for r in new]
        leg_ids = legacy_topk(retriever, hyp) if hyp.strip() else []
        row = {
            "song_id": it["song_id"], "start": it["start"], "end": it["end"],
            "ref": it["text"], "hyp": hyp,
            "wer": error_rate(ref_w.split(), hyp_w.split()),
            "cer": error_rate(ref_w.replace(" ", ""), hyp_w.replace(" ", "")),
            "wer_folded": error_rate(fold(ref_w).split(), fold(hyp_w).split()),
            "legacy_top1": is_hit(retriever, it["song_id"], leg_ids[:1]),
            "legacy_top3": is_hit(retriever, it["song_id"], leg_ids[:3]),
            "new_top1": is_hit(retriever, it["song_id"], new_ids[:1]),
            "new_top3": is_hit(retriever, it["song_id"], new_ids[:3]),
            "new_score": new[0]["score"] if new else 0.0,
            "audio_sec": len(y) / 16000,
        }
        if latency is not None:
            row["latency"] = latency
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=None, help="query.jsonl (mặc định: full nếu có, không thì snippet)")
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--n", type=int, default=60, help="số bài (mỗi bài 1 clip)")
    ap.add_argument("--asr", nargs="+", default=["fw:small"],
                    help="fw:<model|path> hoặc hf:<hf_model_id>")
    ap.add_argument("--verified-only", action="store_true", help="chỉ bài đã verify lệch mốc")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    label_dir = DATASET_DIR / "asr_labels"
    path = Path(args.labels) if args.labels else (
        label_dir / "query.jsonl" if (label_dir / "query.jsonl").exists() else label_dir / "query_snippet.jsonl")
    items = load_jsonl(path)
    if args.split != "all":
        items = [x for x in items if x["split"] == args.split]
    if args.verified_only:
        items = [x for x in items if x.get("offset_verified")]
    rng = random.Random(args.seed)
    by_song = {}
    for x in items:
        by_song.setdefault(x["song_id"], []).append(x)
    songs = sorted(by_song)
    rng.shuffle(songs)
    items = [rng.choice(by_song[s]) for s in songs[: args.n]]
    print(f"Nhãn: {path.name} | split={args.split} | {len(items)} clip / {len(items)} bài")

    import faiss
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer(SBERT_MODEL, device="cpu")
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    mapping = json.load(open(ID_MAPPING_PATH, encoding="utf-8"))
    retriever = LyricsRetriever(sbert, index, mapping, get_tracks_collection())
    missing = [x for x in items if x["song_id"] not in retriever.songs]
    if missing:
        print(f"Bỏ {len(missing)} clip vì bài không có trong chỉ mục lời")
        items = [x for x in items if x["song_id"] in retriever.songs]
    clips = [load_clip(x) for x in items]

    summaries, details = [], {}
    rows = evaluate(retriever, items, clips)
    summaries.append(summarize(rows, "oracle (lời đúng)"))
    for spec in args.asr:
        print(f"\n=== {spec} ===", flush=True)
        t = time.perf_counter()
        engine = make_engine(spec)
        engine.warmup()
        print(f"nạp model: {time.perf_counter() - t:.1f}s", flush=True)
        rows = evaluate(retriever, items, clips, transcribe=engine.transcribe)
        s = summarize(rows, spec)
        summaries.append(s)
        details[spec] = rows
        print(json.dumps(s, ensure_ascii=False, indent=1), flush=True)
        del engine
        gc.collect()

    print("\n" + "=" * 118)
    print(f"{'cấu hình':38} {'trễ TB':>7} {'p90':>6} {'WER':>6} {'CER':>6} {'WERkd':>6} "
          f"{'cũ@1':>6} {'cũ@3':>6} {'mới@1':>6} {'mới@3':>6} {'đúng p10':>8} {'sai p90':>8}")
    for s in summaries:
        lat = f"{s['latency_mean']:.2f}s" if "latency_mean" in s else "-"
        p90 = f"{s['latency_p90']:.2f}" if "latency_p90" in s else "-"
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{s['name'][:38]:38} {lat:>7} {p90:>6} {s['wer']:6.2f} {s['cer']:6.2f} {s['wer_folded']:6.2f} "
              f"{s['legacy_top1']:6.0%} {s['legacy_top3']:6.0%} {s['new_top1']:6.0%} {s['new_top3']:6.0%} "
              f"{fmt(s['score_correct_p10']):>8} {fmt(s['score_wrong_p90']):>8}")
    print("WERkd = WER bỏ dấu | cũ = SBERT+FAISS | mới = LyricsRetriever | "
          "đúng p10 / sai p90 = phân vị điểm top-1 (để chọn ngưỡng)")

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCH_DIR / f"asr_benchmark_{datetime.now():%Y%m%d_%H%M%S}.json"
    json.dump({"labels": str(path), "split": args.split, "n": len(items),
               "summaries": summaries, "details": details},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
