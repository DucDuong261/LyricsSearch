"""Thuc nghiem nhanh audio: CLAP embedding + chi muc cosine chinh xac (mo phong Qdrant).

Giao thuc:
  - Gallery: N bai, moi bai lay cua so 15 s dau (0-15 s) -> embedding 512-d, chuan hoa L2.
  - Truy van (mode diff): doan 8 s trong khoang 20-28 s cua CHINH bai do (khong trung gallery);
    (mode same): doan 5-13 s nam trong cua so da index.
  - Bien doi: sach, nhieu trang SNR 20/10/0 dB, doi cao do +-2 ban cung, doi nhip 0.9/1.1, giam am luong.
  - Do: Top-1, Top-3, MRR, do tre trung binh (encode + tim kiem).
Ket qua ghi vao docs/test_evidence/audio_experiment.json
"""
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lyricssearch.audio_encoder import encode_audio_array  # noqa: E402

SR = 16000
N_GALLERY = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_QUERY = int(sys.argv[2]) if len(sys.argv) > 2 else 100
MODE = sys.argv[3] if len(sys.argv) > 3 else "diff"   # same: truy van nam trong cua so da index; diff: khac doan
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None   # chi chay mot so dieu kien
TAG = sys.argv[5] if len(sys.argv) > 5 else ""             # hau to ten tep ket qua
OUT = ROOT / "docs" / "test_evidence" / (("audio_experiment" if MODE == "diff" else "audio_experiment_same") + TAG + ".json")


def add_noise(y, snr_db, rng):
    p = np.mean(y ** 2)
    n = rng.standard_normal(len(y)).astype(np.float32)
    n *= np.sqrt(p / (10 ** (snr_db / 10)) / np.mean(n ** 2))
    return y + n


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def main():
    files = sorted((ROOT / "dataset" / "snippets").glob("*.wav"))[:N_GALLERY]
    rng = np.random.default_rng(0)
    gal, enc_times = [], []
    for i, f in enumerate(files):
        y, _ = librosa.load(f, sr=SR, mono=True)
        t = time.perf_counter()
        gal.append(norm(encode_audio_array(y[: 15 * SR], SR)))
        enc_times.append(time.perf_counter() - t)
        if i % 20 == 0:
            print(f"index {i}/{len(files)}", flush=True)
    G = np.stack(gal)

    conds = {
        "clean": lambda y: y,
        "noise_20dB": lambda y: add_noise(y, 20, rng),
        "noise_10dB": lambda y: add_noise(y, 10, rng),
        "noise_0dB": lambda y: add_noise(y, 0, rng),
        "pitch_+2": lambda y: librosa.effects.pitch_shift(y, sr=SR, n_steps=2),
        "pitch_-2": lambda y: librosa.effects.pitch_shift(y, sr=SR, n_steps=-2),
        "tempo_0.9": lambda y: librosa.effects.time_stretch(y, rate=0.9),
        "tempo_1.1": lambda y: librosa.effects.time_stretch(y, rate=1.1),
        "volume_0.3": lambda y: y * 0.3,
    }
    results = {}
    qfiles = files[:N_QUERY]
    queries = []
    for f in qfiles:
        y, _ = librosa.load(f, sr=SR, mono=True)
        queries.append(y[20 * SR: 28 * SR] if MODE == "diff" else y[5 * SR: 13 * SR])
    for name, fn in conds.items():
        if ONLY and name not in ONLY:
            continue
        ranks, lat = [], []
        for qi, q in enumerate(queries):
            x = fn(q).astype(np.float32)
            t = time.perf_counter()
            e = norm(encode_audio_array(x, SR))
            s = G @ e
            order = np.argsort(-s)
            lat.append(time.perf_counter() - t)
            ranks.append(int(np.where(order == qi)[0][0]) + 1)
        r = np.array(ranks)
        results[name] = {
            "top1": float(np.mean(r == 1)), "top3": float(np.mean(r <= 3)),
            "top10": float(np.mean(r <= 10)), "mrr": float(np.mean(1.0 / r)),
            "latency_ms": float(np.mean(lat) * 1000),
        }
        print(name, results[name], flush=True)
    out = {"mode": MODE, "gallery": len(files), "queries": len(queries),
           "index_encode_ms": float(np.mean(enc_times) * 1000), "results": results}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
