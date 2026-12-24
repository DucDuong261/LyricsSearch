"""Do thoi gian tung buoc xu ly tin hieu (CPU). Ket qua: docs/test_evidence/perf_stages.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lyricssearch.audio_analysis import extract_audio_features  # noqa: E402
from lyricssearch.audio_preprocess import estimate_snr_db, reduce_noise  # noqa: E402
from lyricssearch.audio_utils import best_window, load_audio, peak_normalize  # noqa: E402

SR = 16000
OUT = ROOT / "docs" / "test_evidence" / "perf_stages.json"


def bench(fn, n):
    fn()  # khoi dong
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000.0


def main():
    f = sorted((ROOT / "dataset" / "snippets").glob("*.wav"))[0]
    y = load_audio(str(f))
    rng = np.random.default_rng(0)
    noisy = (y[: 15 * SR] + 0.1 * rng.standard_normal(15 * SR)).astype(np.float32)
    stages = {
        "load_audio": bench(lambda: load_audio(str(f)), 20),
        "best_window": bench(lambda: best_window(y, SR, 15.0), 200),
        "peak_normalize": bench(lambda: peak_normalize(y), 200),
        "extract_features": bench(lambda: extract_audio_features(str(f)), 3),
        "estimate_snr": bench(lambda: estimate_snr_db(noisy), 20),
        "reduce_noise": bench(lambda: reduce_noise(noisy, SR), 3),
    }
    out = {"stages_ms": stages, "audio": f.name}
    try:
        from lyricssearch.audio_encoder import encode_audio_array
        clip = y[: 15 * SR]
        out["clap_encode_ms"] = bench(lambda: encode_audio_array(clip, SR), 5)
    except Exception as e:  # pragma: no cover
        out["clap_encode_ms"] = float("nan")
        out["clap_error"] = str(e)
    G = rng.standard_normal((300, 512)).astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    q = G[0]
    out["cosine_search_ms"] = bench(lambda: np.argsort(-(G @ q))[:15], 2000)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
