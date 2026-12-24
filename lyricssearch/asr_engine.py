"""
Module: asr_engine.py
=====================
Lớp bọc nhận diện giọng nói (ASR) tối ưu cho CPU.

- Backend mặc định: faster-whisper (CTranslate2, int8) — nhanh gấp 3-5 lần
  transformers.pipeline float32 trên CPU với chất lượng gần như tương đương.
- Backend "hf": giữ lại pipeline transformers cũ để so sánh/benchmark.

Giao diện tương thích ngược: đối tượng ASREngine có thể gọi như pipeline cũ
    engine({"array": y, "sampling_rate": 16000}) -> {"text": "..."}
nên các module cũ (demoweb.py, run_detailed_benchmark.py) vẫn chạy được.
"""

import os
import time
from pathlib import Path

import numpy as np

from lyricssearch.config import (
    PROJECT_ROOT, SAMPLE_RATE, WHISPER_LANGUAGE, WHISPER_MODEL,
    ASR_BACKEND, ASR_MODEL, ASR_COMPUTE_TYPE, ASR_BEAM_SIZE, ASR_CPU_THREADS,
    ASR_LANGUAGE, ASR_LANGUAGES,
)


def collapse_repeats(text, max_repeat=2, max_n=8):
    """
    Cắt chuỗi lặp liên tiếp do ảo giác ASR: một cụm 1..max_n từ lặp lại quá max_repeat lần
    liên tiếp chỉ giữ max_repeat lần ("em ơi em ơi em ơi em ơi" → "em ơi em ơi").
    """
    words = (text or "").split()
    if len(words) < 3:
        return (text or "").strip()
    out = []
    for w in words:
        out.append(w)
        for n in range(1, max_n + 1):
            k = n * (max_repeat + 1)
            if len(out) < k:
                break
            tail = out[-k:]
            unit = tail[-n:]
            if all(tail[i * n:(i + 1) * n] == unit for i in range(max_repeat + 1)):
                del out[-n:]
                break
    return " ".join(out)


def _resolve_model(name):
    """Cho phép ASR_MODEL là tên model ('small') hoặc đường dẫn (tương đối theo project)."""
    p = Path(name)
    if not p.is_absolute():
        p = PROJECT_ROOT / name
    return str(p) if p.exists() else name


class ASREngine:
    def __init__(self, backend=ASR_BACKEND, model=None, compute_type=ASR_COMPUTE_TYPE,
                 beam_size=ASR_BEAM_SIZE, cpu_threads=ASR_CPU_THREADS,
                 language=ASR_LANGUAGE, vad_filter=False):
        self.backend = backend
        # language=None hoặc "auto" → tự nhận ngôn ngữ trong self.languages
        self.language = None if language in (None, "", "auto") else language
        self.languages = [l.strip() for l in ASR_LANGUAGES.split(",") if l.strip()]
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        if backend == "faster-whisper":
            from faster_whisper import WhisperModel
            self.model_name = _resolve_model(model or ASR_MODEL)
            self._model = WhisperModel(
                self.model_name, device="cpu",
                compute_type=compute_type, cpu_threads=cpu_threads,
            )
        elif backend == "hf":
            import torch
            from transformers import pipeline
            self.model_name = model or WHISPER_MODEL
            torch.set_num_threads(cpu_threads)
            self._model = pipeline(
                "automatic-speech-recognition", model=self.model_name, device="cpu",
                torch_dtype=torch.float32,
                generate_kwargs={"task": "transcribe", "language": language},
            )
        else:
            raise ValueError(f"ASR backend không hợp lệ: {backend}")

    @property
    def label(self):
        return f"{self.backend}:{Path(self.model_name).name}"

    def transcribe(self, audio, sampling_rate=SAMPLE_RATE):
        """
        audio: np.ndarray mono float32.
        Trả về dict: text, avg_logprob (None với backend hf), elapsed (giây).
        """
        audio = np.asarray(audio, dtype=np.float32)
        if sampling_rate != SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=SAMPLE_RATE)

        t0 = time.perf_counter()
        if self.backend == "faster-whisper" and self.language is None and len(audio) <= 30 * SAMPLE_RATE:
            text, avg_logprob, lang = self._transcribe_autolang(audio)
            text = collapse_repeats(text)
            return {"text": text, "avg_logprob": avg_logprob, "language": lang,
                    "elapsed": time.perf_counter() - t0}
        if self.backend == "faster-whisper":
            # Trần số token theo độ dài clip: hát nhanh nhất ~4 âm tiết/s ≈ 8-10 token/s.
            # Chặn vòng lặp ảo giác (hallucination loop) — nguyên nhân chính của độ trễ 30s-120s.
            max_tokens = int(min(220, max(40, len(audio) / SAMPLE_RATE * 12)))
            segments, _info = self._model.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                beam_size=self.beam_size,
                temperature=0.0,                 # không fallback nhiều nhiệt độ → độ trễ ổn định
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=self.vad_filter,
                max_new_tokens=max_tokens,
            )
            texts, logps = [], []
            for seg in segments:
                texts.append(seg.text.strip())
                logps.append(seg.avg_logprob)
            text = " ".join(t for t in texts if t)
            avg_logprob = float(np.mean(logps)) if logps else None
        else:
            text = self._model({"array": audio, "sampling_rate": SAMPLE_RATE})["text"].strip()
            avg_logprob = None
        text = collapse_repeats(text)
        return {"text": text, "avg_logprob": avg_logprob, "elapsed": time.perf_counter() - t0}

    def _transcribe_autolang(self, audio):
        """
        Tự nhận ngôn ngữ nhưng chỉ chạy encoder MỘT lần (faster-whisper mặc định encode 2 lần:
        detect_language rồi transcribe → độ trễ gấp đôi). Clip ≤30s nên vừa 1 cửa sổ Whisper.
        Ngôn ngữ chỉ chọn trong ASR_LANGUAGES (mặc định vi, en) — kho bài là nhạc Việt có lời Anh.
        """
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        m = self._model
        features = pad_or_trim(m.feature_extractor(audio)[..., :m.feature_extractor.nb_max_frames])
        enc = m.encode(features)
        probs = dict((tok[2:-2], p) for tok, p in m.model.detect_language(enc)[0])
        lang = max(self.languages, key=lambda l: probs.get(l, 0.0))
        tok = Tokenizer(m.hf_tokenizer, True, task="transcribe", language=lang)
        prompt = list(tok.sot_sequence) + [tok.no_timestamps]
        max_tokens = int(min(220, max(40, len(audio) / SAMPLE_RATE * 12)))
        res = m.model.generate(enc, [prompt], beam_size=self.beam_size, max_length=len(prompt) + max_tokens,
                               return_scores=True, suppress_blank=True, suppress_tokens=[-1])[0]
        ids = [t for t in res.sequences_ids[0] if t < tok.eot]
        avg_logprob = float(res.scores[0]) if res.scores else None
        return tok.decode(ids).strip(), avg_logprob, lang

    def warmup(self):
        """Chạy thử 1 lần để nạp kernel/bộ nhớ, tránh request đầu tiên bị chậm."""
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    # Tương thích với transformers.pipeline cũ
    def __call__(self, inputs):
        if isinstance(inputs, dict):
            out = self.transcribe(inputs["array"], inputs.get("sampling_rate", SAMPLE_RATE))
        else:
            out = self.transcribe(inputs)
        return {"text": out["text"]}
