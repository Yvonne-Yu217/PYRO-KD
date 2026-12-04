"""Raw acoustic redundancy scoring via cross-modal audio-text embeddings.

Computes continuous acoustic coverage c_raw in [0, 1] directly from cached
16 kHz audio waveforms using CLAP or pluggable AudioCLIP/ImageBind adapters,
with silence and generic-soundtrack gating so background music or silence never
penalizes visual descriptions.
"""
from __future__ import annotations

import array
import bisect
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable
import wave

from src.selection.semantic_memory import cosine_similarity, unit_vector

RAW_AUDIO_VERSION = "raw-audio-coverage-v1"
DEFAULT_RAW_AUDIO_MODEL = "laion/clap-htsat-unfused"
GENERIC_SOUND_PROMPTS: tuple[str, ...] = (
    "background music",
    "ambient room noise",
    "silence",
)


@dataclass(frozen=True)
class RawAudioConfig:
    """Calibration and gating parameters for raw acoustic coverage."""

    model_name: str = DEFAULT_RAW_AUDIO_MODEL
    window_seconds: float = 3.0
    sample_rate: int = 16_000
    sim_low: float = 0.20
    sim_high: float = 0.45
    silence_db: float = -50.0
    generic_margin: float = 0.02

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not math.isfinite(self.window_seconds) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive and finite")
        if isinstance(self.sample_rate, bool) or self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not math.isfinite(self.sim_low) or not math.isfinite(self.sim_high) or self.sim_high <= self.sim_low:
            raise ValueError("sim_high must be finite and strictly greater than sim_low")
        if not math.isfinite(self.silence_db):
            raise ValueError("silence_db must be finite")
        if not math.isfinite(self.generic_margin) or self.generic_margin < 0:
            raise ValueError("generic_margin must be finite and non-negative")


@runtime_checkable
class CrossModalAudioEncoder(Protocol):
    """Pluggable cross-modal audio/text encoder (CLAP, AudioCLIP, ImageBind)."""

    model_id: str

    def encode_audio(self, waveforms: Sequence[Sequence[float]], sample_rate: int) -> list[list[float]]:
        """Encode audio windows into shared embedding space."""
        ...

    def encode_text(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode text descriptions into the same shared embedding space."""
        ...


def _resample_linear(samples: Sequence[float], orig_sr: int, target_sr: int) -> list[float]:
    if orig_sr == target_sr or not samples:
        return [float(x) for x in samples]
    ratio = orig_sr / float(target_sr)
    out_len = max(1, int(round(len(samples) * target_sr / float(orig_sr))))
    last = len(samples) - 1
    out: list[float] = []
    for i in range(out_len):
        pos = min(float(last), i * ratio)
        lo = int(math.floor(pos))
        hi = min(last, lo + 1)
        frac = pos - lo
        out.append(float(samples[lo]) * (1.0 - frac) + float(samples[hi]) * frac)
    return out


def load_mono_wav(audio_path: str | Path, target_sr: int = 16_000) -> tuple[list[float], int]:
    """Load a PCM WAV as mono float samples in [-1.0, 1.0], falling back to librosa if needed."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")
    try:
        with wave.open(str(path), "rb") as handle:
            nchannels = handle.getnchannels()
            sampwidth = handle.getsampwidth()
            framerate = handle.getframerate()
            nframes = handle.getnframes()
            comptype = handle.getcomptype()
            if comptype == "NONE" and sampwidth == 2 and nchannels >= 1 and framerate > 0:
                raw_bytes = handle.readframes(nframes)
                pcm = array.array("h")
                pcm.frombytes(raw_bytes)
                if nchannels == 1:
                    mono = [s / 32768.0 for s in pcm]
                else:
                    mono = [
                        sum(pcm[i + ch] for ch in range(nchannels)) / (nchannels * 32768.0)
                        for i in range(0, len(pcm), nchannels)
                    ]
                if framerate != target_sr:
                    mono = _resample_linear(mono, framerate, target_sr)
                return mono, target_sr
    except wave.Error:
        pass

    import librosa

    waveform, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return [float(x) for x in waveform.tolist()], int(sr)


def extract_audio_window(
    waveform: Sequence[float],
    sample_rate: int,
    center: float,
    window_seconds: float = 3.0,
) -> tuple[list[float], float]:
    """Extract zero-padded mono audio centered at `center` and compute RMS dBFS."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    width = max(1, int(round(window_seconds * sample_rate)))
    start = int(round((center - window_seconds / 2.0) * sample_rate))
    total_len = len(waveform)
    chunk = [0.0] * width
    lo = max(0, start)
    hi = min(total_len, start + width)
    if hi > lo:
        for idx in range(lo, hi):
            chunk[idx - start] = float(waveform[idx])
    sq_sum = math.fsum(x * x for x in chunk)
    rms = math.sqrt(sq_sum / width) if width else 0.0
    rms_db = 20.0 * math.log10(rms) if rms > 1e-5 else -100.0
    return chunk, rms_db


class CLAPCrossModalEncoder:
    """Lazy HuggingFace CLAP wrapper supporting both audio and text embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_RAW_AUDIO_MODEL,
        device: str | None = None,
        local_files_only: bool = False,
        eager: bool = False,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.model_id = model_name
        self.device = device
        self.local_files_only = local_files_only
        self._model = None
        self._processor = None
        if eager:
            self._load()

    def _load(self):
        if self._model is None or self._processor is None:
            import torch
            from transformers import ClapModel, ClapProcessor

            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.device = dev
            self._processor = ClapProcessor.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            self._model = (
                ClapModel.from_pretrained(
                    self.model_id, local_files_only=self.local_files_only
                )
                .to(dev)
                .eval()
            )
        return self._model, self._processor

    def encode_audio(
        self, waveforms: Sequence[Sequence[float]], sample_rate: int
    ) -> list[list[float]]:
        if not waveforms:
            return []
        import librosa
        import numpy as np
        import torch

        model, processor = self._load()
        target_sr = int(processor.feature_extractor.sampling_rate)
        prepared = [
            librosa.resample(
                np.asarray(w, dtype=np.float32), orig_sr=sample_rate, target_sr=target_sr
            )
            if sample_rate != target_sr
            else np.asarray(w, dtype=np.float32)
            for w in waveforms
        ]
        try:
            inputs = processor(audio=prepared, sampling_rate=target_sr, return_tensors="pt")
        except TypeError:  # pragma: no cover - older transformers parameter name
            inputs = processor(audios=prepared, sampling_rate=target_sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = model.get_audio_features(**inputs).float()
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return [[float(x) for x in row] for row in emb.cpu().numpy()]

    def encode_text(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        import torch

        model, processor = self._load()
        inputs = processor(text=items, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            emb = model.get_text_features(**inputs).float()
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return [[float(x) for x in row] for row in emb.cpu().numpy()]


class PrecomputedAudioTrackAdapter:
    """Drop-in adapter for precomputed AudioCLIP / ImageBind / CLAP track embeddings."""

    def __init__(
        self,
        times: Sequence[float],
        embeddings: Sequence[Sequence[float]],
        text_encoder: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        model_id: str = "precomputed-audio-track",
    ) -> None:
        if len(times) != len(embeddings):
            raise ValueError("times and embeddings must have identical lengths")
        if not times:
            raise ValueError("precomputed audio track must not be empty")
        paired = sorted(
            zip((float(t) for t in times), (unit_vector(e) for e in embeddings)),
            key=lambda item: item[0],
        )
        self.times = [t for t, _ in paired]
        self.embeddings = [list(e) for _, e in paired]
        self._text_encoder = text_encoder
        self.model_id = model_id

    def embedding_at(self, timestamp: float) -> list[float]:
        """Return the unit-normalized embedding nearest to `timestamp`."""
        pos = bisect.bisect_left(self.times, float(timestamp))
        candidates = [i for i in (pos - 1, pos) if 0 <= i < len(self.times)]
        best = min(candidates, key=lambda i: abs(self.times[i] - float(timestamp)))
        return list(self.embeddings[best])

    def encode_audio(
        self, waveforms: Sequence[Sequence[float]], sample_rate: int
    ) -> list[list[float]]:
        raise NotImplementedError(
            "PrecomputedAudioTrackAdapter indexes cached embeddings via embedding_at(timestamp)"
        )

    def encode_text(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        vectors = self._text_encoder(items)
        if len(vectors) != len(items):
            raise ValueError(
                f"text_encoder returned {len(vectors)} embeddings for {len(items)} texts"
            )
        return [list(unit_vector(v)) for v in vectors]


def raw_audio_coverage_from_vectors(
    audio_embedding: Sequence[float],
    text_embedding: Sequence[float],
    *,
    rms_db: float = -20.0,
    sim_low: float = 0.20,
    sim_high: float = 0.45,
    silence_db: float = -50.0,
    generic_embeddings: Sequence[Sequence[float]] = (),
    generic_margin: float = 0.02,
) -> dict[str, Any]:
    """Compute calibrated raw acoustic coverage in [0.0, 1.0] from aligned vectors."""
    if not math.isfinite(sim_low) or not math.isfinite(sim_high) or sim_high <= sim_low:
        raise ValueError("sim_high must be finite and greater than sim_low")
    if not math.isfinite(rms_db) or not math.isfinite(silence_db):
        raise ValueError("rms_db and silence_db must be finite")
    if rms_db < silence_db:
        return {
            "raw_audio_coverage": 0.0,
            "raw_audio_similarity": 0.0,
            "gated_reason": "silence",
        }

    sim = cosine_similarity(audio_embedding, text_embedding)
    if generic_embeddings:
        generic_sim = max(
            cosine_similarity(audio_embedding, g) for g in generic_embeddings
        )
        if sim <= generic_sim + generic_margin and sim < sim_high:
            return {
                "raw_audio_coverage": 0.0,
                "raw_audio_similarity": round(sim, 5),
                "generic_similarity": round(generic_sim, 5),
                "gated_reason": "generic_soundtrack",
            }

    c_raw = max(0.0, min(1.0, (sim - sim_low) / (sim_high - sim_low)))
    return {
        "raw_audio_coverage": round(c_raw, 5),
        "raw_audio_similarity": round(sim, 5),
        "gated_reason": None,
    }


def score_candidate_raw_audio(
    candidate: dict[str, Any],
    fact_text: str,
    encoder: CrossModalAudioEncoder | None = None,
    config: RawAudioConfig | None = None,
    generic_embeddings: Sequence[Sequence[float]] = (),
    text_embedding: Sequence[float] | None = None,
) -> dict[str, Any] | None:
    """Score one candidate's raw audio redundancy against a visual fact text."""
    raw_audio = candidate.get("raw_audio")
    if not isinstance(raw_audio, dict) or "embedding" not in raw_audio:
        return None
    cfg = config or RawAudioConfig()
    rms_db = float(raw_audio.get("rms_db", -20.0))
    if text_embedding is None:
        if encoder is None:
            raise ValueError(
                "score_candidate_raw_audio requires encoder or precomputed text_embedding"
            )
        encoded = encoder.encode_text([fact_text])
        if len(encoded) != 1:
            raise ValueError("audio text encoder must return one vector for one fact")
        text_embedding = encoded[0]
    return raw_audio_coverage_from_vectors(
        raw_audio["embedding"],
        text_embedding,
        rms_db=rms_db,
        sim_low=cfg.sim_low,
        sim_high=cfg.sim_high,
        silence_db=cfg.silence_db,
        generic_embeddings=generic_embeddings,
        generic_margin=cfg.generic_margin,
    )
