"""Unit tests for raw acoustic redundancy scoring and AV divergence from V."""
from __future__ import annotations

import array
import math
from pathlib import Path
import tempfile
import unittest
import wave

from src.selection.information_value import select, utility
from src.selection.raw_audio_coverage import (
    PrecomputedAudioTrackAdapter,
    RawAudioConfig,
    extract_audio_window,
    load_mono_wav,
    raw_audio_coverage_from_vectors,
    score_candidate_raw_audio,
)


def _write_pcm_wav(path: Path, segments: list[tuple[float, float]], sample_rate: int = 16_000) -> None:
    """Write a real 16-bit PCM mono WAV with specified duration/amplitude sine segments."""
    samples = array.array("h")
    for dur, amp in segments:
        n = int(round(dur * sample_rate))
        for i in range(n):
            val = int(round(amp * 32767.0 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)))
            samples.append(max(-32768, min(32767, val)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())


class FakeCrossModalAudioEncoder:
    model_id = "fake-clap-test"

    def encode_audio(self, waveforms, sample_rate):
        return [[1.0, 0.0, 0.0] for _ in waveforms]

    def encode_text(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            if "siren" in low or "alarm" in low:
                out.append([0.99, 0.10, 0.0])
            elif "music" in low or "ambient" in low or "silence" in low:
                out.append([0.0, 0.0, 1.0])
            else:
                out.append([0.05, 0.99, 0.0])
        return out


class RawAudioCoverageTests(unittest.TestCase):
    def test_load_mono_wav_and_silence_gating(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "audio_16k.wav"
            # 3s loud tone followed by 3s silence
            _write_pcm_wav(wav_path, [(3.0, 0.5), (3.0, 0.0)], sample_rate=16_000)
            waveform, sr = load_mono_wav(wav_path, target_sr=16_000)
            self.assertEqual(sr, 16_000)
            self.assertEqual(len(waveform), 96_000)

            _, loud_db = extract_audio_window(waveform, sr, center=1.5, window_seconds=2.0)
            _, silent_db = extract_audio_window(waveform, sr, center=4.5, window_seconds=2.0)
            self.assertGreater(loud_db, -15.0)
            self.assertLess(silent_db, -80.0)

            gated = raw_audio_coverage_from_vectors(
                [1.0, 0.0], [1.0, 0.0], rms_db=silent_db, silence_db=-50.0
            )
            self.assertEqual(gated["raw_audio_coverage"], 0.0)
            self.assertEqual(gated["gated_reason"], "silence")

    def test_generic_soundtrack_contrast_prevents_false_penalty(self):
        # Audio matches background music (sim=0.30) as closely as the visual fact (sim=0.31)
        res = raw_audio_coverage_from_vectors(
            [0.31, 0.95],
            [1.0, 0.0],
            rms_db=-18.0,
            sim_low=0.20,
            sim_high=0.45,
            generic_embeddings=[[0.99, 0.0]],
            generic_margin=0.02,
        )
        self.assertEqual(res["raw_audio_coverage"], 0.0)
        self.assertEqual(res["gated_reason"], "generic_soundtrack")

    def test_av_diverges_from_v_when_raw_audio_explains_event(self):
        encoder = FakeCrossModalAudioEncoder()
        cand_loud_siren = {
            "id": "v:0",
            "event_time": 2.0,
            "estimated_seconds": 3.0,
            "raw_audio": {"embedding": [1.0, 0.0, 0.0], "rms_db": -12.0},
            "facts": [
                {
                    "text": "A loud siren flashes on the street",
                    "importance": 3,
                    "coverage": "unknown",  # ASR/tagger missed it, raw audio catches it!
                }
            ],
        }
        cand_silent_action = {
            "id": "v:1",
            "event_time": 8.0,
            "estimated_seconds": 3.0,
            "raw_audio": {"embedding": [1.0, 0.0, 0.0], "rms_db": -12.0},
            "facts": [
                {
                    "text": "A woman slips a key into her coat",
                    "importance": 2,
                    "coverage": "unknown",
                }
            ],
        }
        generic = encoder.encode_text(["background music", "ambient room noise", "silence"])
        for cand in (cand_loud_siren, cand_silent_action):
            scored = score_candidate_raw_audio(
                cand,
                cand["facts"][0]["text"],
                encoder=encoder,
                config=RawAudioConfig(),
                generic_embeddings=generic,
            )
            cand["facts"][0]["raw_audio_coverage"] = scored["raw_audio_coverage"]

        self.assertGreater(cand_loud_siren["facts"][0]["raw_audio_coverage"], 0.9)
        self.assertEqual(cand_silent_action["facts"][0]["raw_audio_coverage"], 0.0)

        u_v_siren = utility(cand_loud_siren, [], audio_penalty=False)
        u_av_siren = utility(cand_loud_siren, [], audio_penalty=True, audio_mode="hybrid")
        self.assertEqual(u_v_siren, 1.0)
        self.assertLess(u_av_siren, 0.10)

        cands = [cand_loud_siren, cand_silent_action]
        v_flat = select(cands, k=1, duration=30.0, gaps=[(0.0, 30.0)], audio_penalty=False)
        av_flat = select(cands, k=1, duration=30.0, gaps=[(0.0, 30.0)], audio_penalty=True)
        v_hier = select(cands, k=1, duration=30.0, gaps=[(0.0, 30.0)], mode="hierarchical", audio_penalty=False)
        av_hier = select(cands, k=1, duration=30.0, gaps=[(0.0, 30.0)], mode="hierarchical", audio_penalty=True)

        self.assertEqual(v_flat["selected"][0]["id"], "v:0")
        self.assertEqual(av_flat["selected"][0]["id"], "v:1")
        self.assertEqual(v_hier["selected"][0]["id"], "v:0")
        self.assertEqual(av_hier["selected"][0]["id"], "v:1")

    def test_precomputed_audio_track_adapter_for_audioclip_or_imagebind(self):
        adapter = PrecomputedAudioTrackAdapter(
            times=[1.0, 5.0, 10.0],
            embeddings=[[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]],
            text_encoder=lambda texts: [[1.0, 0.0] for _ in texts],
            model_id="imagebind-precomputed",
        )
        self.assertEqual(adapter.embedding_at(4.8), [0.0, 1.0])
        self.assertEqual(adapter.encode_text(["hello"]), [[1.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
