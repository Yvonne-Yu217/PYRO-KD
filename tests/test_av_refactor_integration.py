"""Bounded end-to-end integration validation for the refactored AV selector pipeline."""
from __future__ import annotations

import array
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np
from PIL import Image, ImageDraw

from scripts.run_information_value import digest, do_select, evaluate, facts, generate, prepare
from src.audio import cues_io
from src.evaluation.speech_overlap import evaluate_intervals
from src.experiments.config import load_config
from src.experiments.data import clear_context_cache
from src.selection.information_value import available_slot
from src.selection.semantic_memory import SemanticMemory
from src.utils import visual_features as vf
from src.utils.audio_features import features_config_hash, invert_to_gaps
from src.utils.media import _source_fingerprint, config_hash


def _write_wav(path: Path, segments: list[tuple[float, float]], sample_rate: int = 16_000) -> None:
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


def _write_frames(cache_dir: Path, count: int, burst_index: int, cut_index: int) -> list[dict]:
    frames_dir = cache_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(count):
        bg = (25, 25, 35) if i < cut_index else (200, 200, 180)
        img = Image.new("RGB", (64, 48), color=bg)
        if i == burst_index:
            draw = ImageDraw.Draw(img)
            draw.rectangle((6, 6, 58, 42), fill=(255, 50, 50))
        path = frames_dir / f"{i:06d}.jpg"
        img.save(path, format="JPEG")
        frames.append({"index": i, "timestamp": round(i * 0.5, 4), "path": str(path)})
    return frames


def _build_dev_cache(
    cache_root: Path,
    video_id: str,
    duration: float,
    burst_idx: int,
    cut_idx: int,
    speech_intervals: list[tuple[float, float]],
    wav_segments: list[tuple[float, float]],
) -> None:
    source = cache_root / "sources" / f"{video_id}.mp4"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"synthetic-mp4-" + video_id.encode())

    cache_dir = cache_root / video_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    count = int(round(duration * 2))
    frames = _write_frames(cache_dir, count, burst_idx, cut_idx)
    wav_path = cache_dir / "audio_16k.wav"
    _write_wav(wav_path, wav_segments, sample_rate=16_000)

    settings = {
        "fps": 2.0,
        "sample_rate": 16_000,
        "max_side": 768,
        "manifest_version": 2,
        "source_fingerprint": _source_fingerprint(source),
    }
    manifest = {
        "video_id": video_id,
        "source": str(source.resolve()),
        "media_info": {"duration": duration, "has_video": True, "has_audio": True},
        "settings": settings,
        "config_hash": config_hash(settings),
        "audio_path": str(wav_path),
        "frames": frames,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Visual features with cached shot boundary & novelty
    novelty = [0.05] * count
    novelty[burst_idx] = 0.85
    novelty[cut_idx] = 0.95
    if count > 30:
        novelty[29] = 0.90  # post-cut action at t=14.5s inside speech [14.0, 15.2]
    v_features = {
        "version": vf.FEATURE_VERSION,
        "config": vf.DEFAULT_CONFIG,
        "config_hash": vf.features_hash(manifest, vf.DEFAULT_CONFIG),
        "num_frames": count,
        "embedding_dim": 4,
        "frame_times": [f["timestamp"] for f in frames],
        "novelty": novelty,
        "shots": [round(cut_idx * 0.5, 3)],
    }
    vf.write_features(cache_dir, v_features, np.eye(count, 4, dtype=np.float32) + 0.1)

    # Genuine audio_features.json
    vad_hash = features_config_hash(wav_path)
    gaps = invert_to_gaps(speech_intervals, duration)
    audio_features = {
        "audio_path": str(wav_path),
        "duration": duration,
        "config_hash": vad_hash,
        "speech": [[s, e] for s, e in speech_intervals],
        "gaps": [{"start": s, "end": e, "rms": 0.01, "onset": 0.1} for s, e in gaps],
    }
    (cache_dir / "audio_features.json").write_text(json.dumps(audio_features), encoding="utf-8")

    # Valid audio_cues.json stamped for WAV + VAD
    audio_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
    cues_record = {
        "version": cues_io.CUES_VERSION,
        "audio_sha256": audio_sha,
        "vad_hash": vad_hash,
        "duration": duration,
        "streams": {"asr": "ok", "tagger": "ok", "clap": "ok", "acoustic": "ok", "semantic": "ok", "diarization": "missing"},
        "asr": {"source": "whisper-vad-gated", "segments": [{"start": s, "end": e, "text": "Wait here."} for s, e in speech_intervals]},
        "events": [],
        "speech_cues": [],
    }
    cues_io.write_cues(cache_dir, cues_record)


class FakeVLMBackend:
    model_id = "fake-qwen2.5-vl-7b"
    max_side = 768

    def generate(self, requests):
        from src.generation.backends import GenResult

        results = []
        for req in requests:
            if req.id.endswith(":importance"):
                text = "3"
            elif req.id.endswith(":coverage"):
                text = "none"
            elif req.id.endswith(":visual-description"):
                if req.id.startswith("clip_a:") and ("0:01." in req.prompt or "0:05." in req.prompt or "0:08." in req.prompt):
                    text = "A loud siren flashes on a car."
                elif req.id.startswith("clip_a:"):
                    text = "A woman pockets a brass key."
                elif "00000" in req.id:
                    text = "A dog jumps over a fence."
                elif "00001" in req.id:
                    text = "A hound leaps across a barrier."
                else:
                    text = "A train leaves the dark station."
            else:
                text = "A woman pockets a key."
            results.append(GenResult(req.id, text=text, new_tokens=8))
        return results


class FakeAudioEncoder:
    model_id = "fake-clap-htsat"

    def encode_audio(self, waveforms, sample_rate):
        return [[1.0, 0.0, 0.0] for _ in waveforms]

    def encode_text(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            if "siren" in low:
                out.append([0.99, 0.05, 0.0])
            elif "music" in low or "ambient" in low or "silence" in low:
                out.append([0.0, 0.0, 1.0])
            else:
                out.append([0.0, 0.99, 0.0])
        return out


class FakeSemanticEncoder:
    def encode(self, texts):
        out = []
        for t in texts:
            low = t.lower()
            if "dog" in low or "hound" in low:
                out.append([0.98, 0.10, 0.0])
            elif "train" in low:
                out.append([0.0, 0.98, 0.10])
            elif "siren" in low:
                out.append([0.0, 0.10, 0.98])
            else:
                out.append([0.50, 0.50, 0.70])
        return out


class AVRefactorIntegrationTests(unittest.TestCase):
    def test_end_to_end_pipeline_scheduler_tts_and_immutability(self):
        clear_context_cache()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            data_dir = root / "reframed_data"
            cache_root = root / "cache"
            out_dir = root / "out"
            data_dir.mkdir()

            # Build 2-video validation dataset
            rows = [
                {
                    "rottentomatoes_id": "rt_a",
                    "imdb_id": "movie_1",
                    "video_id": "clip_a",
                    "audio_description_us": "1\n00:00:15,500 --> 00:00:17,500\nShe pockets a key.\n",
                    "audio_description_uk": "",
                    "subtitles": "",
                    "sdh": "",
                    "screenplay": None,
                    "movie_duration": 100.0,
                    "video_start": 0.0,
                    "video_duration": 24.0,
                },
                {
                    "rottentomatoes_id": "rt_b",
                    "imdb_id": "movie_2",
                    "video_id": "clip_b",
                    "audio_description_us": "1\n00:00:02,000 --> 00:00:04,000\nA dog jumps.\n",
                    "audio_description_uk": "",
                    "subtitles": "",
                    "sdh": "",
                    "screenplay": None,
                    "movie_duration": 100.0,
                    "video_start": 0.0,
                    "video_duration": 20.0,
                },
            ]
            (data_dir / "validation.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            splits_path = root / "splits.json"
            splits_path.write_text(
                json.dumps(
                    {
                        "k_rule": {"rate_per_minute": 3.0},
                        "clips": [{"video_id": "clip_a"}, {"video_id": "clip_b"}],
                    }
                ),
                encoding="utf-8",
            )
            cfg_path = root / "dev.toml"
            cfg_path.write_text(
                f"""
[experiment]
name = "av_refactor_dev_smoke"
seed = 0
task = "ad"
allow_test = false

[dataset]
name = "reframed"
root = "{data_dir}"
split = "validation"
subset = "dev"
splits_config = "{splits_path}"

[paths]
cache_root = "{cache_root}"
output_root = "{out_dir}"

[k_rule]

[selection]
tolerance_seconds = 2.0
duration_slack_seconds = 1.0
num_frames = 4
span_seconds = 2.0

[models.qwen]
backend = "hf_vlm"
model = "synthetic-qwen"
batch_size = 1
max_side = 768

[generation]
max_new_tokens = 128
temperature = 0.0
word_limit_policy = "flag"
""",
                encoding="utf-8",
            )

            # clip_a: burst at frame 11 (5.5s), shot cut at frame 20 (10.0s), speech [14.0, 15.2]
            _build_dev_cache(
                cache_root,
                "clip_a",
                duration=24.0,
                burst_idx=11,
                cut_idx=20,
                speech_intervals=[(14.0, 15.2)],
                wav_segments=[(24.0, 0.4)],
            )
            _build_dev_cache(
                cache_root,
                "clip_b",
                duration=20.0,
                burst_idx=6,
                cut_idx=16,
                speech_intervals=[],
                wav_segments=[(20.0, 0.3)],
            )

            cfg = load_config(cfg_path)
            args = SimpleNamespace(
                qa=False,
                audio_qa=False,
                stride=4.0,
                candidate_mode="dynamic",
                num_frames=4,
                min_window=1.5,
                max_window=3.0,
                min_separation=1.5,
                max_gap=6.0,
                motion_source="hybrid",
                similarity_mode="semantic",
                similarity_floor=0.0,
                audio_coverage_mode="hybrid",
                raw_audio_model="fake-clap-htsat",
                raw_audio_window=3.0,
                raw_sim_low=0.20,
                raw_sim_high=0.45,
                silence_db=-50.0,
                no_raw_audio=False,
                limit=None,
                allow_partial=False,
                prior="P0",
            )

            prepare(cfg, out_dir, args, audio_encoder=FakeAudioEncoder())
            prepared = json.loads((out_dir / "prepared.json").read_text())
            self.assertEqual(prepared["candidate_mode"], "dynamic")
            for v in prepared["videos"]:
                for c in v["candidates"]:
                    self.assertIn("raw_audio", c)
                    self.assertNotIn("raw_audio", c["audio_evidence"])
                    s0, s1 = c["scene_bounds"]
                    self.assertTrue(all(s0 - 1e-6 <= ft <= s1 + 1e-6 for ft in c["frame_times"]))

            vlm = FakeVLMBackend()
            audio_enc = FakeAudioEncoder()
            facts(cfg, out_dir, args, backend=vlm, audio_encoder=audio_enc)
            memory = SemanticMemory(FakeSemanticEncoder())
            do_select(out_dir, args, semantic_memory=memory)

            selection = json.loads((out_dir / "selection.json").read_text())
            by_cond_vid = {(row["condition"], row["video_id"]): row for row in selection}
            v_flat_a = [c["id"] for c in by_cond_vid[("V-flat", "clip_a")]["selected"]]
            av_flat_a = [c["id"] for c in by_cond_vid[("AV-flat", "clip_a")]["selected"]]
            v_hier_a = [c["id"] for c in by_cond_vid[("V-hierarchical", "clip_a")]["selected"]]
            av_hier_a = [c["id"] for c in by_cond_vid[("AV-hierarchical", "clip_a")]["selected"]]
            self.assertNotEqual(v_flat_a, av_flat_a)
            self.assertNotEqual(v_hier_a, av_hier_a)

            # On clip_b, semantic memory prevents choosing the dog/hound paraphrase twice
            av_flat_b = by_cond_vid[("AV-flat", "clip_b")]["selected"]
            texts_b = [c["facts"][0]["text"] for c in av_flat_b]
            self.assertFalse(any("dog" in t.lower() for t in texts_b) and any("hound" in t.lower() for t in texts_b))

            generate(cfg, out_dir, args, backend=vlm)
            # Confirm raw_audio never leaked into generation prompts
            for req_file in (out_dir / "requests").glob("*.json"):
                req_payload = json.loads(req_file.read_text())
                prompt_text = req_payload["request"]["prompt"]
                self.assertNotIn("raw_audio", prompt_text)
                self.assertNotIn("embedding", prompt_text)

            evaluate(cfg, out_dir, args)
            self.assertTrue((out_dir / "placement-summary.json").is_file())

            # Shared scheduler / Piper measured duration check on clip_a AV-flat
            clip_a_prep = next(v for v in prepared["videos"] if v["video_id"] == "clip_a")
            occupied = []
            emitted = []
            for cand in by_cond_vid[("AV-flat", "clip_a")]["selected"]:
                measured_tts_seconds = 1.8
                slot = available_slot(
                    cand["event_time"],
                    measured_tts_seconds,
                    clip_a_prep["gaps"],
                    occupied,
                    clip_a_prep["duration"],
                )
                if slot is not None:
                    occupied.append((slot, slot + measured_tts_seconds))
                    emitted.append({"id": cand["id"], "start": slot, "duration": measured_tts_seconds})
            metrics = evaluate_intervals(
                emitted,
                clip_a_prep["speech"],
                clip_a_prep["speech"],
                clip_a_prep["duration"],
            )
            self.assertEqual(metrics["narration_excess_layer_seconds"], 0.0)
            self.assertEqual(metrics["speech_overlap_seconds_timeline"]["union"], 0.0)
            # Confirm event_time != playback time when candidate event falls inside speech [14.0, 15.2]
            delayed = available_slot(14.5, 1.8, clip_a_prep["gaps"], [], clip_a_prep["duration"])
            self.assertIsNotNone(delayed)
            self.assertGreaterEqual(delayed, 15.45)
            self.assertNotAlmostEqual(delayed, 14.5)

            # CLI subprocess check: precompute embeddings on facts so CLI runs fully offline,
            # verify implementation.json tracks all 5 modules, and verify mismatch rejection.
            sem = FakeSemanticEncoder()
            for fpath in (out_dir / "facts").glob("*.json"):
                row = json.loads(fpath.read_text())
                if row.get("facts"):
                    row["facts"][0]["embedding"] = sem.encode([row["facts"][0]["text"]])[0]
                    fpath.write_text(json.dumps(row))

            repo_root = Path(__file__).resolve().parents[1]
            env = {**os.environ, "PYTHONPATH": str(repo_root)}
            proc = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_information_value.py",
                    "--config",
                    str(cfg_path),
                    "--output",
                    str(out_dir),
                    "--stage",
                    "select",
                    "--similarity-mode",
                    "semantic",
                ],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("AV-flat", proc.stdout)
            impl = json.loads((out_dir / "implementation.json").read_text())
            self.assertEqual(
                set(impl.keys()),
                {
                    "scripts/run_information_value.py",
                    "src/selection/information_value.py",
                    "src/selection/semantic_memory.py",
                    "src/selection/dynamic_candidates.py",
                    "src/selection/raw_audio_coverage.py",
                },
            )

            # Tampering with a tracked module hash in implementation.json must abort!
            impl["src/selection/raw_audio_coverage.py"] = "0" * 64
            (out_dir / "implementation.json").write_text(json.dumps(impl))
            bad = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_information_value.py",
                    "--config",
                    str(cfg_path),
                    "--output",
                    str(out_dir),
                    "--stage",
                    "select",
                    "--similarity-mode",
                    "semantic",
                ],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("implementation changed", bad.stderr)


if __name__ == "__main__":
    unittest.main()
