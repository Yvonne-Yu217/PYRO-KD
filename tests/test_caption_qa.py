"""Caption-based and question-only QA: prompts, moments, bundles, and the whole CLI chain (no model)."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image

from scripts import build_caption_moments as bm
from scripts import build_caption_qa_inputs as bq
from scripts import report_caption_qa as report
from scripts import run_ad_vlm, run_qa_vlm
from scripts.analyze_family import analyze_family
from scripts.export_qa_paired_metrics import export_reports
from src.evaluation.qa import score_qa
from src.generation.qa import build_qa_prompt, evidence_of

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ["One", "Two", "Three", "Four", "Five"]


def frame_prompt_row():
    return {"question": "What happens?", "options": OPTIONS, "frames": ["a.jpg", "b.jpg"],
            "frame_times": [0.0, 2.0], "audio_context": "none"}


def text_row(evidence, **extra):
    row = {"question": "What happens?", "options": OPTIONS, "evidence": evidence, "frames": [], "frame_times": [],
           "audio_context": "none"}
    if evidence == "captions":
        row["captions"] = [{"time": 1.0, "text": "A man sits."}, {"time": 5.5, "text": "He  \"waves\"."}]
    return {**row, **extra}


def frame_rows(dataset="egoschema", videos=("v1", "v2"), condition="U", frames=None):
    rows = []
    for i, video in enumerate(videos):
        times = [2.0, 6.0, 10.0]
        rows.append({
            "id": video, "video_id": video, "dataset": dataset, "split": "pilot", "selector": "U",
            "selection_condition": condition, "protocol_status": "test", "question": f"Question {i}?",
            "options": OPTIONS, "frames": frames or [f"{video}_{j}.jpg" for j in range(12)],
            "frame_times": [t + d for t in times for d in (-1.0, -0.4, 0.4, 1.0)], "selected_times": times,
            "k_requested": 3, "k_realized": 3, "k_shortfall": 0, "frames_per_moment": 4, "window_seconds": 2.0,
            "duration": 12.0, "audio_context": "none", "source_sha256": {"questions": "q"}})
    return rows


def caption_row(moment, output="A man walks.", **extra):
    return {"id": moment["id"], "video_id": moment["video_id"], "time": moment["time"], "output": output,
            "temperature": 0.0, "max_new_tokens": 128, "run_fingerprint": "fp", "word_limit": moment["word_limit"],
            **extra}


def moments_for(rows, speech_for=None, **kw):
    return bm.build_moments(bm.videos_of(rows), "frames-sha", speech_for, **kw)


class PromptTest(unittest.TestCase):
    def test_frame_prompt_is_byte_identical_to_the_published_protocol(self):
        expected = ("Answer the multiple-choice question using the supplied video frames. Frames are in chronological "
                    "order at these times in seconds: 0.000, 2.000.\nQuestion: What happens?\nA. One\nB. Two\nC. Three\n"
                    "D. Four\nE. Five\nReturn exactly one letter (A, B, C, D, E) and no explanation.")
        self.assertEqual(build_qa_prompt(frame_prompt_row()), expected)
        self.assertEqual(build_qa_prompt({**frame_prompt_row(), "evidence": "frames"}), expected)
        self.assertEqual(evidence_of({}), "frames")

    def test_captions_come_first_in_time_order_then_question_and_options(self):
        prompt = build_qa_prompt(text_row("captions"))
        self.assertIn('[1.000] "A man sits."\n[5.500] "He \\"waves\\"."\nQuestion: What happens?\nA. One', prompt)
        self.assertNotIn("frames", prompt)

    def test_question_only_prompt_has_no_video_evidence(self):
        prompt = build_qa_prompt(text_row("none"))
        self.assertTrue(prompt.startswith("Answer the multiple-choice question. No video frames or descriptions"))
        self.assertTrue(prompt.endswith("Return exactly one letter (A, B, C, D, E) and no explanation."))

    def test_evidence_cannot_be_mixed(self):
        bad = [text_row("captions", frames=["a.jpg"], frame_times=[0.0]), text_row("captions", audio_context="timeline"),
               text_row("captions", audio_timeline=[{"text": "x"}]), text_row("captions", captions=[]),
               text_row("none", captions=[{"time": 0, "text": "x"}]), text_row("other"),
               {**frame_prompt_row(), "captions": [{"time": 0, "text": "x"}]},
               text_row("captions", captions=[{"time": 5, "text": "x"}, {"time": 1, "text": "y"}]),
               text_row("captions", captions=[{"time": 5, "text": "  "}]),
               text_row("captions", captions=[{"time": float("nan"), "text": "x"}])]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                build_qa_prompt(row)

    def test_answer_labels_are_rejected_everywhere(self):
        with self.assertRaisesRegex(ValueError, "labels"):
            build_qa_prompt(text_row("captions", captions=[{"time": 1, "text": "x", "answer": 2}]))
        with self.assertRaisesRegex(ValueError, "labels"):
            build_qa_prompt(text_row("none", caption_source={"label": 1}))


class MomentsTest(unittest.TestCase):
    def test_times_and_frames_are_copied_and_questions_are_not(self):
        rows, rep = moments_for(frame_rows())
        self.assertEqual([m["time"] for m in rows], [2.0, 6.0, 10.0] * 2)
        self.assertEqual(rows[1]["frames"], ["v1_4.jpg", "v1_5.jpg", "v1_6.jpg", "v1_7.jpg"])
        self.assertEqual({m["word_limit"] for m in rows}, {15})
        self.assertFalse({"question", "options"} & set().union(*rows))
        self.assertEqual([r["num_written"] for r in rep], [3, 3])
        self.assertEqual({m["word_limit"] for m in moments_for(frame_rows(), fallback_words=8)[0]}, {8})

    def test_vad_budget_skips_and_reports_moments_inside_speech(self):
        rows, rep = moments_for(frame_rows("video-mme", ("v1",)), lambda v: [(5.0, 7.0)])
        self.assertEqual([(m["time"], m["word_limit"]) for m in rows], [(2.0, 9), (10.0, 6)])
        self.assertEqual([s["time"] for s in rep[0]["skipped_moments"]], [6.0])

    def test_questions_of_one_video_must_share_their_moments(self):
        a, b = frame_rows("video-mme", ("v1", "v2"))
        self.assertEqual(len(bm.videos_of([a, {**a, "id": "q2", "question": "Other?"}])), 1)
        with self.assertRaisesRegex(ValueError, "disagree"):
            bm.videos_of([a, {**b, "video_id": "v1"}])

    def test_wrong_frame_count_and_timeline_inputs_are_rejected(self):
        row = frame_rows()[0]
        with self.assertRaisesRegex(ValueError, "frames per selected time"):
            bm.videos_of([{**row, "frames": row["frames"][:-1]}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.jsonl"
            path.write_text(json.dumps({**row, "audio_context": "timeline"}) + "\n")
            with self.assertRaisesRegex(ValueError, "without audio context"):
                bm.read_frame_inputs(path)


class BundleTest(unittest.TestCase):
    def setUp(self):
        self.moments, _ = moments_for(frame_rows())

    def test_ordered_by_time_and_retries_superseded(self):
        rows = [caption_row(self.moments[0], "", error="generate: OOM")]
        rows += [caption_row(m, f"At {m['time']}") for m in reversed(self.moments)]
        bundles, statuses = bq.build_bundles(list(reversed(self.moments)), rows)
        self.assertEqual([c["text"] for c in bundles["v1"]], ["At 2.0", "At 6.0", "At 10.0"])
        self.assertEqual(statuses["v1"], {"used": 3})

    def test_unfinished_captions_stop_the_build(self):
        rows = [caption_row(m) for m in self.moments]
        with self.assertRaisesRegex(ValueError, "missing or retryable"):
            bq.build_bundles(self.moments, rows[:-1])
        rows[-1] = caption_row(self.moments[-1], "", error="generate: OutOfMemoryError()")
        with self.assertRaisesRegex(ValueError, "missing or retryable"):
            bq.build_bundles(self.moments, rows)

    def test_failed_captions_are_dropped_or_truncated_but_never_shown_whole(self):
        long = " ".join(["word"] * 20)
        rows = [caption_row(m) for m in self.moments]
        rows[0] = caption_row(self.moments[0], long, word_limit_exceeded=True, error=" word_limit_exceeded: 20 > 15")
        rows[1] = caption_row(self.moments[1], "cut off", hit_token_limit=True, error="hit_token_limit")
        rows[2] = caption_row(self.moments[2], "  ")
        bundles, statuses = bq.build_bundles(self.moments, rows)
        self.assertEqual(bundles["v1"], [])
        self.assertEqual(statuses["v1"], {"word_limit_exceeded": 1, "hit_token_limit": 1, "empty_output": 1})
        bundles, statuses = bq.build_bundles(self.moments, rows, "truncate")
        self.assertEqual([len(c["text"].split()) for c in bundles["v1"]], [15])
        self.assertEqual(statuses["v1"]["used_truncated"], 1)

    def test_unknown_duplicate_and_mismatched_captions_rejected(self):
        rows = [caption_row(m) for m in self.moments]
        for bad in (rows + [caption_row({**self.moments[0], "id": "other"})], rows + [rows[0]],
                    [{**rows[0], "time": 3.0}] + rows[1:]):
            with self.assertRaises(ValueError):
                bq.build_bundles(self.moments, bad)

    def test_video_without_captions_is_skipped_with_a_reason(self):
        rows, skipped = bq.question_rows(frame_rows(), "captions", {"v1": [{"time": 1.0, "text": "x"}], "v2": []}, {})
        self.assertEqual([r["id"] for r in rows], ["v1"])
        self.assertEqual(skipped, [{"id": "v2", "video_id": "v2", "reason": "no_captions"}])

    def test_moment_coverage_and_provenance_checks(self):
        moments, rep = moments_for(frame_rows("video-mme", ("v1",)), lambda v: [(5.0, 7.0)])
        videos = bm.videos_of(frame_rows("video-mme", ("v1",)))
        sidecar = {"moments_sha256": "m", "frame_inputs_sha256": "f", "videos": rep}
        bq.check_moments(moments, "m", sidecar, videos, "f")
        for args in ((moments[:-1], "m", sidecar, videos, "f"), (moments, "x", sidecar, videos, "f"),
                     (moments, "m", sidecar, videos, "x")):
            with self.assertRaises(ValueError):
                bq.check_moments(*args)
        settings = {**bq.REQUIRED_SETTINGS, "model_id": "m", "max_side": 768, "span": 2.0}
        prov = {"input_sha256": "s", "run_fingerprint": "fp", "settings": settings}
        rows = [{"run_fingerprint": "fp"}]
        bq.check_caption_run("s", rows, prov, "m", 768, 2.0)
        for key, value in (("prior", "P1"), ("audio_context", "timeline"), ("max_side", 224), ("temperature", 0.7)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "settings differ"):
                bq.check_caption_run("s", rows, {**prov, "settings": {**settings, key: value}}, "m", 768, 2.0)
        with self.assertRaisesRegex(ValueError, "not generated from these moments"):
            bq.check_caption_run("other", rows, prov, "m", 768, 2.0)
        with self.assertRaisesRegex(ValueError, "provenance"):
            bq.check_caption_run("s", [{"run_fingerprint": "old"}], prov, "m", 768, 2.0)


class ChainTest(unittest.TestCase):
    """frame inputs -> moments -> run_ad_vlm -> QA inputs -> run_qa_vlm -> scoring, with a fake model."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        image = self.root / "f.jpg"
        Image.new("RGB", (8, 8)).save(image)
        self.rows = frame_rows(frames=[str(image)] * 12)
        self.frames = self.root / "frames.jsonl"
        self.frames.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.seen = []
        fake = types.SimpleNamespace(__version__="test")
        import torch  # before patching sys.modules: torch cannot be imported twice
        self.enterContext(mock.patch.dict(sys.modules, {"transformers": fake}))
        self.enterContext(mock.patch.object(torch.cuda, "device_count", lambda: 0))
        self.enterContext(mock.patch.object(torch.cuda, "is_available", lambda: False))

    def cli(self, main, *argv):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["x", *map(str, argv)]), contextlib.redirect_stdout(out):
            try:
                main()
            except SystemExit as exc:
                self.assertEqual(exc.code, 0)
        return out.getvalue()

    def model(self, module, reply):
        def generate(processor, model, images, prompts, **kw):
            self.seen.append((images, prompts))
            n = len(prompts)
            return [reply] * n, [reply] * n, [2] * n
        return mock.patch.multiple(module, load_model=lambda *a: (None, None, "fake"), generate_batch=generate)

    def make_captions(self):
        self.cli(bm.main, "--frame-inputs", self.frames, "--word-budget", "no-audio", "--output", self.root / "m.jsonl")
        with self.model(run_ad_vlm, "A man walks."):
            self.cli(run_ad_vlm.main, "--model", "org/vlm", "--input", self.root / "m.jsonl", "--output",
                     self.root / "c.jsonl", "--audio-context", "none")

    def build(self, evidence, name, *extra):
        self.cli(bq.main, "--evidence", evidence, "--frame-inputs", self.frames, "--output", self.root / name, *extra)
        return [json.loads(x) for x in (self.root / name).read_text().splitlines()]

    def caption_args(self):
        return ("--moments", self.root / "m.jsonl", "--captions", self.root / "c.jsonl", "--expected-model", "org/vlm",
                "--expected-max-side", "768")

    def answer(self, source, reply="B"):
        out = self.root / f"pred-{source}"
        with self.model(run_qa_vlm, reply):
            self.cli(run_qa_vlm.main, "--model", "org/vlm", "--input", self.root / source, "--output", out)
        return [json.loads(x) for x in out.read_text().splitlines()]

    def test_whole_chain_sends_no_images_and_scores_against_frame_qa(self):
        self.make_captions()
        self.assertEqual(len(self.seen[0][0][0]), 4)  # captioning does see the four frames
        rows = self.build("captions", "qa.jsonl", *self.caption_args())
        self.assertEqual([r["id"] for r in rows], ["v1", "v2"])
        self.assertEqual((rows[0]["num_captions"], rows[0]["caption_words"]), (3, 9))
        self.build("none", "none.jsonl")
        self.seen.clear()
        caption_preds = self.answer("qa.jsonl")
        none_preds = self.answer("none.jsonl", "A")
        frame_preds = self.answer("frames.jsonl")
        images = [call[0] for call in self.seen]
        self.assertEqual(images[:4], [[[]]] * 4)
        self.assertEqual([len(i[0]) for i in images[4:]], [12, 12])
        self.assertIn('[2.000] "A man walks."', caption_preds[0]["prompt"])
        self.assertEqual(caption_preds[0]["evidence"], "captions")
        self.assertEqual(caption_preds[0]["caption_source"]["captions_sha256"],
                         hashlib.sha256((self.root / "c.jsonl").read_bytes()).hexdigest())
        self.assertFalse({"evidence", "num_captions", "caption_words", "caption_source"} & set(frame_preds[0]))
        self.assertEqual(len({p[0]["run_fingerprint"] for p in (caption_preds, none_preds, frame_preds)}), 3)

        evaluations = []
        for name, preds in (("U", frame_preds), ("U-captions", caption_preds), ("question-only", none_preds)):
            evaluations.append((name, {**score_qa(preds, {"v1": 1, "v2": 1}, 5), "config_sha256": "c",
                                       "answers_sha256": "a", "split": "pilot"}))
        paired = export_reports(evaluations, "egoschema")
        family = analyze_family(paired, [{"a": "U-captions", "b": "question-only", "metric": "accuracy"}], "cluster", 50)
        self.assertEqual(len(family["comparisons"][0]["units"]), 2)
        summary = report.summarize("U-captions", evaluations[1][1],
                                   json.loads((self.root / "qa.jsonl.report.json").read_text()), 50)
        self.assertEqual(summary["mean_captions_per_video"], 3)
        self.assertEqual(sum(t["videos"] for t in summary["by_caption_count"]), 2)
        self.assertIn("| U-captions | captions | 2/2 |", report.markdown([summary]))

    def test_skipped_video_stays_in_the_denominator(self):
        self.make_captions()
        rows = [json.loads(x) for x in (self.root / "c.jsonl").read_text().splitlines()]
        for r in rows:
            if r["video_id"] == "v2":
                r.update(output="cut", hit_token_limit=True, error="hit_token_limit", max_new_tokens=64)
        (self.root / "c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual([r["id"] for r in self.build("captions", "qa.jsonl", *self.caption_args())], ["v1"])
        scored = score_qa(self.answer("qa.jsonl"), {"v1": 1, "v2": 1}, 5)
        self.assertEqual((scored["correct"], scored["expected"], scored["complete"]), (1, 2, False))
        summary = report.summarize("c", scored, json.loads((self.root / "qa.jsonl.report.json").read_text()), 50)
        self.assertEqual((summary["videos_without_captions"], summary["skipped_questions"]), (1, 1))
        self.assertEqual(summary["accuracy"], 0.5)

    def test_builders_refuse_wrong_sources_and_overwrites(self):
        self.make_captions()
        good = self.caption_args()
        for argv in (good[:-1] + ("224",), good[:5] + ("org/other",) + good[6:], ()):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                self.build("captions", "bad.jsonl", *argv)
            self.assertFalse((self.root / "bad.jsonl").exists())
        with self.assertRaises(ValueError):
            self.build("none", "bad.jsonl", *good)
        self.build("captions", "qa.jsonl", *good)
        with self.assertRaises(FileExistsError):
            self.build("captions", "qa.jsonl", *good)
        with self.assertRaisesRegex(ValueError, "no-audio"):
            self.cli(bm.main, "--frame-inputs", self.frames, "--word-budget", "vad", "--cache-dir", self.root,
                     "--output", self.root / "m2.jsonl")

    def test_interrupted_caption_file_is_refused(self):
        self.make_captions()
        with (self.root / "c.jsonl").open("a") as handle:
            handle.write('{"id": "tru')
        with self.assertRaises(json.JSONDecodeError):
            self.build("captions", "qa.jsonl", *self.caption_args())

    def test_dry_run_reads_text_rows_without_a_model(self):
        self.build("none", "none.jsonl")
        with mock.patch.object(run_qa_vlm, "load_model", side_effect=AssertionError("loaded weights")):
            text = self.cli(run_qa_vlm.main, "--input", self.root / "none.jsonl", "--output", self.root / "p.jsonl",
                            "--dry-run")
        self.assertIn('"frames": 0', text)
        self.assertFalse((self.root / "p.jsonl").exists())

    def test_one_evidence_type_per_file(self):
        mixed = self.root / "mixed.jsonl"
        none = self.build("none", "none.jsonl")
        mixed.write_text(json.dumps(self.rows[0]) + "\n" + json.dumps(none[1]) + "\n")
        with self.assertRaisesRegex(ValueError, "one evidence type"):
            self.cli(run_qa_vlm.main, "--input", mixed, "--output", self.root / "p.jsonl", "--dry-run")


class ConfigTest(unittest.TestCase):
    def test_plan_and_family_agree_and_match_frame_qa(self):
        load = lambda name: json.loads((ROOT / "configs" / name).read_text())  # noqa: E731
        plan, family, frozen = (load(n) for n in ("egoschema_caption_qa_plan.json",
                                                  "egoschema_caption_qa_comparisons.json", "egoschema_qa_frozen.json"))
        self.assertEqual(set(family["conditions"]), {"U", *plan["conditions"]})
        self.assertLessEqual({c[k] for c in family["comparisons"] for k in "ab"}, set(family["conditions"]))
        self.assertEqual(plan["captions"]["max_side"], frozen["max_side"])
        self.assertEqual(plan["qa"]["answering_model_revision"], frozen["model_revision"])


if __name__ == "__main__":
    unittest.main()
