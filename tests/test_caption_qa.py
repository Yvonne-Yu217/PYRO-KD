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
from scripts import export_qa_paired_metrics
from scripts import report_caption_qa as report
from scripts import run_ad_vlm, run_qa_vlm
from scripts.analyze_family import analyze_family
from scripts.export_qa_paired_metrics import export_reports
from src.evaluation.qa import score_qa
from src.evaluation.qa_binding import load_binding, provenance_path
from src.generation.provenance import digest
from src.generation.qa import build_qa_prompt, evidence_of

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ["One", "Two", "Three", "Four", "Five"]


def signed(record):
    """A provenance sidecar whose fingerprint matches its content."""
    return {**record, "run_fingerprint": digest({k: v for k, v in record.items()
                                                  if k not in ("source_commit", "source_dirty")})}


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
        bundles, statuses = bq.build_bundles(list(reversed(self.moments)), rows, 128)
        self.assertEqual([c["text"] for c in bundles["v1"]], ["At 2.0", "At 6.0", "At 10.0"])
        self.assertEqual(statuses["v1"], {"used": 3})

    def test_unfinished_captions_stop_the_build(self):
        rows = [caption_row(m) for m in self.moments]
        with self.assertRaisesRegex(ValueError, "missing or retryable"):
            bq.build_bundles(self.moments, rows[:-1], 128)
        rows[-1] = caption_row(self.moments[-1], "", error="generate: OutOfMemoryError()")
        with self.assertRaisesRegex(ValueError, "missing or retryable"):
            bq.build_bundles(self.moments, rows, 128)

    def test_failed_captions_are_dropped_or_truncated_but_never_shown_whole(self):
        long = " ".join(["word"] * 20)
        rows = [caption_row(m) for m in self.moments]
        rows[0] = caption_row(self.moments[0], long, word_limit_exceeded=True, error=" word_limit_exceeded: 20 > 15")
        rows[1] = caption_row(self.moments[1], "cut off", hit_token_limit=True, error="hit_token_limit")
        rows[2] = caption_row(self.moments[2], "  ")
        bundles, statuses = bq.build_bundles(self.moments, rows, 128)
        self.assertEqual(bundles["v1"], [])
        self.assertEqual(statuses["v1"], {"word_limit_exceeded": 1, "hit_token_limit": 1, "empty_output": 1})
        bundles, statuses = bq.build_bundles(self.moments, rows, 128, "truncate")
        self.assertEqual([len(c["text"].split()) for c in bundles["v1"]], [15])
        self.assertEqual(statuses["v1"]["used_truncated"], 1)

    def test_caption_cut_off_under_a_smaller_cap_is_unfinished(self):
        rows = [caption_row(m) for m in self.moments]
        cut = {"hit_token_limit": True, "error": "hit_token_limit"}
        rows[0] = caption_row(self.moments[0], "A man", **cut)
        rows[0]["max_new_tokens"] = 4
        with self.assertRaisesRegex(ValueError, "--max-new-tokens 128"):
            bq.build_bundles(self.moments, rows, 128)
        retried = rows + [caption_row(self.moments[0], "A man walks.")]
        self.assertEqual(len(bq.build_bundles(self.moments, retried, 128)[0]["v1"]), 3)
        still_cut = rows + [caption_row(self.moments[0], "A man", **cut)]  # now at the planned cap: settled, dropped
        self.assertEqual(bq.build_bundles(self.moments, still_cut, 128)[1]["v1"]["hit_token_limit"], 1)

    def test_unknown_duplicate_and_mismatched_captions_rejected(self):
        rows = [caption_row(m) for m in self.moments]
        for bad in (rows + [caption_row({**self.moments[0], "id": "other"})], rows + [rows[0]],
                    [{**rows[0], "time": 3.0}] + rows[1:]):
            with self.assertRaises(ValueError):
                bq.build_bundles(self.moments, bad, 128)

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
        prov = signed({"input_sha256": "s", "settings": settings})
        rows = [{"run_fingerprint": prov["run_fingerprint"]}]
        bq.check_caption_run("s", rows, prov, "m", 768, 2.0)
        for key, value in (("prior", "P1"), ("audio_context", "timeline"), ("max_side", 224), ("temperature", 0.7)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "settings differ"):
                other = signed({"input_sha256": "s", "settings": {**settings, key: value}})
                bq.check_caption_run("s", [{"run_fingerprint": other["run_fingerprint"]}], other, "m", 768, 2.0)
        with self.assertRaisesRegex(ValueError, "run fingerprint"):  # edited sidecar
            bq.check_caption_run("s", rows, {**prov, "input_sha256": "other"}, "m", 768, 2.0)
        swapped = [{**moments[0], "frames": moments[1]["frames"]}, moments[1]]
        with self.assertRaisesRegex(ValueError, "frame-QA frames"):
            bq.check_moments(swapped, "m", sidecar, videos, "f")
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
                     self.root / "c.jsonl", "--audio-context", "none", "--max-new-tokens", "128")

    def build(self, evidence, name, *extra):
        self.cli(bq.main, "--evidence", evidence, "--frame-inputs", self.frames, "--output", self.root / name, *extra)
        return [json.loads(x) for x in (self.root / name).read_text().splitlines()]

    def caption_args(self):
        if not (self.root / "pred-frames.jsonl").exists():
            self.answer("frames.jsonl")
        return ("--frame-predictions", self.root / "pred-frames.jsonl", "--expected-max-new-tokens", "128",
                "--moments", self.root / "m.jsonl", "--captions", self.root / "c.jsonl", "--expected-model", "org/vlm",
                "--expected-max-side", "768")

    def answer(self, source, reply="B"):
        out = self.root / f"pred-{source}"
        with self.model(run_qa_vlm, reply):
            self.cli(run_qa_vlm.main, "--model", "org/vlm", "--input", self.root / source, "--output", out)
        return [json.loads(x) for x in out.read_text().splitlines()]

    def binding(self, source):
        return load_binding(self.root / f"{source}.report.json", self.root / f"pred-{source}")

    def evaluate(self, source):
        """Like the evaluators: score the file's current rows and record its hash."""
        raw = (self.root / f"pred-{source}").read_bytes()
        return {**score_qa([json.loads(x) for x in raw.splitlines()], {"v1": 1, "v2": 1}, 5), "config_sha256": "c",
                "answers_sha256": "a", "split": "pilot", "input_sha256": hashlib.sha256(raw).hexdigest()}

    def test_whole_chain_sends_no_images_and_scores_against_frame_qa(self):
        self.make_captions()
        self.assertEqual(len(self.seen[0][0][0]), 4)  # captioning does see the four frames
        rows = self.build("captions", "qa.jsonl", *self.caption_args())
        self.assertEqual([r["id"] for r in rows], ["v1", "v2"])
        self.assertEqual((rows[0]["num_captions"], rows[0]["caption_words"]), (3, 9))
        self.build("none", "none.jsonl")
        self.assertEqual([len(call[0][0]) for call in self.seen[-2:]], [12, 12])  # frame QA, run by caption_args
        self.seen.clear()
        caption_preds = self.answer("qa.jsonl")
        none_preds = self.answer("none.jsonl", "A")
        self.assertEqual([call[0] for call in self.seen], [[[]]] * 4)
        frame_preds = [json.loads(x) for x in (self.root / "pred-frames.jsonl").read_text().splitlines()]
        self.assertIn('[2.000] "A man walks."', caption_preds[0]["prompt"])
        self.assertEqual(caption_preds[0]["evidence"], "captions")
        self.assertEqual(caption_preds[0]["caption_source"]["captions_sha256"],
                         hashlib.sha256((self.root / "c.jsonl").read_bytes()).hexdigest())
        self.assertFalse({"evidence", "num_captions", "caption_words", "caption_source"} & set(frame_preds[0]))
        self.assertEqual(len({p[0]["run_fingerprint"] for p in (caption_preds, none_preds, frame_preds)}), 3)

        evaluations = []
        for name, source in (("U", "frames.jsonl"), ("U-captions", "qa.jsonl"), ("question-only", "none.jsonl")):
            evaluations.append((name, self.evaluate(source)))
        self.assertNotIn("evidence", evaluations[0][1])
        bindings = {"U-captions": self.binding("qa.jsonl"), "question-only": self.binding("none.jsonl")}
        paired = export_reports(evaluations, "egoschema", bindings)
        family = analyze_family(paired, [{"a": "U-captions", "b": "question-only", "metric": "accuracy"}], "cluster", 50)
        self.assertEqual(len(family["comparisons"][0]["units"]), 2)
        summary = report.summarize("U-captions", evaluations[1][1], *bindings["U-captions"], 50)
        self.assertEqual(summary["mean_captions_per_video"], 3)
        self.assertEqual(sum(t["videos"] for t in summary["by_caption_count"]), 2)
        self.assertIn("| U-captions | captions | 2/2 |", report.markdown([summary]))

    def test_skipped_video_stays_in_the_denominator(self):
        self.make_captions()
        rows = [json.loads(x) for x in (self.root / "c.jsonl").read_text().splitlines()]
        for r in rows:
            if r["video_id"] == "v2":
                r.update(output="cut", hit_token_limit=True, error="hit_token_limit", max_new_tokens=128)
        (self.root / "c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual([r["id"] for r in self.build("captions", "qa.jsonl", *self.caption_args())], ["v1"])
        self.answer("qa.jsonl")
        scored = self.evaluate("qa.jsonl")
        self.assertEqual((scored["correct"], scored["expected"], scored["complete"]), (1, 2, False))
        summary = report.summarize("U-captions", scored, *self.binding("qa.jsonl"), 50)
        self.assertEqual((summary["videos_without_captions"], summary["skipped_questions"]), (1, 1))
        self.assertEqual(summary["accuracy"], 0.5)

    def test_replaced_frame_pixels_are_refused(self):
        self.answer("frames.jsonl")  # frame QA reads the original pixels
        Image.new("RGB", (8, 8), "red").save(self.root / "f.jpg")  # same path, so the same frame-QA input file
        self.make_captions()
        with self.assertRaisesRegex(ValueError, "same pixels"):
            self.build("captions", "qa.jsonl", *self.caption_args())
        self.assertFalse((self.root / "qa.jsonl").exists())

    def test_frame_provenance_must_be_this_frame_run_at_this_size(self):
        self.make_captions()
        args = self.caption_args()
        good = json.loads(provenance_path(args[1]).read_text())
        good.pop("run_fingerprint")
        path = self.root / "other.jsonl"
        path.write_text("{}\n")
        for change, message in (({"input_sha256": "x"}, "not from a run"),
                                ({"settings": {**good["settings"], "max_side": 224}}, "frame size"),
                                ({"frame_sha256": {}}, "same pixels"),
                                ({"frame_sha256": {k: {"unreadable": "OSError"} for k in good["frame_sha256"]}},
                                 "same pixels")):
            provenance_path(path).write_text(json.dumps(signed({**good, **change})))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                self.build("captions", "bad.jsonl", args[0], path, *args[2:])

    def test_reports_from_another_condition_are_refused(self):
        self.make_captions()
        self.build("captions", "qa.jsonl", *self.caption_args())
        self.build("none", "none.jsonl")
        self.answer("qa.jsonl")
        self.answer("none.jsonl", "A")
        captions, none = self.evaluate("qa.jsonl"), self.evaluate("none.jsonl")
        cap_bind, none_bind = self.binding("qa.jsonl"), self.binding("none.jsonl")
        report.summarize("U-captions", captions, *cap_bind, 50)
        # The reviewer's case: question-only scores (0/2) with the caption input report (2/2).
        cases = [("U-captions", none, *cap_bind), ("U-captions", none, cap_bind[0], *none_bind[1:]),
                 ("question-only", captions, *none_bind), ("V_local-captions", captions, *cap_bind),
                 ("U-captions", captions, cap_bind[0], {**cap_bind[1], "input_sha256": "edited"}, cap_bind[2]),
                 ("U-captions", {**captions, "evidence": "frames"}, *cap_bind)]
        for case in cases:
            with self.subTest(case=case[0]), self.assertRaises(ValueError):
                report.summarize(*case, 50)
        frames = self.evaluate("frames.jsonl")
        pair = [("U", frames), ("U-captions", captions)]
        export_reports(pair, "egoschema", {"U-captions": cap_bind})
        for reports, bindings in ((pair, {}), (pair, {"U-captions": none_bind}),
                                  ([("U", frames), ("U-captions", none)], {"U-captions": cap_bind}),
                                  ([("U", {**frames, "run_fingerprint": "another run"}), ("U-captions", captions)],
                                   {"U-captions": cap_bind}),
                                  (pair, {"U-captions": cap_bind, "question-only": none_bind})):
            with self.assertRaises(ValueError):
                export_reports(reports, "egoschema", bindings)

    def test_same_condition_from_another_run_is_refused(self):
        # Same name, evidence and question count: only the hash chain can tell these apart.
        self.make_captions()
        self.build("captions", "qa.jsonl", *self.caption_args())
        self.answer("qa.jsonl")
        captions = self.evaluate("qa.jsonl")
        inputs, provenance, current = self.binding("qa.jsonl")
        body = {k: v for k, v in provenance.items() if k != "run_fingerprint"}
        other = signed({**body, "input_sha256": "rebuilt QA inputs"})
        with self.assertRaisesRegex(ValueError, "not made from these QA inputs"):
            report.summarize("U-captions", {**captions, "run_fingerprint": other["run_fingerprint"]}, inputs, other,
                             current, 50)
        with self.assertRaisesRegex(ValueError, "does not score these predictions"):
            report.summarize("U-captions", {**captions, "run_fingerprint": "another answering run"}, inputs, provenance,
                             current, 50)

    def test_score_from_before_a_retry_is_refused(self):
        # The reviewer's case: one transient failure scored 1/2, then the same run resumed to 2/2.
        self.make_captions()
        self.build("captions", "qa.jsonl", *self.caption_args())
        out = self.root / "pred-qa.jsonl"
        calls = []

        def flaky(*a, **kw):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("transient")
            return ["B"], ["B"], [2]
        argv = ["x", "--model", "org/vlm", "--input", str(self.root / "qa.jsonl"), "--output", str(out)]
        with mock.patch.multiple(run_qa_vlm, load_model=lambda *a: (None, None, "fake"), generate_batch=flaky), \
                mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as first:
                run_qa_vlm.main()
            stale, stale_binding = self.evaluate("qa.jsonl"), self.binding("qa.jsonl")
            with self.assertRaises(SystemExit) as second:
                run_qa_vlm.main()
        self.assertEqual((first.exception.code, second.exception.code), (1, 0))
        fresh, binding = self.evaluate("qa.jsonl"), self.binding("qa.jsonl")
        self.assertEqual((stale["correct"], fresh["correct"]), (1, 2))
        self.assertEqual(stale["run_fingerprint"], fresh["run_fingerprint"])
        self.assertEqual(stale_binding[1], binding[1])  # the provenance alone cannot tell them apart
        frames = self.evaluate("frames.jsonl")
        with self.assertRaisesRegex(ValueError, "predictions changed"):
            report.summarize("U-captions", stale, *binding, 50)
        with self.assertRaisesRegex(ValueError, "predictions changed"):
            export_reports([("U", frames), ("U-captions", stale)], "egoschema", {"U-captions": binding})
        self.assertEqual(report.summarize("U-captions", fresh, *binding, 50)["correct"], 2)
        export_reports([("U", frames), ("U-captions", fresh)], "egoschema", {"U-captions": binding})
        # The frame baseline is pinned to its recorded predictions in the same way.
        with self.assertRaisesRegex(ValueError, "other frame predictions"):
            export_reports([("U", {**frames, "input_sha256": "before a retry"}), ("U-captions", fresh)], "egoschema",
                           {"U-captions": binding})

    def test_export_and_summary_cli_bind_the_prediction_file(self):
        self.make_captions()
        self.build("captions", "qa.jsonl", *self.caption_args())
        self.answer("qa.jsonl")
        for name, source in (("U", "frames.jsonl"), ("U-captions", "qa.jsonl")):
            (self.root / f"{name}.json").write_text(json.dumps(self.evaluate(source)))
        inputs, preds = self.root / "qa.jsonl.report.json", self.root / "pred-qa.jsonl"
        export = ("--dataset", "egoschema", "--report", "U", self.root / "U.json", "--report", "U-captions",
                  self.root / "U-captions.json", "--bind", "U-captions", inputs, preds)
        summary = ("--condition", "U-captions", self.root / "U-captions.json", inputs, preds)
        self.cli(export_qa_paired_metrics.main, *export, "--output", self.root / "paired.jsonl")
        self.cli(report.main, *summary, "--output", self.root / "summary")
        sidecar = json.loads((self.root / "paired.jsonl.provenance.json").read_text())
        self.assertEqual(sidecar["bindings"][0]["predictions_sha256"], hashlib.sha256(preds.read_bytes()).hexdigest())
        with preds.open("a") as handle:
            handle.write("\n")
        for main, argv, name in ((export_qa_paired_metrics.main, export, "p2"), (report.main, summary, "s2")):
            with self.assertRaisesRegex(ValueError, "predictions changed"):
                self.cli(main, *argv, "--output", self.root / name)

    def test_mixed_evidence_is_not_scored(self):
        self.make_captions()
        self.build("captions", "qa.jsonl", *self.caption_args())
        preds = self.answer("qa.jsonl")
        with self.assertRaisesRegex(ValueError, "mixed QA evidence"):
            score_qa([preds[0], {**preds[1], "evidence": "none"}], {"v1": 1, "v2": 1}, 5)

    def test_builders_refuse_wrong_sources_and_overwrites(self):
        self.make_captions()
        good = self.caption_args()
        for argv in (good[:-1] + ("224",), good[:9] + ("org/other",) + good[10:], ()):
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
