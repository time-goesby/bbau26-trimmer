"""Targeted regression tests for bugs #1-#8 and low-severity fixes.

Run with either:
    python -m unittest discover -s tests -v
    pytest -v
"""
from __future__ import annotations

import argparse
import importlib
import os
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["SKIP_MODEL_LOAD"] = "1"

import find_samples
import media_utils
import speakers_cli
import trimmer


def _patch_trimmer_dirs(tmp_root: Path):
    """Redirects all trimmer directories into an isolated TemporaryDirectory."""
    seg = tmp_root / "segments"
    dirs = {
        "CHUNK_DIR": seg,
        "CORRUPT_DIR": seg / "corrupt",
        "MUTE_DIR": seg / "mute",
        "TRIM_DIR": seg / "trim",
        "AD_TRIM_DIR": seg / "ad_trim",
        "ACTOR_TRIM_DIR": seg / "actor_trim",
        "BURNED_DIR": tmp_root / "burned",
        "MERGED_DIR": tmp_root / "bb",
        "MERGED_PLAIN_MANIFEST": tmp_root / "bb" / ".merged_plain_chunks.json",
    }
    for key, path in dirs.items():
        if key != "MERGED_PLAIN_MANIFEST":
            path.mkdir(parents=True, exist_ok=True)
    return mock.patch.multiple(trimmer, **dirs)


def _ffmpeg_av_get_token(text: str, terms: str) -> str:
    """Minimal replica of FFmpeg libavutil/avstring.c av_get_token() for filter escaping tests."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n and text[i] not in terms:
        ch = text[i]
        if ch == "\\" and (i + 1) < n:
            i += 1
            out.append(text[i])
            i += 1
        elif ch == "'":
            i += 1
            while i < n and text[i] != "'":
                out.append(text[i])
                i += 1
            if i < n:
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class _DummyWhisperModel:
    def __init__(self, segments=None):
        self._segments = list(segments or [])

    def transcribe(self, *_args, **_kwargs):
        return iter(self._segments), None


class _DummyWord:
    def __init__(self, start: float, end: float, word: str):
        self.start = start
        self.end = end
        self.word = word


class _DummySegment:
    def __init__(self, start: float, end: float, text: str, words=None):
        self.start = start
        self.end = end
        self.text = text
        self.words = words or [_DummyWord(start, end, text)]


class TestBug1UntranscribedAdOnEmptyTranscript(unittest.TestCase):
    def setUp(self):
        trimmer.processed_chunks.clear()
        trimmer.in_progress_chunks.clear()
        trimmer.chunk_retries.clear()
        trimmer.pipeline_flags = trimmer.PipelineFlags(no_mute=False)

    def test_empty_transcript_with_loud_promo_runs_ad_gap_detection(self):
        """Bug #1: 20s loud promo + 40s mute with 0 Whisper cues must NOT be kept as live muted housemates."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with _patch_trimmer_dirs(root):
                chunk = trimmer.CHUNK_DIR / "chunk_20261101_194400.mp4"
                chunk.write_bytes(b"fake-mp4")

                loud_metrics = {
                    "silences": [(20.0, 60.0, 40.0)],
                    "all_silences": [(20.0, 60.0, 40.0)],
                    "rms_p90_db": -18.0,
                    "active_sec": 20,
                    "rms_windows": 60,
                    "rms_sec_db": [-18.0] * 20 + [-65.0] * 40,
                    "audio_16k": np.ones(16000 * 60, dtype=np.float32) * 0.1,
                }

                with (
                    mock.patch.object(trimmer, "model", _DummyWhisperModel([])),
                    mock.patch.object(trimmer, "_validate_chunk_for_transcription", return_value=60.0),
                    mock.patch.object(trimmer, "analyze_chunk_audio", return_value=loud_metrics),
                    mock.patch.object(
                        trimmer,
                        "detect_untranscribed_ad_gaps",
                        return_value=([(0.0, 20.0, 20.0)], [{"start": 2.0, "end": 18.0, "text": "24 7 on 10"}]),
                    ) as mock_gap,
                    mock.patch.object(
                        trimmer,
                        "expand_ad_intervals_over_black_frames",
                        side_effect=lambda _p, intervals, *_a, **_kw: intervals,
                    ),
                    # Filler templates exist and match the 40s fishcam tail -> whole chunk should archive to ad_trim/
                    mock.patch.object(
                        trimmer,
                        "detect_filler_cam_intervals",
                        return_value=([(20.0, 60.0, 40.0)], True),
                    ),
                ):
                    trimmer.process_chunk(chunk)

                mock_gap.assert_called_once()
                self.assertFalse(chunk.exists(), "Untranscribed promo leaked into segments/")
                self.assertTrue((trimmer.AD_TRIM_DIR / chunk.name).exists())


class TestBug2KeepActorBypassMutedHousemates(unittest.TestCase):
    def setUp(self):
        trimmer.processed_chunks.clear()
        trimmer.in_progress_chunks.clear()
        trimmer.chunk_retries.clear()

    def test_keep_actor_without_no_mute_archives_empty_muted_chunk(self):
        """Bug #2: --keep-actor must archive empty/muted chunks even when filler_cams/ templates exist."""
        trimmer.pipeline_flags = trimmer.PipelineFlags(
            no_mute=False,
            identify_speakers=True,
            keep_actors=("Tahlia",),
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with _patch_trimmer_dirs(root):
                chunk = trimmer.CHUNK_DIR / "chunk_20261101_194500.mp4"
                chunk.write_bytes(b"fake-mp4")

                silent_metrics = {
                    "silences": [(0.0, 60.0, 60.0)],
                    "all_silences": [(0.0, 60.0, 60.0)],
                    "rms_p90_db": -65.0,
                    "active_sec": 0,
                    "rms_windows": 60,
                    "rms_sec_db": [-65.0] * 60,
                    "audio_16k": np.zeros(16000 * 60, dtype=np.float32),
                }

                with (
                    mock.patch.object(trimmer, "model", _DummyWhisperModel([])),
                    mock.patch.object(trimmer, "_validate_chunk_for_transcription", return_value=60.0),
                    mock.patch.object(trimmer, "analyze_chunk_audio", return_value=silent_metrics),
                    mock.patch.object(trimmer, "detect_filler_cam_intervals", return_value=([], True)),
                ):
                    trimmer.process_chunk(chunk)

                self.assertFalse(chunk.exists(), "Muted chunk leaked into --keep-actor highlight reel")
                self.assertTrue((trimmer.MUTE_DIR / chunk.name).exists())


class TestBug3BurnerWorkerImmediateMerge(unittest.TestCase):
    def setUp(self):
        trimmer.shutdown_event.clear()
        trimmer.producers_done_event.set()
        trimmer.processed_chunks.clear()
        trimmer.in_progress_chunks.clear()
        trimmer.merged_plain_chunks.clear()
        with trimmer.burn_queue_lock:
            trimmer.queued_burns.clear()
            trimmer.burn_retries.clear()
        while not trimmer.burn_queue.empty():
            try:
                trimmer.burn_queue.get_nowait()
                trimmer.burn_queue.task_done()
            except queue.Empty:
                break

    def tearDown(self):
        trimmer.shutdown_event.clear()
        trimmer.producers_done_event.clear()

    def test_burner_worker_clears_queued_burns_before_immediate_merge(self):
        """Bug #3: Chunk N completing a burn must NOT block its own batch merge."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with _patch_trimmer_dirs(root):
                mp4_1 = trimmer.BURNED_DIR / "chunk_20261101_194000.mp4"
                mp4_1.write_bytes(b"burned-1")

                mp4_2 = trimmer.CHUNK_DIR / "chunk_20261101_194100.mp4"
                srt_2 = trimmer.CHUNK_DIR / "chunk_20261101_194100.srt"
                mp4_2.write_bytes(b"plain-2")
                srt_2.write_text("1\n00:00:00,000 --> 00:00:02,000\nhi\n", encoding="utf-8")

                trimmer.pipeline_flags = trimmer.PipelineFlags(burn=True, merge_batch_size=2)
                seen_queued: list[set[str]] = []
                merge_called = threading.Event()

                def _fake_burn(_in_mp4, _in_srt, out_mp4):
                    out_mp4.write_bytes(b"burned-2")
                    return True

                def _fake_merge(**_kwargs):
                    with trimmer.burn_queue_lock:
                        seen_queued.append(set(trimmer.queued_burns))
                    merge_called.set()
                    trimmer.shutdown_event.set()
                    return trimmer.MERGED_DIR / "burned_batch2.mp4"

                with (
                    mock.patch.object(trimmer, "burn_chunk", side_effect=_fake_burn),
                    mock.patch.object(trimmer, "merge_chunk_batch", side_effect=_fake_merge),
                ):
                    trimmer.enqueue_burn(mp4_2, srt_2)
                    t = threading.Thread(target=trimmer.burner_worker, daemon=True)
                    t.start()
                    self.assertTrue(merge_called.wait(timeout=5.0), "Immediate merge was not called")
                    t.join(timeout=5.0)

                self.assertEqual(seen_queued[0], set(), "mp4_2 was still in queued_burns during merge")


class TestBug4BatEscapingInFindSamples(unittest.TestCase):
    def test_sanitize_bat_arg_handles_newlines_percent_and_metachars(self):
        """Bug #4: Transcript text with %, !, newlines, quotes, and cmd operators is safely flattened."""
        payload = '100% sure!\r\nNext line & calc.exe "boom" | <in> ^x\\'
        safe = find_samples._sanitize_bat_arg(payload, strip_metachars=True, max_len=120)
        self.assertNotIn("\n", safe)
        self.assertNotIn("\r", safe)
        self.assertNotIn('"', safe)
        for bad in ("&", "|", "<", ">", "^", "!"):
            self.assertNotIn(bad, safe)
        self.assertFalse(safe.endswith("\\"))
        self.assertIn("100%%", safe)

    def test_sanitize_bat_arg_truncates_before_percent_doubling(self):
        """Bug #4: Truncating at max_len must never split a %% escape in half."""
        payload = "a" * 119 + "%"
        safe = find_samples._sanitize_bat_arg(payload, strip_metachars=True, max_len=120)
        self.assertTrue(safe.endswith("%%"))

    def test_sanitize_bat_rem_neutralizes_line_continuation_and_percent(self):
        """Bug #4: rem comments cannot span multiple lines via newline or trailing ^."""
        safe = find_samples._sanitize_bat_rem("Alice\ncalc.exe %OS% ^")
        self.assertNotIn("\n", safe)
        self.assertIn("%%OS%%", safe)
        self.assertFalse(safe.endswith("^"))


class TestBug5ThreeCueSplitAdPhrases(unittest.TestCase):
    def test_three_cue_split_ad_phrase_captures_opening_cue(self):
        """Bug #5: ['Watch it live', 'stream 24', '7 on 10!'] must match all 3 cues without leaking Cue 0."""
        transcripts = [
            {"start": 1.0, "end": 2.4, "text": "Watch it live"},
            {"start": 2.5, "end": 4.0, "text": "stream 24"},
            {"start": 4.1, "end": 5.5, "text": "7 on 10!"},
        ]
        ad_idxs = trimmer._find_ad_cue_indices(transcripts)
        self.assertEqual(ad_idxs, {0, 1, 2})
        self.assertTrue(trimmer.is_ad_transcript(transcripts, ad_indices=ad_idxs))

    def test_short_leadin_absorbs_opener_but_not_unrelated_dialogue(self):
        """Bug #5: 'Watch it' right before an ad is absorbed; 'Hey watch it mate' is NOT."""
        promo = [
            {"start": 5.0, "end": 6.0, "text": "Watch it"},
            {"start": 6.2, "end": 9.0, "text": "livestream 24 7 on 10"},
        ]
        self.assertEqual(trimmer._find_ad_cue_indices(promo), {0, 1})

        chat_then_promo = [
            {"start": 4.0, "end": 5.5, "text": "Hey watch it mate"},
            {"start": 6.2, "end": 9.0, "text": "livestream 24 7 on 10"},
        ]
        self.assertEqual(trimmer._find_ad_cue_indices(chat_then_promo), {1})


class TestBug6NoMuteSub10sFillerAndSilence(unittest.TestCase):
    def setUp(self):
        trimmer.processed_chunks.clear()
        trimmer.in_progress_chunks.clear()
        trimmer.chunk_retries.clear()

    def test_no_mute_cuts_sub_10s_filler_cam_and_short_mute(self):
        """Bug #6: --no-mute must cut <10s filler cams and 4-10s digital mutes inside chunks with speech."""
        trimmer.pipeline_flags = trimmer.PipelineFlags(no_mute=True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with _patch_trimmer_dirs(root):
                chunk = trimmer.CHUNK_DIR / "chunk_20261101_194600.mp4"
                chunk.write_bytes(b"orig-mp4")

                segs = [
                    _DummySegment(1.0, 14.0, "Housemates talking before cutaway."),
                    _DummySegment(25.0, 35.0, "Middle chat."),
                    _DummySegment(46.0, 58.0, "Housemates talking after short mute."),
                ]
                metrics = {
                    "silences": [],  # Neither cutaway nor short mute reaches 10s
                    "all_silences": [(38.0, 44.0, 6.0)],
                    "rms_p90_db": -24.0,
                    "active_sec": 48,
                    "rms_windows": 60,
                    "rms_sec_db": [-24.0] * 60,
                    "audio_16k": np.ones(16000 * 60, dtype=np.float32) * 0.05,
                }
                captured_kept: list[list[tuple[float, float]]] = []

                def _fake_trim(_src, out_mp4, kept_segments):
                    captured_kept.append(list(kept_segments))
                    out_mp4.write_bytes(b"trimmed-mp4")
                    return True

                with (
                    mock.patch.object(trimmer, "model", _DummyWhisperModel(segs)),
                    mock.patch.object(trimmer, "_validate_chunk_for_transcription", return_value=60.0),
                    mock.patch.object(trimmer, "analyze_chunk_audio", return_value=metrics),
                    mock.patch.object(trimmer, "detect_untranscribed_ad_gaps", return_value=([], [])),
                    mock.patch.object(
                        trimmer,
                        "detect_filler_cam_intervals",
                        return_value=([(16.0, 22.0, 6.0)], True),
                    ),
                    mock.patch.object(trimmer, "build_trimmed_sound_clip", side_effect=_fake_trim),
                ):
                    trimmer.process_chunk(chunk)

                self.assertEqual(len(captured_kept), 1)
                self.assertEqual(captured_kept[0], [(0.0, 16.0), (22.0, 38.0), (44.0, 60.0)])


class TestBug7FfmpegFilterPathApostrophe(unittest.TestCase):
    def test_escape_ffmpeg_filter_path_roundtrips_through_two_level_ffmpeg_parser(self):
        """Bug #7: Escaped path inside subtitles='...' must decode back to exact POSIX path with apostrophes."""
        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "O'Brien's Clips"
            nested.mkdir(parents=True, exist_ok=True)
            srt = nested / "chunk_01.srt"
            srt.write_text("", encoding="utf-8")

            expected_posix = srt.resolve().as_posix()
            escaped = media_utils.escape_ffmpeg_filter_path(srt)
            filter_arg = f"'{escaped}'"

            # Level 1 (filtergraph parser) -> Level 2 (subtitles option parser)
            level1 = _ffmpeg_av_get_token(filter_arg, "[],;")
            level2 = _ffmpeg_av_get_token(level1, ":")
            self.assertEqual(level2, expected_posix)


class TestBug8LazyRuntimeDirectoryCreation(unittest.TestCase):
    def test_import_does_not_create_or_fail_on_missing_base_dir(self):
        """Bug #8: Importing trimmer with a non-existent BBAU_BASE_DIR must neither crash nor create folders."""
        with tempfile.TemporaryDirectory() as td:
            missing_base = Path(td) / "nonexistent_parent" / "bbau_root"
            self.assertFalse(missing_base.parent.exists())
            with mock.patch.dict(os.environ, {"BBAU_BASE_DIR": str(missing_base)}, clear=False):
                importlib.reload(media_utils)
                importlib.reload(trimmer)
                self.assertFalse(missing_base.exists(), "Import created BBAU_BASE_DIR prematurely")

                media_utils.ensure_runtime_dirs()
                for folder in (
                    media_utils.CHUNK_DIR,
                    media_utils.MUTE_DIR,
                    media_utils.TRIM_DIR,
                    media_utils.BURNED_DIR,
                    media_utils.AD_TRIM_DIR,
                    media_utils.ACTOR_TRIM_DIR,
                    media_utils.MERGED_DIR,
                ):
                    self.assertTrue(folder.is_dir())

        # Restore default paths for any subsequent tests
        importlib.reload(media_utils)
        importlib.reload(trimmer)


class TestLowSeverityFixes(unittest.TestCase):
    def test_speakers_cli_audit_last_zero_returns_empty(self):
        """Low #1: --last 0 must not slice [-0:] (which returns all files)."""
        with tempfile.TemporaryDirectory() as td:
            seg = Path(td)
            (seg / "chunk_20261101_194000.json").write_text('{"transcripts": []}', encoding="utf-8")
            with mock.patch.object(speakers_cli, "CHUNK_DIR", seg):
                ns = argparse.Namespace(last=0)
                self.assertEqual(speakers_cli.cmd_audit(ns), 0)

    def test_should_trim_mute_intervals_matches_10s_and_30s_rules(self):
        """Low #3: Rule A (>=15s single) and Rule B (>=30s sum of >=10s gaps)."""
        self.assertFalse(trimmer.should_trim_mute_intervals([(0.0, 14.9, 14.9)])[0])
        self.assertTrue(trimmer.should_trim_mute_intervals([(0.0, 15.0, 15.0)])[0])
        self.assertFalse(trimmer.should_trim_mute_intervals([(0.0, 9.0, 9.0), (15.0, 24.0, 9.0), (30.0, 39.0, 9.0)])[0])
        self.assertTrue(trimmer.should_trim_mute_intervals([(0.0, 10.0, 10.0), (20.0, 30.0, 10.0), (40.0, 50.0, 10.0)])[0])


if __name__ == "__main__":
    unittest.main()