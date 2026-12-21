"""Unit tests for OverlapDetector and --cut-overlap integration in trimmer.py."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["SKIP_MODEL_LOAD"] = "1"

import overlap_detector
import trimmer


class _FakeOnnxInput:
    name = "input_values"


class _FakeOnnxSession:
    """Emits high overlap logits (class 4) only during specified [start, end] windows."""

    def __init__(self, overlap_spans: list[tuple[float, float]], n_frames: int = 500):
        self.overlap_spans = overlap_spans
        self.n_frames = n_frames

    def get_inputs(self):
        return [_FakeOnnxInput()]

    def run(self, _outputs, feed_dict):
        wav = feed_dict["input_values"][0, 0]
        win_start = float(wav[0]) * 100.0
        logits = np.zeros((1, self.n_frames, 7), dtype=np.float32)
        logits[:, :, 1] = 5.0  # default: single speaker
        for idx in range(self.n_frames):
            t = win_start + (idx + 0.5) * (10.0 / self.n_frames)
            if any(s <= t <= e for s, e in self.overlap_spans):
                logits[0, idx, 1] = 0.0
                logits[0, idx, 4] = 8.0  # speakers 1+2 overlapping
        return [logits]


class _DummyWord:
    def __init__(self, start: float, end: float, word: str):
        self.start = start
        self.end = end
        self.word = word


class _DummySegment:
    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.text = text
        self.words = [_DummyWord(start, end, text)]


class _DummyWhisperModel:
    def __init__(self, segments):
        self._segments = segments

    def transcribe(self, *_args, **_kwargs):
        return iter(self._segments), None


def _make_ramp_audio(total_dur: float, sr: int = 16000) -> np.ndarray:
    return (np.arange(int(total_dur * sr), dtype=np.float32) / float(sr)) / 100.0


class TestOverlapDetectionAndTrimming(unittest.TestCase):
    def setUp(self):
        trimmer.processed_chunks.clear()
        trimmer.in_progress_chunks.clear()
        trimmer.chunk_retries.clear()

    def test_detector_bridges_bursts_and_ignores_short_backchannels(self):
        audio = _make_ramp_audio(20.0)
        det = overlap_detector.OverlapDetector()
        det._session = _FakeOnnxSession([(2.0, 2.5), (10.0, 11.0), (12.0, 13.5)])
        det._input_name = "input_values"

        cuts = det.detect_overlaps(
            audio,
            total_dur=20.0,
            prob_threshold=0.55,
            min_overlap_sec=1.2,
            merge_gap_sec=2.0,
            pad_before=0.20,
            pad_after=0.25,
            min_solo_sec=4.0,
            max_chunk_ratio=0.25,
        )
        self.assertEqual(len(cuts), 1)
        s, e, _ = cuts[0]
        self.assertAlmostEqual(s, 9.8, delta=0.1)
        self.assertAlmostEqual(e, 13.75, delta=0.1)

    def test_chaos_ceiling_cuts_whole_60s_chunk(self):
        audio = _make_ramp_audio(60.0)
        det = overlap_detector.OverlapDetector()
        # 18s of overlap in a 60s chunk = 30% >= 25% chaos ceiling
        det._session = _FakeOnnxSession([(5.0, 11.0), (22.0, 28.0), (40.0, 46.0)])
        det._input_name = "input_values"

        cuts = det.detect_overlaps(
            audio,
            total_dur=60.0,
            prob_threshold=0.50,
            min_overlap_sec=0.6,
            max_chunk_ratio=0.25,
        )
        self.assertEqual(cuts, [(0.0, 60.0, 60.0)])

    def test_solo_island_filter_absorbs_sub_4s_gaps_and_edges(self):
        audio = _make_ramp_audio(30.0)
        det = overlap_detector.OverlapDetector()
        # 2.5s leading solo, 3.0s middle solo island, 2.5s trailing solo -> all < 4.0s
        det._session = _FakeOnnxSession([(2.5, 4.0), (7.0, 8.5), (26.0, 27.5)])
        det._input_name = "input_values"

        cuts = det.detect_overlaps(
            audio,
            total_dur=30.0,
            prob_threshold=0.50,
            min_overlap_sec=0.6,
            merge_gap_sec=1.0,
            pad_before=0.0,
            pad_after=0.0,
            min_solo_sec=4.0,
            max_chunk_ratio=0.0,
        )
        self.assertEqual(len(cuts), 2)
        self.assertEqual(cuts[0][0], 0.0)
        self.assertAlmostEqual(cuts[0][1], 8.5, delta=0.1)
        self.assertAlmostEqual(cuts[1][0], 26.0, delta=0.1)
        self.assertEqual(cuts[1][1], 30.0)

    def test_cue_boundary_snapping_expands_contaminated_cues_and_protects_clean_ones(self):
        audio = _make_ramp_audio(30.0)
        det = overlap_detector.OverlapDetector()
        det._session = _FakeOnnxSession([(10.0, 14.0)])
        det._input_name = "input_values"

        cues = [
            {"start": 1.0, "end": 9.95, "text": "Clean cue ending right before overlap."},
            {"start": 10.0, "end": 12.0, "text": "Contaminated start."},
            {"start": 12.2, "end": 15.0, "text": "Contaminated end."},
            {"start": 16.0, "end": 25.0, "text": "Clean cue after overlap."},
        ]
        cuts = det.detect_overlaps(
            audio,
            total_dur=30.0,
            prob_threshold=0.50,
            min_overlap_sec=0.6,
            merge_gap_sec=1.0,
            pad_before=0.25,  # would clip Cue 0 at 9.75 without snapping
            pad_after=0.20,
            cues=cues,
            min_solo_sec=4.0,
            max_chunk_ratio=0.0,
        )
        self.assertEqual(len(cuts), 1)
        s, e, _ = cuts[0]
        # Cue 0 (ending at 9.95) is protected; Cue 2 (ending at 15.0) is cleanly cut through its end
        self.assertGreaterEqual(s, 9.95)
        self.assertGreaterEqual(e, 15.0)
        self.assertLess(e, 16.0)

    def test_trimmer_cuts_overlap_intervals_and_remaps_subtitles(self):
        trimmer.pipeline_flags = trimmer.PipelineFlags(
            no_mute=False,
            cut_overlap=True,
            overlap_min_sec=0.6,
            overlap_gap=2.5,
            overlap_threshold=0.50,
            overlap_min_solo=4.0,
            overlap_max_chunk_ratio=0.25,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seg = root / "segments"
            dirs = {
                "CHUNK_DIR": seg,
                "CORRUPT_DIR": seg / "corrupt",
                "MUTE_DIR": seg / "mute",
                "TRIM_DIR": seg / "trim",
                "AD_TRIM_DIR": seg / "ad_trim",
                "ACTOR_TRIM_DIR": seg / "actor_trim",
                "BURNED_DIR": root / "burned",
                "MERGED_DIR": root / "bb",
            }
            for p in dirs.values():
                p.mkdir(parents=True, exist_ok=True)

            with mock.patch.multiple(trimmer, **dirs):
                chunk = trimmer.CHUNK_DIR / "chunk_20261101_201000.mp4"
                chunk.write_bytes(b"orig-mp4")

                segs = [
                    _DummySegment(1.0, 12.0, "Clean solo conversation before chaos."),
                    _DummySegment(18.0, 28.0, "Everyone talking at once."),
                    _DummySegment(35.0, 55.0, "Clean solo conversation after chaos."),
                ]
                metrics = {
                    "silences": [],
                    "all_silences": [],
                    "rms_p90_db": -24.0,
                    "active_sec": 50,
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
                        trimmer.overlap_detector,
                        "detect_overlaps",
                        return_value=[(17.0, 30.0, 13.0)],
                    ) as mock_ov,
                    mock.patch.object(trimmer, "build_trimmed_sound_clip", side_effect=_fake_trim),
                ):
                    trimmer.process_chunk(chunk)

                mock_ov.assert_called_once()
                _, kwargs = mock_ov.call_args
                self.assertEqual(kwargs["min_solo_sec"], 4.0)
                self.assertEqual(kwargs["max_chunk_ratio"], 0.25)
                self.assertEqual(len(kwargs["cues"]), 3)
                self.assertEqual(captured_kept, [[(0.0, 17.0), (30.0, 60.0)]])
                srt_text = (trimmer.CHUNK_DIR / f"{chunk.stem}.srt").read_text(encoding="utf-8")
                self.assertIn("Clean solo conversation before chaos.", srt_text)
                self.assertIn("Clean solo conversation after chaos.", srt_text)
                self.assertNotIn("Everyone talking at once.", srt_text)
                self.assertTrue((trimmer.TRIM_DIR / chunk.name).exists())


if __name__ == "__main__":
    unittest.main()