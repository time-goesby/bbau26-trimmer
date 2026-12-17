"""Core unit tests across media_utils, speaker_id, trimmer, stream_parser, and speakers_cli.

Run with either:
    python -m unittest discover -s tests -v
    pytest -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["SKIP_MODEL_LOAD"] = "1"

import media_utils
import speaker_id
import speakers_cli
import stream_parser
import trimmer


class TestCoreModules(unittest.TestCase):
    def test_srt_roundtrip_and_chapter_grouping(self):
        with tempfile.TemporaryDirectory() as td:
            srt = Path(td) / "chunk_20261101_194000.srt"
            srt.write_text(
                f"1\n{media_utils.format_srt_time(1.25)} --> {media_utils.format_srt_time(4.5)}\nHello world\n",
                encoding="utf-8",
            )
            self.assertEqual(media_utils.parse_srt_cues(srt), [(1.25, 4.5, "Hello world")])

            mp4 = Path(td) / "chunk_20261101_194000.mp4"
            slices = [
                media_utils.MediaSlice(mp4, 0.0, 10.0, label="Kitchen", section="Act 1"),
                media_utils.MediaSlice(mp4, 10.0, 5.0, label="Kitchen", section="Act 1"),
                media_utils.MediaSlice(mp4, 15.0, 8.0, label="Garden", section="Act 1"),
            ]
            spans = media_utils.group_chapter_spans(slices)
            self.assertEqual(spans, [(0, 15000, "Act 1 - Kitchen"), (15000, 23000, "Act 1 - Garden")])

    def test_remap_transcripts_to_kept_segments(self):
        base_dt = datetime(2026, 11, 1, 19, 40, 0)
        transcripts = [
            {"start": 2.0, "end": 5.0, "text": "Before cut", "speaker": "Pam"},
            {"start": 12.0, "end": 18.0, "text": "Inside cut", "speaker": "Kyrah"},
            {"start": 25.0, "end": 28.0, "text": "After cut", "speaker": "Ryan"},
        ]
        remapped, srt_lines = trimmer.remap_transcripts_to_kept_segments(
            transcripts, [(0.0, 10.0), (20.0, 60.0)], base_dt, total_dur=60.0
        )
        self.assertEqual([c["text"] for c in remapped], ["Before cut", "After cut"])
        self.assertIn("[Pam] Before cut", srt_lines[0])
        self.assertIn("[Ryan] After cut", srt_lines[1])

    def test_speaker_cut_and_keep_intervals(self):
        cues = [
            {"start": 2.0, "end": 5.0, "text": "A", "speaker_slug": "kyrah"},
            {"start": 5.5, "end": 6.5, "text": "Yeah", "speaker_slug": None},
            {"start": 7.0, "end": 10.0, "text": "B", "speaker_slug": "kyrah"},
            {"start": 11.0, "end": 15.0, "text": "Kept", "speaker_slug": "pam"},
            {"start": 16.0, "end": 19.0, "text": "C", "speaker_slug": "kyrah"},
        ]
        cuts, cut_idxs = speaker_id.find_cut_actor_intervals(cues, {"kyrah"}, total_dur=60.0)
        self.assertEqual(cut_idxs, {0, 2, 4})
        self.assertEqual(len(cuts), 2)
        self.assertLess(cuts[0][1], 11.0)
        self.assertGreater(cuts[1][0], 15.0)

        keep_cuts, keep_idxs = speaker_id.find_keep_actor_cut_intervals(
            cues, {"pam"}, total_dur=60.0, bridge_gap_sec=15.0, solo_only=True
        )
        self.assertEqual(keep_idxs, {3})
        self.assertEqual(len(keep_cuts), 2)

    def test_stream_parser_dvr_specs_and_argv_normalization(self):
        self.assertEqual(
            stream_parser._normalize_pipeline_argv(["--to-end-duration", "-1h", "--url", "https://yt"]),
            ["--to-end-duration=-1h", "--url", "https://yt"],
        )
        ref = datetime(2026, 11, 25, 22, 0, 0)
        self.assertEqual(stream_parser.parse_dvr_time_spec("2h", ref), (datetime(2026, 11, 25, 20, 0, 0), 7200))
        self.assertEqual(
            stream_parser.parse_dvr_time_spec("-30m", ref, allow_future=True),
            (datetime(2026, 11, 25, 22, 30, 0), -1800),
        )
        self.assertEqual(
            stream_parser.parse_dvr_time_spec("25112026_2030", ref),
            (datetime(2026, 11, 25, 20, 30, 0), 5400),
        )

    def test_catchup_15m_parser_and_rms_parity(self):
        parsed = trimmer.parse_catchup_15m_start_dt(Path("13 Nov 2026 - 001 - 12.00 am.mp4"))
        self.assertEqual(parsed, (datetime(2026, 11, 13, 0, 0), 1))
        self.assertAlmostEqual(speakers_cli.parse_timestamp("01:02.5"), 62.5)

        pcm = (np.sin(np.linspace(0, 40 * np.pi, 32000)) * 8000).astype(np.int16).tobytes()
        np_db, np_act = trimmer._compute_1s_rms_db(pcm, 16000, -45.0)
        old_np = trimmer._np
        try:
            trimmer._np = None
            py_db, py_act = trimmer._compute_1s_rms_db(pcm, 16000, -45.0)
        finally:
            trimmer._np = old_np
        self.assertEqual(np_act, py_act)
        for a, b in zip(np_db, py_db):
            self.assertAlmostEqual(a, b, places=5)


if __name__ == "__main__":
    unittest.main()