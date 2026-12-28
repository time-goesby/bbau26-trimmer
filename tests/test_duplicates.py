"""
Fast, deterministic unit tests for duplicates.py scene clustering and SRT parsing.

Runs cleanly under both:
    python -m unittest -v tests/test_duplicates.py
    pytest -v tests/test_duplicates.py
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import duplicates


def _make_match(
    a_start: float,
    a_end: float,
    b_start: float,
    b_end: float,
    ch_a: int = 1,
    ch_b: int = 2,
    sim: float = 95.0,
) -> dict:
    return {
        "similarity": sim,
        "gap_sec": round(b_start - a_start, 3),
        "gap_fmt": duplicates.format_time(b_start - a_start, signed=True),
        "a_ch_num": ch_a,
        "a_chapter": f"Ch {ch_a}",
        "a_ids": "1",
        "a_start": a_start,
        "a_end": a_end,
        "a_time": duplicates.format_time(a_start),
        "a_text": "sample a",
        "b_ch_num": ch_b,
        "b_chapter": f"Ch {ch_b}",
        "b_ids": "2",
        "b_start": b_start,
        "b_end": b_end,
        "b_time": duplicates.format_time(b_start),
        "b_text": "sample b",
    }


class TestDuplicates(unittest.TestCase):
    def test_normal_monotonic_scene_cluster(self):
        matches = [
            _make_match(10.0, 13.0, 100.0, 103.0),
            _make_match(15.0, 18.0, 105.0, 108.0),
            _make_match(22.0, 25.0, 112.0, 115.0),
        ]
        clusters = duplicates.build_scene_clusters(matches, max_scene_gap=180.0, min_cluster_lines=2)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["count"], 3)
        self.assertEqual(clusters[0]["b_range"], "00:01:40.000 -> 00:01:55.000")

    def test_tight_out_of_order_reedit_within_5s_stays_clustered_with_min_max_b_range(self):
        # Second line jumps 4.0s earlier in B (-5.0 <= -4.0 < 0); third line advances past seed
        matches = [
            _make_match(10.0, 13.0, 100.0, 103.0),
            _make_match(14.0, 17.0, 96.0, 99.0),
            _make_match(18.0, 21.0, 108.0, 112.0),
        ]
        clusters = duplicates.build_scene_clusters(matches, max_scene_gap=180.0, min_cluster_lines=2)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0]["count"], 3)
        # b_range must span min(b_start)=96.0 -> max(b_end)=112.0, NOT block[0]/block[-1]
        self.assertEqual(clusters[0]["b_range"], "00:01:36.000 -> 00:01:52.000")

        # Exact -5.0s boundary also stays in the same cluster
        boundary = [
            _make_match(10.0, 13.0, 100.0, 103.0),
            _make_match(14.0, 17.0, 95.0, 98.0),
        ]
        c_bound = duplicates.build_scene_clusters(boundary, max_scene_gap=180.0, min_cluster_lines=2)
        self.assertEqual(len(c_bound), 1)
        self.assertEqual(c_bound[0]["b_range"], "00:01:35.000 -> 00:01:43.000")

    def test_out_of_order_jump_beyond_5s_splits_cluster(self):
        # Jumps 5.1s earlier in B (< -5.0), so it must NOT join the first cluster
        matches = [
            _make_match(10.0, 13.0, 100.0, 103.0),
            _make_match(14.0, 17.0, 94.9, 97.9),
            _make_match(20.0, 23.0, 104.0, 107.0),
            _make_match(24.0, 27.0, 98.0, 101.0),
        ]
        clusters = duplicates.build_scene_clusters(matches, max_scene_gap=180.0, min_cluster_lines=2)
        # Seed 0 (10->100) picks item 2 (20->104) and item 3 (24->98, db=-6 from last_b=104 -> rejected)
        # Remaining items 1 (14->94.9) and 3 (24->98) form their own cluster!
        self.assertEqual(len(clusters), 2)
        self.assertEqual(sorted(c["count"] for c in clusters), [2, 2])

    def test_gap_beyond_max_scene_gap_splits_cluster(self):
        matches = [
            _make_match(10.0, 13.0, 100.0, 103.0),
            _make_match(15.0, 18.0, 105.0, 108.0),
            # 200s gap in both A and B (> max_scene_gap=180.0)
            _make_match(215.0, 218.0, 305.0, 308.0),
            _make_match(220.0, 223.0, 310.0, 313.0),
        ]
        clusters = duplicates.build_scene_clusters(matches, max_scene_gap=180.0, min_cluster_lines=2)
        self.assertEqual(len(clusters), 2)
        self.assertEqual([c["count"] for c in clusters], [2, 2])

    def test_empty_short_srt_and_non_matching_cues(self):
        with tempfile.TemporaryDirectory() as td:
            empty_srt = Path(td) / "empty.srt"
            empty_srt.write_text("", encoding="utf-8")
            self.assertEqual(duplicates.parse_subtitles(empty_srt), [])

            short_srt = Path(td) / "short.srt"
            short_srt.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nYeah ok\n\n"
                "2\n00:00:10,000 --> 00:00:13,000\n[Alice] Totally unrelated sentence about breakfast\n\n"
                "3\n00:02:00,000 --> 00:02:03,000\n[Bob] Completely different remark about swimming pools\n",
                encoding="utf-8",
            )
            cues = duplicates.parse_subtitles(short_srt)
            self.assertEqual(len(cues), 3)
            units = duplicates.build_units(cues, min_words=4, min_content_words=2, max_window=2)
            matches = duplicates.find_line_matches(units, chapters=[], threshold=0.72)
            self.assertEqual(matches, [])
            self.assertEqual(duplicates.build_scene_clusters(matches), [])


    def test_number_conflict_rejects_30cm_vs_5cm_and_trims_pa_lead(self):
        with tempfile.TemporaryDirectory() as td:
            srt = Path(td) / "day10_snippet.srt"
            srt.write_text(
                "1\n00:44:42,763 --> 00:44:47,000\n[Big Brother] Your next customer requires some lawn maintenance.\n\n"
                "2\n00:44:53,433 --> 00:44:59,753\n[Big Brother] The customer is very particular about their lawn and would like it cut down to 30 centimeters high.\n\n"
                "3\n00:45:53,203 --> 00:45:55,500\n[Austin] You literally have to know it was scissors.\n\n"
                "4\n00:45:56,043 --> 00:45:58,500\n[Anita] Oh my god, they're so small.\n\n"
                "5\n00:46:31,821 --> 00:46:33,500\n[Austin] No fluffing around Anita.\n\n"
                "6\n00:51:59,749 --> 00:52:04,049\n[Big Brother] This is Big Brother. Your next customer requires some lawn maintenance.\n\n"
                "7\n00:52:05,149 --> 00:52:13,269\n[Big Brother] The customer is very particular about their lawn and would like it cut down to five centimetres high.\n\n"
                "8\n00:52:13,269 --> 00:52:20,089\n[Big Brother] You literally have to do it with scissors.\n\n"
                "9\n00:52:21,209 --> 00:52:22,569\n[Anita] Oh my god, they're so small.\n\n"
                "10\n00:52:22,869 --> 00:52:24,549\n[Austin] No fluffing around, Anita.\n",
                encoding="utf-8",
            )
            chapters = [
                duplicates.Chapter(1, 0.0, 3100.0, "Ch 24 Lawn"),
                duplicates.Chapter(2, 3100.0, 3600.0, "Ch 25 Episode"),
            ]
            cues = duplicates.parse_subtitles(srt)
            duplicates.assign_chapters(cues, chapters)
            units = duplicates.build_units(cues, min_words=4, min_content_words=2, max_window=2)
            cast_names = duplicates.collect_cast_names(cues)
            conflicts: list[dict] = []
            matches = duplicates.find_line_matches(
                units, chapters=chapters, threshold=0.72, cast_names=cast_names, conflicts_out=conflicts
            )
            # 30cm vs 5cm must be recorded as a number conflict, NOT a match
            self.assertTrue(any(c["reason"] == "number" for c in conflicts))
            self.assertFalse(any("centimeters" in m["a_text"].lower() for m in matches))

            clusters = duplicates.build_scene_clusters(
                matches, max_scene_gap=180.0, min_cluster_lines=2,
                conflicts=conflicts, cues=cues, cast_names=cast_names,
            )
            self.assertEqual(len(clusters), 1)
            # PA lead at 00:44:42 must be trimmed; cluster starts cleanly at 00:45:53
            self.assertTrue(clusters[0]["a_range"].startswith("00:45:53"))
            self.assertEqual(clusters[0]["count"], 3)

    def test_pa_template_only_block_rejected_when_cast_names_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            srt = Path(td) / "workshop_pa.srt"
            srt.write_text(
                "1\n00:51:20,000 --> 00:51:22,000\n[Austin] Ready for this?\n\n"
                "2\n00:51:24,209 --> 00:51:25,500\n[Big Brother] Austin and Anita.\n\n"
                "3\n00:51:25,849 --> 00:51:29,500\n[Big Brother] Your shift at the Hire a Housemate workshop begins now.\n\n"
                "4\n00:51:30,109 --> 00:51:33,109\n[Big Brother] Please put on your uniforms and report to the workshop immediately.\n\n"
                "5\n01:23:20,000 --> 01:23:22,000\n[Tahlia] Oh no.\n\n"
                "6\n01:23:24,465 --> 01:23:26,000\n[Big Brother] Talia and Matthew.\n\n"
                "7\n01:23:28,135 --> 01:23:32,000\n[Big Brother] Your shift at the Hire a Housemate workshop begins now.\n\n"
                "8\n01:23:35,645 --> 01:23:39,000\n[Big Brother] Please put on your uniforms and report to the workshop immediately.\n\n"
                "9\n01:23:40,000 --> 01:23:42,000\n[Matthew] Let's go.\n",
                encoding="utf-8",
            )
            chapters = [
                duplicates.Chapter(1, 0.0, 4000.0, "Ch 25"),
                duplicates.Chapter(2, 4000.0, 6000.0, "Ch 35"),
            ]
            cues = duplicates.parse_subtitles(srt)
            duplicates.assign_chapters(cues, chapters)
            units = duplicates.build_units(cues, min_words=4, min_content_words=2, max_window=2)
            cast_names = duplicates.collect_cast_names(cues)
            conflicts: list[dict] = []
            matches = duplicates.find_line_matches(
                units, chapters=chapters, threshold=0.72, cast_names=cast_names, conflicts_out=conflicts
            )
            clusters = duplicates.build_scene_clusters(
                matches, max_scene_gap=180.0, min_cluster_lines=2,
                conflicts=conflicts, cues=cues, cast_names=cast_names,
            )
            self.assertEqual(clusters, [])


    def test_attached_units_k_multiplier_and_non_name_guards(self):
        self.assertEqual(
            duplicates.extract_numbers(duplicates.normalize_text("cut down to 5cm high")),
            {5},
        )
        self.assertTrue(
            duplicates.has_number_conflict(
                duplicates.normalize_text("cut down to 30cm high"),
                duplicates.normalize_text("cut down to 5cm high"),
            )
        )
        self.assertFalse(
            duplicates.has_number_conflict(
                duplicates.normalize_text("we won 15k today"),
                duplicates.normalize_text("we won $15,000 today"),
            )
        )
        self.assertTrue(
            duplicates.has_number_conflict(
                duplicates.normalize_text("we won 15k today"),
                duplicates.normalize_text("we won 50k today"),
            )
        )
        self.assertEqual(
            duplicates.extract_mentioned_cast(
                duplicates.normalize_text(
                    "ran into the heat heats for health healths and death in aussie food"
                ),
                {"ryan", "heath", "austin"},
            ),
            set(),
        )


if __name__ == "__main__":
    unittest.main()