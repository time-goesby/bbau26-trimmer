"""
Fast, deterministic unit tests covering the 2-pass BBAU episode-alignment & highlight workflow:

  PASS 1: Full Livestream -> Align Ep 09/10 -> Unseen / Strict-Unseen Exports -> Highlights dry-run
  PASS 2: media_utils hardening -> Apply/Revert Merge -> SDH/Consolidation/Slotting ->
          map_studio_moments chunk-index mapping -> trimmer batch merge

Uses only temp dirs, synthetic SRT/JSON fixtures, and mocked FFmpeg/ffprobe/WeSpeaker/Whisper.
Runs cleanly under both:
    python -m unittest -v tests/test_episode_align.py
    pytest -v tests/test_episode_align.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
import wave
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

# Allow running from repo root or tests/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_optional_stubs() -> None:
    """Stub heavy/optional sibling modules only if absent in minimal audit environments."""
    if "overlap_detector" not in sys.modules:
        try:
            import overlap_detector  # noqa: F401
        except ModuleNotFoundError:
            stub = types.ModuleType("overlap_detector")

            class OverlapDetector:  # type: ignore[no-redef]
                def __init__(self, *args, **kwargs):
                    pass

                def detect_overlaps(self, *args, **kwargs):
                    return []

            stub.OverlapDetector = OverlapDetector  # type: ignore[attr-defined]
            sys.modules["overlap_detector"] = stub


_ensure_optional_stubs()

import media_utils
import episode_align
import find_comedy_candidates
import highlights
import map_studio_moments
import trimmer


def _write_srt(path: Path, cues: list[tuple[float, float, str]]) -> Path:
    lines: list[str] = []
    for idx, (s, e, txt) in enumerate(cues, 1):
        lines.append(str(idx))
        lines.append(f"{media_utils.format_srt_time(s)} --> {media_utils.format_srt_time(e)}")
        lines.append(txt)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _make_sample_alignment_json(path: Path) -> Path:
    """Creates a compact ep09_alignment.json matching episode_align.py's schema."""
    payload = {
        "schema_version": 1,
        "episode_id": "ep09",
        "aired_live_spans": [
            {
                "scene_id": 1,
                "live_start_iso": "2026-11-03T18:00:00",
                "live_end_iso": "2026-11-03T18:02:00",
                "live_coverage_ratio": 0.90,
                "confidence": 91.0,
                "matched_cue_spans": [
                    {
                        "chunk": "chunk_20261103_180000.mp4",
                        "start_sec": 10.0,
                        "end_sec": 15.0,
                        "wall_iso": "2026-11-03T18:00:10",
                        "end_iso": "2026-11-03T18:00:15",
                        "score": 92.0,
                    },
                    {
                        "chunk": "chunk_20261103_180000.mp4",
                        "start_sec": 20.0,
                        "end_sec": 25.0,
                        "wall_iso": "2026-11-03T18:00:20",
                        "end_iso": "2026-11-03T18:00:25",
                        "score": 90.0,
                    },
                    {
                        "chunk": "chunk_20261103_180100.mp4",
                        "start_sec": 0.0,
                        "end_sec": 5.0,
                        "wall_iso": "2026-11-03T18:01:00",
                        "end_iso": "2026-11-03T18:01:05",
                        "score": 91.0,
                    },
                ],
            },
            {
                "scene_id": 2,
                "live_start_iso": "2026-11-03T18:10:00",
                "live_end_iso": "2026-11-03T18:20:00",
                "live_coverage_ratio": 0.10,  # extended livestream chat (< 0.15)
                "confidence": 88.0,
                "matched_cue_spans": [
                    {
                        "chunk": "chunk_20261103_181200.mp4",
                        "start_sec": 0.0,
                        "end_sec": 5.0,
                        "wall_iso": "2026-11-03T18:12:00",
                        "end_iso": "2026-11-03T18:12:05",
                        "score": 88.0,
                    },
                ],
            },
        ],
        "scenes": [
            {
                "scene_id": 3,
                "ep_start_sec": 600.0,
                "ep_end_sec": 645.0,
                "ep_duration_sec": 45.0,
                "kind": "DIARY_ROOM",
                "status": "EPISODE_ONLY",
                "match": None,
                "insert_dt_iso": "2026-11-03T18:03:00.000",
                "placement_reason": "mute_gap(mute_dir)",
                "out_of_order": False,
                "target_chunk_name": "chunk_20261103_180300_ep09_03.mp4",
            }
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class TestPass1AlignAndUnseenExports(unittest.TestCase):
    """Pass 1: Full Livestream -> Align Ep 09 -> Unseen / Strict-Unseen -> Highlights dry-run."""

    def test_01_trimmer_day9_chunk_naming_and_default_flags(self):
        self.assertTrue(trimmer.CHUNK_NAME_REGEX.match("chunk_20261103_180000.mp4"))
        self.assertTrue(trimmer._is_valid_chunk_filename("chunk_20261103_180000.mp4"))
        self.assertFalse(trimmer._is_valid_chunk_filename("../chunk_20261103_180000.mp4"))

        args, _ = trimmer.parse_pipeline_args(["--batch"])
        self.assertFalse(args.no_mute)
        self.assertEqual(args.cut_actors, [])

    def test_02_parse_redbee_srt_recap_and_ad_replay_thresholds(self):
        with tempfile.TemporaryDirectory() as td:
            srt_path = _write_srt(
                Path(td) / "ep09.srt",
                [
                    # Opening recap + >= 8.0s title card gap
                    (0.0, 3.0, "Previously on Big Brother Australia"),
                    (3.5, 6.5, "Tonight everything changes inside the house"),
                    # Main scene 1 (after 10s gap -> recap ends at index 1)
                    (16.5, 20.0, "We are definitely going to win this challenge together"),
                    (20.5, 24.0, "Keep your eyes on the red button right over there"),
                    (24.5, 28.0, "Wait until Big Brother blows the starting whistle now"),
                    # Ad break gap >= 8.0s
                    (38.0, 41.5, "We are definitely going to win this challenge together"),
                    (42.0, 45.5, "Keep your eyes on the red button right over there"),
                    (46.0, 49.5, "Wait until Big Brother blows the starting whistle now"),
                ],
            )
            cues = episode_align.parse_redbee_srt(srt_path)
            self.assertGreaterEqual(len(cues), 8)
            self.assertTrue(cues[0].is_recap)
            self.assertTrue(cues[1].is_recap)
            self.assertFalse(cues[2].is_recap)
            self.assertTrue(cues[5].is_ad_replay)
            self.assertTrue(cues[6].is_ad_replay)
            self.assertTrue(cues[7].is_ad_replay)

    def test_02b_parse_redbee_srt_spares_6s_dramatic_pause(self):
        with tempfile.TemporaryDirectory() as td:
            srt_path = _write_srt(
                Path(td) / "ep09_pause.srt",
                [
                    (10.0, 13.5, "I am nominating the housemate standing right next to me"),
                    (14.0, 17.5, "This was the hardest decision I have ever made tonight"),
                    (18.0, 21.5, "Please do not take this personally after we leave here"),
                    # Only 6.0s dramatic pause (< 8.0s threshold)
                    (27.5, 31.0, "I am nominating the housemate standing right next to me"),
                    (31.5, 35.0, "This was the hardest decision I have ever made tonight"),
                    (35.5, 39.0, "Please do not take this personally after we leave here"),
                ],
            )
            cues = episode_align.parse_redbee_srt(srt_path)
            self.assertFalse(any(c.is_ad_replay for c in cues))

    def test_02c_tag_cues_with_wespeaker_delegates_to_local_speaker_id(self):
        src = Path(episode_align.__file__).read_text(encoding="utf-8")
        self.assertNotIn("wespeaker.load_model", src)
        self.assertFalse(hasattr(episode_align, "_load_speaker_centroids"))

        fake_spkid = types.ModuleType("speaker_id")
        fake_spkid.DEFAULT_MODELS_DIR = None
        calls = {}

        class FakeIdentifier:
            def __init__(self, voiceprints_dir, model_name, device):
                calls["init"] = (Path(voiceprints_dir), model_name, device)

            def load_profiles(self):
                return {"Alice": object()}

            def identify_cues(self, audio, cue_dicts, sr, min_sim, margin, local_rescue):
                calls["identify"] = (len(cue_dicts), sr, local_rescue)
                cue_dicts[0]["speaker"] = "Alice"

        fake_spkid.SpeakerIdentifier = FakeIdentifier  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "ep09.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 16000)
            spk_dir = Path(td) / "voice"
            (spk_dir / "models").mkdir(parents=True)
            cues = [episode_align.EpisodeCue(idx=0, start=0.0, end=1.0, text="Hello housemates")]
            with patch.dict(sys.modules, {"speaker_id": fake_spkid}):
                tagged = episode_align.tag_cues_with_wespeaker(wav_path, cues, speakers_dir=spk_dir)
            self.assertEqual(tagged, 1)
            self.assertEqual(cues[0].speaker, "Alice")
            self.assertEqual(fake_spkid.DEFAULT_MODELS_DIR, spk_dir / "models")
            self.assertEqual(calls["identify"], (1, 16000, True))

    def test_02d_sidecar_caching_vs_force_rebuild(self):
        with tempfile.TemporaryDirectory() as td:
            srt_path = _write_srt(Path(td) / "ep09.srt", [(5.0, 8.0, "Welcome to day nine")])
            sidecar_path = Path(td) / "ep09_sidecar.json"

            sc1 = episode_align.build_or_load_sidecar(
                ep_id="ep09",
                video_path=None,
                srt_path=srt_path,
                sidecar_path=sidecar_path,
                speakers_dir=Path(td) / "voice",
                srt_only=True,
                force_rebuild=True,
            )
            self.assertTrue(sidecar_path.exists())
            self.assertEqual(sc1["episode_id"], "ep09")

            # Mutate marker on disk to verify reuse without --force-sidecar
            cached = json.loads(sidecar_path.read_text(encoding="utf-8"))
            cached["_cache_marker"] = "reused"
            sidecar_path.write_text(json.dumps(cached), encoding="utf-8")

            sc2 = episode_align.build_or_load_sidecar(
                ep_id="ep09",
                video_path=None,
                srt_path=srt_path,
                sidecar_path=sidecar_path,
                speakers_dir=Path(td) / "voice",
                srt_only=True,
                force_rebuild=False,
            )
            self.assertEqual(sc2.get("_cache_marker"), "reused")

            sc3 = episode_align.build_or_load_sidecar(
                ep_id="ep09",
                video_path=None,
                srt_path=srt_path,
                sidecar_path=sidecar_path,
                speakers_dir=Path(td) / "voice",
                srt_only=True,
                force_rebuild=True,
            )
            self.assertNotIn("_cache_marker", sc3)

    def test_03_find_comedy_candidates_load_episode_exclusion_windows(self):
        with tempfile.TemporaryDirectory() as td:
            align_path = _make_sample_alignment_json(Path(td) / "ep09_alignment.json")

            # Cue mode with merge_gap=8.0, pad=1.5:
            # 18:00:10-15 padded -> 18:00:08.5-16.5; 18:00:20-25 padded -> 18:00:18.5-26.5 (gap 2s <= 8s -> merged)
            # 18:01:00-05 padded -> 18:00:58.5-01:06.5 (gap 32s > 8s -> separate)
            # Scene 2 (coverage 0.10 < 0.15) kept extended
            wins, kept = find_comedy_candidates.load_episode_exclusion_windows(
                [align_path],
                exclude_mode="cue",
                keep_extended_ratio=0.15,
                merge_gap_sec=8.0,
                cue_pad_sec=1.5,
            )
            self.assertEqual(kept, 1)
            self.assertEqual(len(wins), 2)
            self.assertEqual(wins[0][0], datetime(2026, 11, 3, 18, 0, 8, 500000))
            self.assertEqual(wins[0][1], datetime(2026, 11, 3, 18, 0, 26, 500000))
            self.assertEqual(wins[1][0], datetime(2026, 11, 3, 18, 0, 58, 500000))
            self.assertEqual(wins[1][1], datetime(2026, 11, 3, 18, 1, 6, 500000))

            # Without keep_extended, Scene 2 is excluded too
            wins_all, kept_all = find_comedy_candidates.load_episode_exclusion_windows(
                [align_path],
                exclude_mode="cue",
                keep_extended_ratio=0.0,
                merge_gap_sec=8.0,
                cue_pad_sec=1.5,
            )
            self.assertEqual(kept_all, 0)
            self.assertEqual(len(wins_all), 3)

            # Shared CHUNK_NAME_REGEX matches _ep09 when media_utils is imported
            self.assertIs(find_comedy_candidates.CHUNK_NAME_REGEX, media_utils.CHUNK_NAME_REGEX)

    def test_04_and_05_episode_align_exclusion_windows_scene_vs_cue_gap(self):
        with tempfile.TemporaryDirectory() as td:
            align_path = _make_sample_alignment_json(Path(td) / "ep09_alignment.json")

            # Scene-level with keep_extended=0.15
            scene_wins, scene_kept = episode_align._collect_exclusion_windows(
                [align_path],
                exclude_mode="scene",
                keep_extended_ratio=0.15,
                merge_gap_sec=60.0,
                cue_pad_sec=5.0,
            )
            self.assertEqual(len(scene_wins), 1)
            self.assertEqual(len(scene_kept), 1)

            # Strict cue-level merge_gap=8s leaves 3 windows (32s gap stays open)
            cue_wins_8, _ = episode_align._collect_exclusion_windows(
                [align_path],
                exclude_mode="cue",
                keep_extended_ratio=0.0,
                merge_gap_sec=8.0,
                cue_pad_sec=1.5,
            )
            self.assertEqual(len(cue_wins_8), 3)

            # Higher merge_gap=35s bridges the 32s gap inside Scene 1 into 1 window
            cue_wins_35, _ = episode_align._collect_exclusion_windows(
                [align_path],
                exclude_mode="cue",
                keep_extended_ratio=0.0,
                merge_gap_sec=35.0,
                cue_pad_sec=1.5,
            )
            self.assertEqual(len(cue_wins_35), 2)

    def test_06_highlights_safety_batching_and_archive_dirs(self):
        self.assertIn("mute", highlights.ARCHIVE_DIRS)
        self.assertIn("trim", highlights.ARCHIVE_DIRS)
        self.assertIn("ad_trim", highlights.ARCHIVE_DIRS)

        for bad_val in (None, float("nan"), float("inf"), float("-inf"), -10.0):
            with patch.object(highlights, "probe_media_duration_cached", return_value=bad_val):
                self.assertEqual(highlights._probe_duration_safe(Path("x.mp4"), default=0.0), 0.0)

        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "chunk_20261103_235900.mp4"
            fake.write_bytes(b"0" * 64)
            with patch.object(highlights, "find_chunk_file", return_value=fake), \
                 patch.object(highlights, "probe_media_duration_cached", return_value=120.0):
                self.assertEqual(
                    highlights.parse_highlight_spec("chunk_20261103_235900.mp4:nan-10", [fake], "20261103"),
                    [],
                )
                self.assertEqual(
                    highlights.parse_highlight_spec("chunk_20261103_235900.mp4:0-inf", [fake], "20261103"),
                    [],
                )
                # Zero-length midnight time must NOT wrap to 24h
                self.assertEqual(
                    highlights.parse_highlight_spec("23:59:30-23:59:30", [fake], "20261103"),
                    [],
                )
                # Valid wraparound across midnight
                clips = highlights.parse_highlight_spec("23:59:30-00:01:00", [fake], "20261103")
                self.assertEqual(len(clips), 1)
                self.assertAlmostEqual(clips[0].duration_sec, 90.0, places=2)

        # Dry-run batch partitioning (batch_size=60 -> 65 clips split into [60, 5])
        clips_65 = [
            highlights.HighlightClip(src_mp4=Path(f"c{i}.mp4"), start_sec=0.0, duration_sec=5.0, label=str(i), section="")
            for i in range(65)
        ]
        with patch.object(highlights, "_clip_resolution", return_value=(1920, 1080)):
            batches = highlights.partition_clip_batches(clips_65, batch_size=60, allow_mixed_res=False)
        self.assertEqual([len(b) for b in batches], [60, 5])


class TestPass2HardeningMergeAndStitch(unittest.TestCase):
    """Pass 2: media_utils hardening -> apply/revert merge -> consolidation/slotting -> mapping -> trimmer."""

    def test_07_media_utils_regex_and_hardening(self):
        self.assertIs(episode_align.EXT_CHUNK_REGEX, media_utils.CHUNK_NAME_REGEX)
        for name in (
            "chunk_20261103_180000.mp4",
            "CHUNK_20261103_180000.MP4",
            "chunk_20261103_180000_ep09.mp4",
            "chunk_20261103_180000_ep09_0.mp4",
            "chunk_20261103_180000_ep09_head.mp4",
            "chunk_20261103_180000_ep09_tail.mp4",
            "chunk_20261103_180000_EP09_KEEP0.MP4",
        ):
            self.assertIsNotNone(media_utils.CHUNK_NAME_REGEX.match(name), f"Failed to match {name}")

        self.assertEqual(media_utils.normalize_chunk_name(""), "")
        self.assertEqual(media_utils.normalize_chunk_name("   "), "")
        self.assertEqual(media_utils.normalize_chunk_name(":note"), "")
        self.assertEqual(media_utils.normalize_chunk_name("chunk_20261103_180000:5-10"), "chunk_20261103_180000.mp4")

        c1 = Path("chunk_20261103_180000.mp4")
        c2 = Path("chunk_20261103_181500.mp4")
        self.assertIsNone(media_utils.filter_after_last_chunk([c1, c2], "chunk_99999999_999999.mp4"))
        self.assertEqual(media_utils.filter_after_last_chunk([c1, c2], "chunk_20261103_180500.mp4"), [c2])

        for bad in (0, -2):
            with self.assertRaises(ValueError):
                media_utils.encode_and_concat_slices([], Path("out.mp4"), max_inputs_per_pass=bad)
            with self.assertRaises(ValueError):
                media_utils.encode_and_concat_hybrid([], Path("out.mp4"), max_inputs_per_pass=bad)

        self.assertEqual(media_utils.format_srt_time(float("nan")), "00:00:00,000")
        self.assertEqual(media_utils.format_srt_time(float("inf")), "00:00:00,000")
        self.assertIsNone(media_utils._safe_float(float("nan")))
        self.assertIsNone(media_utils._safe_float("inf"))
        self.assertEqual(media_utils._safe_float("3.14"), 3.14)

    def test_08_episode_align_revert_merge_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seg_dir = root / "segments"
            replaced_root = root / "replaced_by_ep"
            bak_dir = replaced_root / "ep09"
            seg_dir.mkdir(parents=True)
            bak_dir.mkdir(parents=True)

            # Simulate state right after --apply-merge ep09_alignment.json
            merged_ep = seg_dir / "chunk_20261103_180000_ep09_0.mp4"
            merged_ep.write_bytes(b"ep09")
            orig_name = "chunk_20261103_180000.mp4"
            orig_path = seg_dir / orig_name
            bak_path = bak_dir / orig_name
            bak_path.write_bytes(b"orig_live")

            manifest = {
                "episode_id": "ep09",
                "created_files": [str(merged_ep)],
                "moved_files": [{"original": str(orig_path), "backup": str(bak_path)}],
            }
            (bak_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            rc = episode_align.revert_merge("ep09", replaced_root)
            self.assertEqual(rc, 0)
            self.assertFalse(merged_ep.exists())
            self.assertTrue(orig_path.exists())
            self.assertEqual(orig_path.read_bytes(), b"orig_live")
            self.assertFalse((bak_dir / "manifest.json").exists())

    def test_09_map_studio_moments_hms_bounds_and_backticks(self):
        self.assertEqual(map_studio_moments._hms_to_seconds("00:00:00"), 0)
        self.assertEqual(map_studio_moments._hms_to_seconds("23:59:59"), 86399)
        self.assertIsNone(map_studio_moments._hms_to_seconds("25:99:99"))
        self.assertIsNone(map_studio_moments._hms_to_seconds("24:00:00"))
        self.assertIsNone(map_studio_moments._hms_to_seconds("12:60:00"))

        ch = map_studio_moments.ChunkSpan(
            name="chunk_20261103_180000.mp4",
            path=Path("chunk_20261103_180000.mp4"),
            start_dt=datetime(2026, 11, 3, 18, 0, 0),
            end_dt=datetime(2026, 11, 3, 18, 15, 0),
            duration_sec=900.0,
        )
        self.assertIsNone(map_studio_moments._resolve_wall_dt_from_hms("25:99:99", [ch]))
        self.assertEqual(
            map_studio_moments._resolve_wall_dt_from_hms("18:05:00", [ch]),
            datetime(2026, 11, 3, 18, 5, 0),
        )

        parsed = map_studio_moments.parse_studio_output("**Funny Moment**\n`[L0010]`-`[L0025]`\n")
        self.assertEqual(len(parsed), 1)
        self.assertEqual((parsed[0].start_line, parsed[0].end_line), (10, 25))

    def test_10_trimmer_merge_chunk_batch_mixed_res_split_with_ep09(self):
        prev_done = trimmer.producers_done_event.is_set()
        prev_shutdown = trimmer.shutdown_event.is_set()
        self.addCleanup(
            lambda: trimmer.producers_done_event.set()
            if prev_done
            else trimmer.producers_done_event.clear()
        )
        self.addCleanup(
            lambda: trimmer.shutdown_event.set()
            if prev_shutdown
            else trimmer.shutdown_event.clear()
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seg_dir = root / "segments"
            merged_dir = root / "merged"
            seg_dir.mkdir()
            merged_dir.mkdir()

            names = [
                "chunk_20261103_180000.mp4",
                "chunk_20261103_180010_ep09_0.mp4",
                "chunk_20261103_181500.mp4",
            ]
            for n in names:
                (seg_dir / n).write_bytes(b"x" * 16)

            sig_1080 = (("h264", "yuv420p", 1920, 1080, "30/1"), ("aac", 48000, 2))
            sig_720 = (("h264", "yuv420p", 1280, 720, "30/1"), ("aac", 48000, 2))

            def fake_sig(p: Path):
                return sig_720 if "_ep09_" in p.name else sig_1080

            recorded_batches: list[list[str]] = []

            def fake_encode(slices, out_mp4, **kwargs):
                recorded_batches.append([s.src_mp4.name for s in slices])
                out_mp4.write_bytes(b"merged")
                return (True, 0, len(slices))

            with patch.object(trimmer, "CHUNK_DIR", seg_dir), \
                 patch.object(trimmer, "MERGED_DIR", merged_dir), \
                 patch.object(trimmer, "processed_chunks", set(names)), \
                 patch.object(trimmer, "in_progress_chunks", set()), \
                 patch.object(trimmer, "merged_plain_chunks", set()), \
                 patch.object(trimmer, "queued_burns", set()), \
                 patch.object(trimmer, "probe_stream_signature_cached", side_effect=fake_sig), \
                 patch.object(trimmer, "probe_keyframe_deltas_cached", return_value=(1.0,)), \
                 patch.object(trimmer, "batch_specs_copy_compatible", return_value=False), \
                 patch.object(trimmer, "probe_audio_sample_rate", return_value=48000), \
                 patch.object(trimmer, "probe_media_duration_cached", return_value=10.0), \
                 patch.object(trimmer, "encode_and_concat_hybrid", side_effect=fake_encode), \
                 patch.object(trimmer, "_save_merged_plain_manifest"):
                trimmer.producers_done_event.set()
                trimmer.shutdown_event.clear()

                # allow_mixed_res=False splits at resolution boundary before _ep09_
                trimmer.merge_chunk_batch(batch_size=60, flush_partial=True, allow_mixed_res=False)
                self.assertEqual(
                    recorded_batches,
                    [
                        ["chunk_20261103_180000.mp4"],
                        ["chunk_20261103_180010_ep09_0.mp4"],
                        ["chunk_20261103_181500.mp4"],
                    ],
                )

                # allow_mixed_res=True keeps all 3 in one batch
                recorded_batches.clear()
                trimmer.merged_plain_chunks.clear()
                trimmer.merge_chunk_batch(batch_size=60, flush_partial=True, allow_mixed_res=True)
                self.assertEqual(recorded_batches, [names])

    def test_11_episode_align_sdh_bridge_consolidation_slotting_and_crash_guard(self):
        # 1. Red Bee SDH cue bridges a 10s speech gap inside partition_episode_scenes
        cues = [
            episode_align.EpisodeCue(idx=0, start=10.0, end=14.0, text="I like what you are wearing"),
            episode_align.EpisodeCue(idx=1, start=24.0, end=28.0, text="Why did I press that button"),
        ]
        split_scenes = episode_align.partition_episode_scenes(
            cues, [], 40.0, gap_split_sec=6.5, sdh_spans=None
        )
        bridged_scenes = episode_align.partition_episode_scenes(
            cues, [], 40.0, gap_split_sec=6.5, sdh_spans=[(14.5, 23.5)]
        )
        self.assertEqual(len(split_scenes), 2)
        self.assertEqual(len(bridged_scenes), 1)

        # 2. Short <= 10s lead-in before post-ad replay is absorbed into is_ad_replay
        with tempfile.TemporaryDirectory() as td:
            srt_path = _write_srt(
                Path(td) / "ep10_lead.srt",
                [
                    (10.0, 14.0, "Do not speak to me disrespectfully like that again"),
                    (14.5, 18.5, "You keep doing the exact same thing over and over"),
                    (19.0, 23.0, "I have trouble getting my voice heard around everyone"),
                    # 12s ad break, then 3s lead-in followed by 3 repeated lines
                    (35.0, 38.0, "Just let it play out right now"),
                    (38.5, 42.5, "Do not speak to me disrespectfully like that again"),
                    (43.0, 47.0, "You keep doing the exact same thing over and over"),
                    (47.5, 51.5, "I have trouble getting my voice heard around everyone"),
                ],
            )
            rb_cues = episode_align.parse_redbee_srt(srt_path)
            self.assertTrue(rb_cues[3].is_ad_replay)

        # 3. _consolidate_aligned_scenes absorbs <= 6s EPISODE_ONLY tail into MATCHED_LIVE
        plan = [
            {
                "scene_id": 1, "ep_start_sec": 100.0, "ep_end_sec": 200.0, "ep_duration_sec": 100.0,
                "status": "MATCHED_LIVE", "speakers": ["Ebony"], "flags": [],
            },
            {
                "scene_id": 2, "ep_start_sec": 212.0, "ep_end_sec": 213.5, "ep_duration_sec": 1.5,
                "status": "EPISODE_ONLY", "speakers": [], "flags": [],
            },
        ]
        ep_cues_by_idx = {
            0: {"idx": 0, "text": "Shopping line", "is_sdh_only": False, "is_narrator": False, "is_day_marker": False},
            1: {"idx": 1, "text": "No-one will know.", "is_sdh_only": False, "is_narrator": False, "is_day_marker": False},
        }
        merged_plan, _ = episode_align._consolidate_aligned_scenes(
            plan, {1: [0], 2: [1]}, ep_cues_by_idx, black_breaks=[]
        )
        self.assertEqual(len(merged_plan), 1)
        self.assertEqual(merged_plan[0]["ep_end_sec"], 213.5)

        # 4. Sub-allocatable MuteGap places multiple EPISODE_ONLY scenes monotonically inside one long blackout
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c_a = root / "chunk_20261104_165000.mp4"
            c_b = root / "chunk_20261104_201600.mp4"
            c_a.write_bytes(b"a")
            c_b.write_bytes(b"b")
            _write_srt(
                c_a.with_suffix(".srt"),
                [
                    (5.0, 9.0, "We unpacked all the rice and capsicum from the weekly shop"),
                    (10.0, 14.0, "Everyone is thrilled that the pantry is finally stocked again"),
                    (15.0, 19.0, "Nobody noticed the hidden snacks tucked inside the skirt"),
                ],
            )
            _write_srt(
                c_b.with_suffix(".srt"),
                [
                    (5.0, 9.0, "This chickpea soup smells terrible and nobody wants to eat it"),
                    (10.0, 14.0, "Pressing that flashing red button ruined our entire roast dinner"),
                    (15.0, 19.0, "We should have left the mystery button completely untouched tonight"),
                ],
            )
            live_chunks = [
                episode_align.LiveChunkInfo(
                    name=c_a.name,
                    path=c_a,
                    start_dt=datetime(2026, 11, 4, 16, 50, 0),
                    end_dt=datetime(2026, 11, 4, 16, 51, 0),
                    duration_sec=60.0,
                ),
                episode_align.LiveChunkInfo(
                    name=c_b.name,
                    path=c_b,
                    start_dt=datetime(2026, 11, 4, 20, 16, 0),
                    end_dt=datetime(2026, 11, 4, 20, 17, 0),
                    duration_sec=60.0,
                ),
            ]
            mute_gaps = [
                episode_align.MuteGap(
                    start_dt=datetime(2026, 11, 4, 19, 24, 0),
                    end_dt=datetime(2026, 11, 4, 20, 15, 0),
                    duration_sec=3060.0,
                    source="mute_dir",
                )
            ]
            sidecar = {
                "episode_id": "ep10",
                "black_breaks": [],
                "cues": [
                    {"idx": 0, "start": 10.0, "end": 14.0, "text": "We unpacked all the rice and capsicum from the weekly shop", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 1, "start": 15.0, "end": 19.0, "text": "Everyone is thrilled that the pantry is finally stocked again", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 2, "start": 20.0, "end": 24.0, "text": "Nobody noticed the hidden snacks tucked inside the skirt", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 3, "start": 100.0, "end": 140.0, "text": "Preparing honey carrots and barbecue chicken for dinner tonight", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 4, "start": 150.0, "end": 210.0, "text": "Surrendering every cooked dinner plate inside the diary room tub", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 5, "start": 300.0, "end": 304.0, "text": "This chickpea soup smells terrible and nobody wants to eat it", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 6, "start": 305.0, "end": 309.0, "text": "Pressing that flashing red button ruined our entire roast dinner", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                    {"idx": 7, "start": 310.0, "end": 314.0, "text": "We should have left the mystery button completely untouched tonight", "is_sdh_only": False, "is_narrator": False, "is_recap": False, "is_ad_replay": False, "is_day_marker": False},
                ],
                "scenes": [
                    {"scene_id": 1, "start_sec": 10.0, "end_sec": 24.0, "kind": "HOUSE_SCENE", "cue_indices": [0, 1, 2], "speech_sec": 12.0, "speakers": [], "flags": [], "preview": "Shop"},
                    {"scene_id": 2, "start_sec": 100.0, "end_sec": 140.0, "kind": "HOUSE_SCENE", "cue_indices": [3], "speech_sec": 40.0, "speakers": [], "flags": [], "preview": "Dinner"},
                    {"scene_id": 3, "start_sec": 150.0, "end_sec": 210.0, "kind": "HOUSE_SCENE", "cue_indices": [4], "speech_sec": 60.0, "speakers": [], "flags": [], "preview": "Button"},
                    {"scene_id": 4, "start_sec": 300.0, "end_sec": 314.0, "kind": "HOUSE_SCENE", "cue_indices": [5, 6, 7], "speech_sec": 12.0, "speakers": [], "flags": [], "preview": "Soup"},
                ],
            }
            aligned = episode_align.align_episode_to_livestream(sidecar, live_chunks, mute_gaps)
            sc_by_id = {s["scene_id"]: s for s in aligned["scenes"]}
            self.assertEqual(sc_by_id[1]["status"], "MATCHED_LIVE")
            self.assertEqual(sc_by_id[4]["status"], "MATCHED_LIVE")
            t2 = datetime.fromisoformat(sc_by_id[2]["insert_dt_iso"])
            t3 = datetime.fromisoformat(sc_by_id[3]["insert_dt_iso"])
            self.assertGreaterEqual(t2, datetime(2026, 11, 4, 19, 24, 0))
            self.assertLess(t2, t3)
            self.assertLess(t3, datetime(2026, 11, 4, 20, 15, 0))

        # 5. apply_merge refuses overwrite when orphan chunk_* backup exists without manifest.json
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "ep10.mp4"
            vid.write_bytes(b"v")
            sc_path = root / "ep10_sidecar.json"
            sc_path.write_text(json.dumps({"cues": []}), encoding="utf-8")
            al_path = root / "ep10_alignment.json"
            al_path.write_text(
                json.dumps({
                    "episode_id": "ep10",
                    "video_path": str(vid),
                    "sidecar_path": str(sc_path),
                    "scenes": [],
                }),
                encoding="utf-8",
            )
            replaced = root / "replaced_by_ep"
            (replaced / "ep10").mkdir(parents=True)
            (replaced / "ep10" / "chunk_20261104_100000.mp4").write_bytes(b"old")
            rc = episode_align.apply_merge(al_path, root / "segments", replaced)
            self.assertEqual(rc, 1)

    def test_12_map_studio_moments_chunk_index_and_regex_guards(self):
        # 1. Episode-scene padding stops at _ep10_XX boundary despite adjacent timestamps
        chunks = [
            map_studio_moments.ChunkSpan(
                name="chunk_20261104_194723_ep10_12.mp4",
                path=None,
                start_dt=datetime(2026, 11, 4, 19, 47, 23),
                end_dt=datetime(2026, 11, 4, 19, 48, 33),
                duration_sec=70.0,
            ),
            map_studio_moments.ChunkSpan(
                name="chunk_20261104_194835_ep10_13.mp4",
                path=None,
                start_dt=datetime(2026, 11, 4, 19, 48, 35),
                end_dt=datetime(2026, 11, 4, 19, 50, 36),
                duration_sec=121.0,
            ),
        ]
        order = {c.name: i for i, c in enumerate(chunks)}
        ln1 = map_studio_moments.BatchLineInfo(
            line_id=1,
            hms="19:48:36",
            text="Start of scene 13",
            chunk=chunks[1].name,
            chunk_start=1.0,
            chunk_end=4.0,
        )
        _, _, pad_s, pad_e, _, _ = map_studio_moments.resolve_line_pick_to_chunk_window(
            ln1, ln1, chunks, order, [ln1], [1], pad_before=4.0, pad_after=5.0
        )
        self.assertEqual(pad_s, (1, 0.0))  # Did NOT spill back into _ep10_12
        self.assertEqual(pad_e, (1, 9.0))

        # 2. JSON scenes parsing
        parsed_json = map_studio_moments.parse_studio_output(
            json.dumps({"scenes": [{"start_line": 10, "end_line": 25, "category": "Comedy", "title": "Test Bit"}]})
        )
        self.assertEqual(len(parsed_json), 1)
        self.assertEqual(parsed_json[0].header, "Comedy: Test Bit")

        # 3. Fallback batch line regex strips audio/episode tags cleanly
        with tempfile.TemporaryDirectory() as td:
            dump_dir = Path(td)
            (dump_dir / "01_batch.txt").write_text(
                "[L0001] 19:48:36 [LAUGH 0.90] [BANTER] [EP10] Hello there\n",
                encoding="utf-8",
            )
            lines = map_studio_moments.load_batch_lines_fallback(dump_dir, chunks)
            self.assertEqual(lines[1].text, "Hello there")

        # 4. find_comedy_candidates exposes EPISODE_SCENE_CHUNK_RE at module scope
        self.assertIsNotNone(
            find_comedy_candidates.EPISODE_SCENE_CHUNK_RE.search("chunk_20261104_102519_ep10_03.mp4")
        )
        self.assertIsNone(
            find_comedy_candidates.EPISODE_SCENE_CHUNK_RE.search("chunk_20261104_102500.mp4")
        )


if __name__ == "__main__":
    unittest.main()