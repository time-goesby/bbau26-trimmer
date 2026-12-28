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
from datetime import datetime, timedelta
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


    def test_13_filter_moments_mode_a_strips_episode_clips_and_keeps_unseen(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seg_dir = root / "segments"
            seg_dir.mkdir()
            align_path = _make_sample_alignment_json(root / "ep09_alignment.json")
            moments_in = root / "combined_moments.txt"
            moments_out = root / "unseen_filtered.txt"

            # Plain unseen chunk (18:30:00, outside aired spans), plain aired chunk (18:00:00),
            # inserted episode-only scene (_ep09_03.mp4), and livestream remnant (_ep09_head.mp4)
            plain_unseen = seg_dir / "chunk_20261103_183000.mp4"
            plain_aired = seg_dir / "chunk_20261103_180000.mp4"
            ep_scene = seg_dir / "chunk_20261103_180300_ep09_03.mp4"
            ep_head = seg_dir / "chunk_20261103_180000_ep09_head.mp4"
            for p in (plain_unseen, plain_aired, ep_scene, ep_head):
                p.write_bytes(b"x" * 16)

            moments_in.write_text(
                "\n".join([
                    "# Combined Day 9",
                    "chunk_20261103_180300_ep09_03.mp4:0-40",
                    "chunk_20261103_180300_ep09_99.mp4:0-10",  # absent from segments/, still stripped
                    "chunk_20261103_180000_ep09_head.mp4:0-30",  # overlaps aired scene 1 -> dropped
                    "chunk_20261103_183000.mp4:0-30",  # genuine unseen plain chunk -> kept
                    "chunk_20261103_190000.mp4:0-20",  # unknown/missing plain chunk -> passed through
                ]) + "\n",
                encoding="utf-8",
            )

            with patch.object(episode_align, "probe_duration_safe", return_value=60.0):
                rc = episode_align.export_unseen_only(
                    align_paths=[align_path],
                    segments_dir=seg_dir,
                    out_spec=moments_out,
                    out_exclude_json=None,
                    exclude_mode="scene",
                    keep_extended_ratio=0.0,
                    merge_gap_sec=60.0,
                    cue_pad_sec=5.0,
                    filter_moments=moments_in,
                )
            self.assertEqual(rc, 0)
            out_text = moments_out.read_text(encoding="utf-8")
            self.assertNotIn("_ep09_03.mp4", out_text)
            self.assertNotIn("_ep09_99.mp4", out_text)
            self.assertNotIn("_ep09_head.mp4", out_text)
            self.assertIn("chunk_20261103_183000.mp4:0-30", out_text)
            self.assertIn("chunk_20261103_190000.mp4:0-20", out_text)

    def test_14_redbee_whisper_divergence_fusion_and_scene_matching(self):
        # 1. Fusion transfers Red Bee structural flags & fallback speaker despite wording/filler/casing drift
        wc = episode_align.EpisodeCue(
            idx=0, start=10.2, end=13.4,
            text="wait are you serious mate we just won 50 000 today",
        )
        rc = episode_align.EpisodeCue(
            idx=0, start=10.0, end=13.5,
            text="Wait—are you SERIOUS, mate?! We just won ¤50,000 today!",
            redbee_speaker="BIG BROTHER",
            is_big_brother=True,
        )
        fused = episode_align.fuse_whisper_and_redbee([wc], [rc])
        self.assertTrue(fused[0].is_big_brother)
        self.assertEqual(fused[0].redbee_speaker, "BIG BROTHER")

        # 2. Scene matching tolerates dropped filler, contraction, homophone, and AU/US spelling variance
        base_dt = datetime(2026, 11, 3, 18, 0, 0)
        ep_texts = [
            "I mean, like, we are definitely going to win this",
            "I can't believe you actually did that",
            "Look at that favourite colour right there",
        ]
        live_texts = [
            "we are definitely going to win this",
            "I cannot believe you actually did that",
            "Look at that favorite color right there",
        ]
        ep_cues_by_idx = {
            i: {"idx": i, "start": float(i * 5), "end": float(i * 5 + 3), "text": t}
            for i, t in enumerate(ep_texts)
        }
        live_cues = []
        shingle_index: dict[str, list[int]] = {}
        for i, lt in enumerate(live_texts):
            norm = episode_align.normalize_text(lt)
            toks = episode_align.tokenize(norm)
            lc = episode_align.LiveCue(
                idx=i,
                chunk_name="chunk_20261103_180000.mp4",
                chunk_path="chunk_20261103_180000.mp4",
                chunk_start=float(i * 5),
                chunk_end=float(i * 5 + 3),
                wall_dt=base_dt + timedelta(seconds=i * 5),
                end_dt=base_dt + timedelta(seconds=i * 5 + 3),
                text=lt,
                norm_text=norm,
                tokens=toks,
                speaker=None,
            )
            live_cues.append(lc)
            for sh in episode_align.make_shingles(toks, n=3):
                shingle_index.setdefault(sh, []).append(i)

        scene = {"cue_indices": [0, 1, 2], "speech_sec": 9.0}
        match = episode_align.match_scene_to_livestream(
            scene, ep_cues_by_idx, live_cues, shingle_index,
            min_cue_score=72.0, min_match_cues=3,
        )
        self.assertIsNotNone(match)
        self.assertEqual(match["matched_cue_count"], 3)

        # 3. Single middle-word Whisper substitution (0 shared 3-grams) now matches via fallback index
        s_a = set(episode_align.make_shingles(episode_align.tokenize("you should really stop talking"), 3))
        s_b = set(episode_align.make_shingles(episode_align.tokenize("you should definitely stop talking"), 3))
        self.assertEqual(len(s_a & s_b), 0)

        ep_drift = [
            "you should really stop talking",
            "we never agreed to split the food rations",
            "everyone saw the chocolate stashed under the pillow",
        ]
        live_drift = [
            "you should definitely stop talking",
            "we never agreed to divide the food rations",
            "everyone saw the chocolates stashed under the pillow",
        ]
        ep_drift_map = {
            i: {"idx": i, "start": float(i * 6), "end": float(i * 6 + 3), "text": t}
            for i, t in enumerate(ep_drift)
        }
        live_drift_cues = []
        shingle_drift: dict[str, list[int]] = {}
        for i, lt in enumerate(live_drift):
            norm = episode_align.normalize_text(lt)
            toks = episode_align.tokenize(norm)
            live_drift_cues.append(
                episode_align.LiveCue(
                    idx=i,
                    chunk_name="chunk_20261103_180000.mp4",
                    chunk_path="chunk_20261103_180000.mp4",
                    chunk_start=float(i * 6),
                    chunk_end=float(i * 6 + 3),
                    wall_dt=base_dt + timedelta(seconds=i * 6),
                    end_dt=base_dt + timedelta(seconds=i * 6 + 3),
                    speaker=None,
                    text=lt,
                    norm_text=norm,
                    tokens=toks,
                )
            )
            for sh in episode_align.make_shingles(toks, n=3):
                shingle_drift.setdefault(sh, []).append(i)

        fb_drift = episode_align.build_fallback_shingle_index(live_drift_cues)
        drift_match = episode_align.match_scene_to_livestream(
            {"cue_indices": [0, 1, 2], "speech_sec": 9.0},
            ep_drift_map,
            live_drift_cues,
            shingle_drift,
            min_cue_score=72.0,
            min_match_cues=3,
            fallback_index=fb_drift,
        )
        self.assertIsNotNone(drift_match)
        self.assertEqual(drift_match["matched_cue_count"], 3)

    def test_15_whisper_prefix_stripping_split_cues_topk_and_outlier_trim(self):
        base_dt = datetime(2026, 11, 4, 14, 0, 0)

        def _make_live_cues(entries: list[tuple[float, float, str, str | None]]):
            cues = []
            idx3: dict[str, list[int]] = {}
            for i, (s, e, txt, spk) in enumerate(entries):
                norm = episode_align.normalize_text(txt)
                toks = episode_align.tokenize(norm)
                cues.append(
                    episode_align.LiveCue(
                        idx=i,
                        chunk_name="chunk_20261104_140000.mp4",
                        chunk_path="chunk_20261104_140000.mp4",
                        chunk_start=s,
                        chunk_end=e,
                        wall_dt=base_dt + timedelta(seconds=s),
                        end_dt=base_dt + timedelta(seconds=e),
                        speaker=spk,
                        text=txt,
                        norm_text=norm,
                        tokens=toks,
                    )
                )
                sh3 = set(episode_align.make_shingles(toks, n=3))
                stripped = episode_align.strip_boilerplate_prefix(norm)
                if stripped and stripped != norm:
                    sh3.update(episode_align.make_shingles(episode_align.tokenize(stripped), n=3))
                for sh in sh3:
                    idx3.setdefault(sh, []).append(i)
            fb = episode_align.build_fallback_shingle_index(cues)
            return cues, idx3, fb

        # 1. Long "This is Big Brother." line + split episode cues ("Keep me focused." / "I get distracted.")
        #    + reverse split livestream cues ("Where do you" / "want the scraps?")
        #    + decoy speaker-bonus hit in a different hour (tests top-K retention)
        #    + stray outlier hit 15 minutes later (tests >8 min outlier-tail trimming)
        live_cues, idx3, fb = _make_live_cues([
            # Real scene at 14:00:00 - 14:00:40
            (0.0, 4.0, "Your next customer requires some lawn maintenance.", "Big Brother"),
            (10.0, 14.0, "Keep me focused because I get distracted.", "Anita"),
            (20.0, 22.0, "Where do you", "Austin"),
            (22.5, 24.5, "want the scraps right now?", "Austin"),
            (30.0, 34.0, "No fluffing around Anita.", "Austin"),
            # Stray outlier hit 15 minutes later (900s > 480s trim threshold)
            (950.0, 954.0, "I get distracted when I'm working with a hot guy.", "Anita"),
            # Decoy exact match 2 hours later WITH matching speaker tag (+6 bonus)
            (7200.0, 7204.0, "No fluffing around Anita.", "Austin"),
        ])

        ep_cues_by_idx = {
            0: {"idx": 0, "start": 0.0, "end": 4.0, "text": "This is Big Brother. Your next customer requires some lawn maintenance.", "speaker": "Big Brother"},
            # Pure boilerplate should still be ignored
            1: {"idx": 1, "start": 5.0, "end": 7.0, "text": "This is Big Brother. Please leave the Big Brother house.", "speaker": "Big Brother"},
            # Split episode cues matching single live cue #1
            2: {"idx": 2, "start": 10.0, "end": 11.5, "text": "Keep me focused.", "speaker": "Anita"},
            3: {"idx": 3, "start": 12.0, "end": 13.5, "text": "I get distracted.", "speaker": "Anita"},
            # Single episode cue matching split live cues #2 + #3
            4: {"idx": 4, "start": 18.0, "end": 21.0, "text": "Where do you want the scraps right now?", "speaker": "Austin"},
            # Matches both live #4 (no speaker tag on ep -> tie) and decoy #6
            5: {"idx": 5, "start": 25.0, "end": 28.0, "text": "No fluffing around, Anita.", "speaker": "Austin"},
            # Matches stray outlier live #5 at +15 min
            6: {"idx": 6, "start": 32.0, "end": 36.0, "text": "I get distracted when I'm working with a hot guy.", "speaker": "Anita"},
        }

        # Verify pure boilerplate is stripped/rejected while substantive BB cue survives
        self.assertEqual(
            episode_align.strip_boilerplate_prefix(
                episode_align.normalize_text("This is Big Brother. Your next customer requires some lawn maintenance.")
            ),
            "your next customer requires some lawn maintenance",
        )
        pure_bp = episode_align.strip_boilerplate_prefix(
            episode_align.normalize_text("This is Big Brother. Please leave the Big Brother house.")
        )
        self.assertIsNotNone(episode_align.BOILERPLATE_ANCHOR_RE.fullmatch(pure_bp))

        match = episode_align.match_scene_to_livestream(
            {"cue_indices": list(ep_cues_by_idx.keys()), "speech_sec": 22.0},
            ep_cues_by_idx,
            live_cues,
            idx3,
            min_cue_score=72.0,
            min_match_cues=3,
            fallback_index=fb,
        )
        self.assertIsNotNone(match)
        # Outlier at +950s must be trimmed so live_end_iso stays at 14:00:34 (not 14:15:54)
        self.assertEqual(match["matched_cue_count"], 4)
        self.assertEqual(
            datetime.fromisoformat(match["live_start_iso"]),
            base_dt + timedelta(seconds=0.0),
        )
        self.assertEqual(
            datetime.fromisoformat(match["live_end_iso"]),
            base_dt + timedelta(seconds=34.0),
        )

    def test_16_apostrophe_normalization_and_min_content_words(self):
        # 1. Straight and curly apostrophes strip cleanly so contractions match Whisper drift
        self.assertEqual(
            episode_align.normalize_text("Don't worry, they’re not going."),
            episode_align.normalize_text("Dont worry, theyre not going."),
        )
        self.assertEqual(
            episode_align.tokenize("I'm sure it's fine"),
            ["im", "sure", "its", "fine"],
        )

        # 2. Filler-only 4+ word cues are rejected by min_content_words >= 2, while real cues pass
        cues = [
            {"idx": 0, "start": 0.0, "end": 2.0, "text": "Yeah, I don't know what it is."},
            {"idx": 1, "start": 5.0, "end": 7.0, "text": "Oh my God, yeah, I know."},
            {"idx": 2, "start": 10.0, "end": 12.0, "text": "It is what it is."},
            {"idx": 3, "start": 15.0, "end": 17.5, "text": "Oh my god, they're so small."},
            {"idx": 4, "start": 20.0, "end": 22.5, "text": "You literally have to do it with scissors."},
        ]
        units = episode_align._build_ep_search_units(cues)
        kept_indices = [u[1] for u in units]
        self.assertEqual(kept_indices, [(3,), (4,)])


    def test_17_number_conflict_spelling_cast_conflict_and_pa_boundary_trim(self):
        # 1. AU/UK <-> US spelling canonicalization + number extraction
        self.assertEqual(
            episode_align.normalize_text("Cut it to five centimetres with favourite colour"),
            "cut it to five centimeters with favorite color",
        )
        self.assertTrue(
            episode_align.has_number_conflict(
                episode_align.normalize_text("would like it cut down to 30 centimeters high"),
                episode_align.normalize_text("would like it cut down to five centimetres high"),
            )
        )
        self.assertFalse(
            episode_align.has_number_conflict(
                episode_align.normalize_text("we just won 50 000 today"),
                episode_align.normalize_text("We just won ¤50,000 today"),
            )
        )
        self.assertFalse(
            episode_align.has_number_conflict(
                episode_align.normalize_text("No one will know about 5 biscuits"),
                episode_align.normalize_text("five biscuits under the pillow"),
            )
        )
        self.assertEqual(
            episode_align.extract_numbers(episode_align.normalize_text("cut down to 5cm high")),
            {5},
        )
        self.assertTrue(
            episode_align.has_number_conflict(
                episode_align.normalize_text("cut down to 30cm high"),
                episode_align.normalize_text("cut down to 5cm high"),
            )
        )
        self.assertFalse(
            episode_align.has_number_conflict(
                episode_align.normalize_text("cut down to 5cm high"),
                episode_align.normalize_text("cut down to five centimetres high"),
            )
        )
        self.assertEqual(
            episode_align.extract_numbers(episode_align.normalize_text("we won 15k today")),
            {15000},
        )
        self.assertFalse(
            episode_align.has_number_conflict(
                episode_align.normalize_text("we won 15k today"),
                episode_align.normalize_text("we won $15,000 today"),
            )
        )
        self.assertFalse(
            episode_align.has_number_conflict(
                episode_align.normalize_text("we won 50k today"),
                episode_align.normalize_text("we won fifty thousand today"),
            )
        )
        self.assertTrue(
            episode_align.has_number_conflict(
                episode_align.normalize_text("we won 15k today"),
                episode_align.normalize_text("we won 50k today"),
            )
        )

        # 2. Day 10 Ch24 (30cm) vs Ch25 (5cm) scenario:
        #    - 30cm vs 5cm briefing is rejected by number conflict
        #    - Earlier "Your next customer requires some lawn maintenance" PA lead at 00:44:42
        #      is trimmed because the contradicted 30cm/5cm cue sits between it and 00:45:53
        #    - Matched span starts cleanly at 00:45:53 (preserving Austin's 30cm reaction!)
        base_dt = datetime(2026, 11, 4, 14, 44, 42)
        live_entries = [
            (0.0, 4.0, "Your next customer requires some lawn maintenance.", "Big Brother"),
            (11.0, 17.0, "The customer is very particular about their lawn and would like it cut down to 30 centimeters high.", "Big Brother"),
            (28.0, 34.0, "So he doesn't want these little overgrowths gone.", "Austin"),
            (71.0, 73.5, "You literally have to know it was scissors.", "Austin"),
            (74.0, 76.5, "Oh my god, they're so small.", "Anita"),
            (109.0, 111.5, "No fluffing around Anita.", "Austin"),
            (113.0, 116.5, "Keep me focused because I get distracted.", "Anita"),
            (117.0, 118.5, "Where do you want the scraps?", "Austin"),
            (118.0, 121.0, "I get distracted when I'm working with a hot guy.", "Anita"),
        ]
        live_cues = []
        idx3: dict[str, list[int]] = {}
        for i, (s, e, txt, spk) in enumerate(live_entries):
            norm = episode_align.normalize_text(txt)
            toks = episode_align.tokenize(norm)
            live_cues.append(
                episode_align.LiveCue(
                    idx=i,
                    chunk_name="chunk_20261104_144400.mp4",
                    chunk_path="chunk_20261104_144400.mp4",
                    chunk_start=s,
                    chunk_end=e,
                    wall_dt=base_dt + timedelta(seconds=s),
                    end_dt=base_dt + timedelta(seconds=e),
                    speaker=spk,
                    text=txt,
                    norm_text=norm,
                    tokens=toks,
                )
            )
            for sh in set(episode_align.make_shingles(toks, 3)):
                idx3.setdefault(sh, []).append(i)
        fb = episode_align.build_fallback_shingle_index(live_cues)

        ep_entries = [
            (0.0, 4.0, "This is Big Brother. Your next customer requires some lawn maintenance.", "Big Brother", True),
            (5.5, 11.5, "The customer is very particular about their lawn and would like it cut down to five centimetres high.", "Big Brother", True),
            (13.5, 16.0, "You literally have to do it with scissors.", "Big Brother", False),
            (21.5, 23.0, "Oh my god, they're so small.", "Anita", False),
            (23.1, 25.0, "No fluffing around, Anita.", "Austin", False),
            (28.4, 29.6, "Keep me focused.", "Anita", False),
            (29.8, 30.8, "I get distracted.", "Anita", False),
            (31.0, 32.0, "Where do you want the scraps?", "Austin", False),
            (32.1, 34.5, "I get distracted when I'm working with a hot guy.", "Anita", False),
        ]
        ep_map = {
            i: {"idx": i, "start": s, "end": e, "text": txt, "speaker": spk, "is_big_brother": is_bb}
            for i, (s, e, txt, spk, is_bb) in enumerate(ep_entries)
        }
        cast_names = episode_align.collect_known_cast_names(live_cues, ep_map)
        m = episode_align.match_scene_to_livestream(
            {"cue_indices": list(ep_map.keys()), "speech_sec": 34.0},
            ep_map,
            live_cues,
            idx3,
            min_cue_score=72.0,
            min_match_cues=3,
            fallback_index=fb,
            cast_names=cast_names,
        )
        self.assertIsNotNone(m)
        # Must start at 71.0s (scissors line), NOT 0.0s (30cm lawn briefing)!
        self.assertEqual(
            datetime.fromisoformat(m["live_start_iso"]),
            base_dt + timedelta(seconds=71.0),
        )
        self.assertEqual(
            datetime.fromisoformat(m["live_end_iso"]),
            base_dt + timedelta(seconds=121.0),
        )
        self.assertEqual(m["pa_boundary_trimmed"], 1)

    def test_18_pa_template_cast_conflict_monotonicity_and_wide_gap_flag(self):
        base_dt = datetime(2026, 11, 4, 15, 0, 0)

        # 1. PA-template-only scene calling different housemates (Austin & Anita vs Talia & Matthew) is rejected
        live_pa = [
            (0.0, 2.0, "Austin and Anita.", "Big Brother"),
            (2.5, 5.5, "Your shift at the Hire a Housemate workshop begins now.", "Big Brother"),
            (6.0, 9.0, "Please put on your uniforms and report to the workshop.", "Big Brother"),
            (9.5, 12.0, "Your tools will be waiting inside the workshop room.", "Big Brother"),
        ]
        live_cues = []
        idx3: dict[str, list[int]] = {}
        for i, (s, e, txt, spk) in enumerate(live_pa):
            norm = episode_align.normalize_text(txt)
            toks = episode_align.tokenize(norm)
            live_cues.append(
                episode_align.LiveCue(
                    idx=i, chunk_name="chunk_20261104_150000.mp4", chunk_path="chunk_20261104_150000.mp4",
                    chunk_start=s, chunk_end=e, wall_dt=base_dt + timedelta(seconds=s),
                    end_dt=base_dt + timedelta(seconds=e), speaker=spk, text=txt, norm_text=norm, tokens=toks,
                )
            )
            for sh in set(episode_align.make_shingles(toks, 3)):
                idx3.setdefault(sh, []).append(i)
        ep_pa = {
            0: {"idx": 0, "start": 0.0, "end": 2.0, "text": "Talia and Matthew.", "speaker": "Big Brother", "is_big_brother": True},
            1: {"idx": 1, "start": 2.5, "end": 5.5, "text": "Your shift at the Hire a Housemate workshop begins now.", "speaker": "Big Brother", "is_big_brother": True},
            2: {"idx": 2, "start": 6.0, "end": 9.0, "text": "Please put on your uniforms and report to the workshop.", "speaker": "Big Brother", "is_big_brother": True},
            3: {"idx": 3, "start": 9.5, "end": 12.0, "text": "Your tools will be waiting inside the workshop room.", "speaker": "Big Brother", "is_big_brother": True},
        }
        cast_names = {"austin", "anita", "tahlia", "matthew"}
        pa_match = episode_align.match_scene_to_livestream(
            {"cue_indices": [0, 1, 2, 3], "speech_sec": 12.0},
            ep_pa,
            live_cues,
            idx3,
            min_cue_score=72.0,
            min_match_cues=3,
            fallback_index=episode_align.build_fallback_shingle_index(live_cues),
            cast_names=cast_names,
        )
        self.assertIsNone(pa_match)

        # 2. Scrambled reverse-order hits fail the monotonicity floor (min_mono_ratio=0.60)
        rev_live = [
            (0.0, 3.0, "Everyone ran outside to watch the helicopter landing", "Ryan"),
            (60.0, 63.0, "Nobody remembered to lock the pantry door after lunch", "Ebony"),
            (120.0, 123.0, "Somebody hid three chocolate bars underneath the pillow", "Matthew"),
            (180.0, 183.0, "The entire backyard smelled like burnt chickpea soup", "Anita"),
        ]
        rcues = []
        ridx3: dict[str, list[int]] = {}
        for i, (s, e, txt, spk) in enumerate(rev_live):
            norm = episode_align.normalize_text(txt)
            toks = episode_align.tokenize(norm)
            rcues.append(
                episode_align.LiveCue(
                    idx=i, chunk_name="chunk_20261104_150000.mp4", chunk_path="chunk_20261104_150000.mp4",
                    chunk_start=s, chunk_end=e, wall_dt=base_dt + timedelta(seconds=s),
                    end_dt=base_dt + timedelta(seconds=e), speaker=spk, text=txt, norm_text=norm, tokens=toks,
                )
            )
            for sh in set(episode_align.make_shingles(toks, 3)):
                ridx3.setdefault(sh, []).append(i)
        ep_rev = {
            0: {"idx": 0, "start": 0.0, "end": 3.0, "text": rev_live[3][2]},
            1: {"idx": 1, "start": 5.0, "end": 8.0, "text": rev_live[2][2]},
            2: {"idx": 2, "start": 10.0, "end": 13.0, "text": rev_live[1][2]},
            3: {"idx": 3, "start": 15.0, "end": 18.0, "text": rev_live[0][2]},
        }
        self.assertIsNone(
            episode_align.match_scene_to_livestream(
                {"cue_indices": [0, 1, 2, 3], "speech_sec": 12.0},
                ep_rev, rcues, ridx3, min_cue_score=72.0, min_match_cues=3,
            )
        )

        # 3. Single-word repeated stutter fails unique content-word gate
        stutter = [{"idx": 0, "start": 0.0, "end": 2.0, "text": "scissors scissors scissors scissors"}]
        self.assertEqual(episode_align._build_ep_search_units(stutter), [])

        # 4. Wide internal livestream gap (> 240s, low coverage) sets has_wide_live_gap=True
        wide_live = [
            (0.0, 3.0, "Everyone ran outside to watch the helicopter landing", "Ryan"),
            (5.0, 8.0, "Nobody remembered to lock the pantry door after lunch", "Ebony"),
            (320.0, 323.0, "Somebody hid three chocolate bars underneath the pillow", "Matthew"),
            (325.0, 328.0, "The entire backyard smelled like burnt chickpea soup", "Anita"),
        ]
        # Add filler live speech inside the 300s gap so coverage ratio < 0.35
        for k in range(20, 300, 5):
            wide_live.append((float(k), float(k + 4.0), f"Unrelated livestream chatter number {k} in kitchen", "Heath"))
        wcues = []
        widx3: dict[str, list[int]] = {}
        for i, (s, e, txt, spk) in enumerate(wide_live):
            norm = episode_align.normalize_text(txt)
            toks = episode_align.tokenize(norm)
            wcues.append(
                episode_align.LiveCue(
                    idx=i, chunk_name="chunk_20261104_150000.mp4", chunk_path="chunk_20261104_150000.mp4",
                    chunk_start=s, chunk_end=e, wall_dt=base_dt + timedelta(seconds=s),
                    end_dt=base_dt + timedelta(seconds=e), speaker=spk, text=txt, norm_text=norm, tokens=toks,
                )
            )
            for sh in set(episode_align.make_shingles(toks, 3)):
                widx3.setdefault(sh, []).append(i)
        ep_wide = {
            0: {"idx": 0, "start": 0.0, "end": 3.0, "text": wide_live[0][2]},
            1: {"idx": 1, "start": 5.0, "end": 8.0, "text": wide_live[1][2]},
            2: {"idx": 2, "start": 12.0, "end": 15.0, "text": wide_live[2][2]},
            3: {"idx": 3, "start": 17.0, "end": 20.0, "text": wide_live[3][2]},
        }
        wm = episode_align.match_scene_to_livestream(
            {"cue_indices": [0, 1, 2, 3], "speech_sec": 12.0},
            ep_wide, wcues, widx3, min_cue_score=72.0, min_match_cues=3,
        )
        self.assertIsNotNone(wm)
        self.assertTrue(wm["has_wide_live_gap"])
        self.assertGreater(wm["max_internal_live_gap_sec"], 240.0)
        
        # 5. Common English words do not false-match enrolled housemate names
        self.assertEqual(
            episode_align.extract_mentioned_cast(
                episode_align.normalize_text(
                    "ran into the heat heats for health healths and heaps of heavy aussie food heard by heart"
                ),
                {"ryan", "heath", "austin"},
            ),
            set(),
        )
        self.assertFalse(
            episode_align.has_cast_name_conflict(
                episode_align.normalize_text("get heaps of rice for health"),
                episode_align.normalize_text("get lots of rice ebony"),
                {"heath", "ebony"},
            )
        )


    def test_19_shared_whisper_beam_vad_prompt_and_tight_cues_parity(self):
        # 1. Shared Whisper beam_size=5, VAD params, and base prompt match across trimmer & episode_align
        self.assertEqual(trimmer.DEFAULT_WHISPER_BEAM_SIZE, 5)
        self.assertEqual(episode_align.DEFAULT_WHISPER_BEAM_SIZE, 5)
        self.assertEqual(trimmer.WHISPER_VAD_PARAMETERS, episode_align.WHISPER_VAD_PARAMETERS)
        self.assertEqual(trimmer.WHISPER_BASE_PROMPT, episode_align.WHISPER_BASE_PROMPT)

        # CLI defaults & overrides
        t_args_def, _ = trimmer.parse_pipeline_args([])
        self.assertEqual(t_args_def.beam_size, 5)
        self.assertFalse(t_args_def.allow_mixed_res)
        t_args_custom, _ = trimmer.parse_pipeline_args(["--beam-size", "3", "--allow-mixed-res"])
        self.assertEqual(t_args_custom.beam_size, 3)
        self.assertTrue(t_args_custom.allow_mixed_res)

        ea_args = episode_align.build_parser().parse_args(["--episode", "ep10"])
        self.assertEqual(ea_args.beam_size, 5)

        # 2. Cast-aware initial_prompt reads actor.json, voiceprint.npy, and samples/*.json; skips models/ and Big Brother
        with tempfile.TemporaryDirectory() as td:
            vp = Path(td) / "voice"
            (vp / "models").mkdir(parents=True)
            (vp / "big_brother").mkdir()
            (vp / "big_brother" / "actor.json").write_text(json.dumps({"name": "Big Brother"}), encoding="utf-8")
            (vp / "tahlia").mkdir()
            (vp / "tahlia" / "actor.json").write_text(json.dumps({"name": "Tahlia"}), encoding="utf-8")
            (vp / "kyrah").mkdir()
            (vp / "kyrah" / "voiceprint.npy").write_bytes(b"0")
            (vp / "anita" / "samples").mkdir(parents=True)
            (vp / "anita" / "samples" / "anita_01.json").write_text("{}", encoding="utf-8")
            (vp / "empty_folder").mkdir()

            p_trim = trimmer.build_whisper_initial_prompt(vp)
            p_ep = episode_align.build_whisper_initial_prompt(vp)
            self.assertEqual(p_trim, p_ep)
            self.assertIn("Housemates: Anita, Kyrah, Tahlia.", p_trim)
            self.assertNotIn("empty_folder", p_trim)
            self.assertNotIn("models", p_trim)

            # Adding a sample JSON into an existing empty samples/ subdir invalidates trimmer's prompt cache
            (vp / "marshy" / "samples").mkdir(parents=True)
            p_before = trimmer.build_whisper_initial_prompt(vp)
            self.assertNotIn("Marshy", p_before)
            sample_file = vp / "marshy" / "samples" / "marshy_01.json"
            sample_file.write_text("{}", encoding="utf-8")
            import os as _os
            st = (vp / "marshy" / "samples").stat()
            _os.utime(vp / "marshy" / "samples", ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            p_after = trimmer.build_whisper_initial_prompt(vp)
            self.assertIn("Marshy", p_after)

        # 3. episode_align._extract_tight_cues matches trimmer._extract_tight_cues on pause & punctuation splits
        class _W:
            def __init__(self, s, e, word):
                self.start, self.end, self.word = s, e, word

        class _Seg:
            def __init__(self, words):
                self.words = words
                self.start = words[0].start
                self.end = words[-1].end
                self.text = "".join(w.word for w in words)

        seg = _Seg([
            _W(0.0, 0.3, "Keep"),
            _W(0.32, 0.55, " me"),
            _W(0.58, 0.90, " focused."),
            # 0.30s post-punctuation gap (>= 0.25s) -> splits into separate cue
            _W(1.20, 1.40, " I"),
            _W(1.42, 1.65, " get"),
            _W(1.68, 2.10, " distracted."),
            # 0.85s gap (> 0.70s) -> splits again
            _W(2.95, 3.30, " Definitely"),
        ])
        ea_cues = episode_align._extract_tight_cues([seg])
        tr_cues = trimmer._extract_tight_cues([seg])
        self.assertEqual(ea_cues, tr_cues)
        self.assertEqual([c[2] for c in ea_cues], ["Keep me focused.", "I get distracted.", "Definitely"])

    def test_20_trimmer_ad_apostrophe_fix_and_ep_chunk_guard(self):
        # 1. Curly/dropped apostrophes still match ad phrases and tagline anchor backfills
        self.assertEqual(trimmer._normalize_ad_text("I’m always watching!"), "im always watching")
        self.assertEqual(trimmer._normalize_ad_text("Im always watching"), "im always watching")
        self.assertEqual(trimmer._normalize_ad_text("Big Brother’s on!"), "big brothers on")

        cues = [
            {"start": 10.0, "end": 12.0, "text": "Big Brother’s on"},
            {"start": 12.5, "end": 15.0, "text": "Sunday to Friday on 10!"},
            {"start": 16.0, "end": 17.5, "text": "I’m always watching."},
        ]
        ad_idxs = trimmer._find_ad_cue_indices(cues)
        self.assertEqual(ad_idxs, {0, 1, 2})

        # 2. All _epNN_* chunks (_04, _head, _tail, _keep0) are skipped by process_pending_chunks_once() and _has_unprocessed_chunks()
        with tempfile.TemporaryDirectory() as td:
            seg_dir = Path(td) / "segments"
            seg_dir.mkdir()
            for ep_name in (
                "chunk_20261104_144500_ep10_04.mp4",
                "chunk_20261104_144500_ep10_head.mp4",
                "chunk_20261104_144600_ep10_tail.mp4",
                "chunk_20261104_144630_ep10_keep0.mp4",
            ):
                (seg_dir / ep_name).write_bytes(b"episode_scene")
            live_chunk = seg_dir / "chunk_20261104_144400.mp4"
            live_chunk.write_bytes(b"live_scene")

            claimed: list[str] = []

            def fake_process(p: Path):
                claimed.append(p.name)

            with (
                patch.object(trimmer, "CHUNK_DIR", seg_dir),
                patch.object(trimmer, "model", object()),
                patch.object(trimmer, "processed_chunks", set()),
                patch.object(trimmer, "in_progress_chunks", set()),
                patch.object(trimmer, "process_chunk", side_effect=fake_process),
            ):
                prev_done = trimmer.producers_done_event.is_set()
                prev_shutdown = trimmer.shutdown_event.is_set()
                trimmer.producers_done_event.set()
                trimmer.shutdown_event.clear()
                try:
                    # Only live_chunk should be seen as unprocessed and processed; all _ep10_* chunks are ignored
                    self.assertTrue(trimmer._has_unprocessed_chunks())
                    trimmer.process_pending_chunks_once()
                    self.assertEqual(claimed, ["chunk_20261104_144400.mp4"])

                    # With live_chunk marked processed, remaining _ep10_* chunks must NOT keep _has_unprocessed_chunks True
                    trimmer.processed_chunks.add("chunk_20261104_144400.mp4")
                    self.assertFalse(trimmer._has_unprocessed_chunks())
                finally:
                    if not prev_done:
                        trimmer.producers_done_event.clear()
                    if prev_shutdown:
                        trimmer.shutdown_event.set()
                        
    def test_21_ep_only_slotting_weak_hint_pair_rescue_and_prompt_isolation(self):
        import episode_align as ea
        import find_comedy_candidates as fcc
        import map_studio_moments as msm

        # 1. Markdown italic stripping leaves mid-word asterisks intact
        self.assertEqual(
            msm._clean_inline_title("107. Anita's Safari on *I'm a Celebrity*"),
            "Anita's Safari on I'm a Celebrity",
        )
        self.assertEqual(
            msm._clean_inline_title("Ebony's f*ck and sh*t rant"),
            "Ebony's f*ck and sh*t rant",
        )

        # 2. Weak hint ignores game countdown boilerplate
        t0 = datetime(2026, 11, 5, 23, 0, 0)
        lc = ea.LiveCue(
            idx=0,
            chunk_name="chunk_20261105_231100.mp4",
            chunk_path="chunk_20261105_231100.mp4",
            chunk_start=5.0,
            chunk_end=8.0,
            wall_dt=t0 + timedelta(minutes=11, seconds=5),
            end_dt=t0 + timedelta(minutes=11, seconds=8),
            speaker="Big Brother",
            text="Three two one on the sound of the klaxon go",
            norm_text=ea.normalize_text("Three two one on the sound of the klaxon go"),
            tokens=ea.tokenize("Three two one on the sound of the klaxon go"),
        )
        sh_idx = {sh: [0] for sh in ea.make_shingles(lc.tokens, n=3)}
        ep_cues = {
            0: {
                "idx": 0, "start": 10.0, "end": 13.0,
                "text": "Three two one on the sound of the klaxon go",
                "speaker": "Big Brother", "is_sdh_only": False,
                "is_narrator": False, "is_recap": False, "is_ad_replay": False,
            }
        }
        self.assertIsNone(
            ea._find_weak_live_hint(
                [0], ep_cues, [lc], sh_idx, t0, t0 + timedelta(minutes=20)
            )
        )

        # 3. High-confidence tight 2-cue rescue (e.g. 29-second FNG win + Diary Room)
        lc1 = ea.LiveCue(
            idx=0, chunk_name="c1.mp4", chunk_path="c1.mp4", chunk_start=1.0, chunk_end=5.0,
            wall_dt=t0 + timedelta(minutes=8, seconds=45),
            end_dt=t0 + timedelta(minutes=8, seconds=49),
            speaker="Big Brother",
            text="Heath and Tahlia you completed the course in 29 seconds",
            norm_text=ea.normalize_text("Heath and Tahlia you completed the course in 29 seconds"),
            tokens=ea.tokenize("Heath and Tahlia you completed the course in 29 seconds"),
        )
        lc2 = ea.LiveCue(
            idx=1, chunk_name="c1.mp4", chunk_path="c1.mp4", chunk_start=6.0, chunk_end=10.0,
            wall_dt=t0 + timedelta(minutes=8, seconds=51),
            end_dt=t0 + timedelta(minutes=8, seconds=55),
            speaker="Big Brother",
            text="Congratulations Heath and Tahlia you have won Friday Night Games",
            norm_text=ea.normalize_text("Congratulations Heath and Tahlia you have won Friday Night Games"),
            tokens=ea.tokenize("Congratulations Heath and Tahlia you have won Friday Night Games"),
        )
        pair_sh: dict[str, list[int]] = {}
        for lcue in (lc1, lc2):
            for sh in ea.make_shingles(lcue.tokens, n=3):
                pair_sh.setdefault(sh, []).append(lcue.idx)
        ep_pair = {
            0: {"idx": 0, "start": 1.0, "end": 5.0, "text": lc1.text, "speaker": "Big Brother"},
            1: {"idx": 1, "start": 6.0, "end": 10.0, "text": lc2.text, "speaker": "Big Brother"},
        }
        res = ea.match_scene_to_livestream(
            {"cue_indices": [0, 1], "speech_sec": 8.0},
            ep_pair,
            [lc1, lc2],
            pair_sh,
            min_match_cues=3,
            cast_names={"heath", "tahlia"},
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["matched_cue_count"], 2)

        # 4. find_comedy_candidates isolates EPISODE_ONLY chunks and tags [EP11-ONLY]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            c_a = d / "chunk_20261105_163000.mp4"
            c_ep = d / "chunk_20261105_163106_ep11_20.mp4"
            c_b = d / "chunk_20261105_163303.mp4"
            for p in (c_a, c_ep, c_b):
                p.write_bytes(b"x")
            c_ep.with_suffix(".json").write_text(
                json.dumps({"chunk": c_ep.name, "is_episode": True, "episode_status": "EPISODE_ONLY"}),
                encoding="utf-8",
            )
            with patch.object(fcc, "probe_media_duration_cached", return_value=55.0):
                groups = fcc.group_chunks_into_blocks([c_a, c_ep, c_b], max_gap_sec=90.0)
            self.assertEqual([[p.name for p in g] for g in groups], [[c_a.name], [c_ep.name], [c_b.name]])

            blk = fcc.AudioBlock(
                block_index=0,
                wav_path=d / "b.wav",
                duration_sec=55.0,
                segments=[fcc.ChunkSegment(src_path=c_ep, start_dt=t0, timeline_start=0.0, timeline_end=55.0)],
            )
            cues_map = {
                0: [{
                    "block_start": 1.0, "block_end": 4.0, "chunk": c_ep.name,
                    "chunk_start": 1.0, "chunk_end": 4.0, "time": "16:31:07",
                    "text": "Ebony has made her choice.",
                }]
            }
            lines_by_blk, _ = fcc.build_tagged_transcript_index([blk], cues_map, {0: []})
            self.assertIn("[EP11-ONLY]", lines_by_blk[0][0].format_for_prompt())


if __name__ == "__main__":
    unittest.main()