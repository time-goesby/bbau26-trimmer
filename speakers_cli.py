from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from media_utils import (
    ACTOR_TRIM_DIR,
    AD_TRIM_DIR,
    CHUNK_DIR,
    CHUNK_NAME_REGEX,
    FFMPEG_INGEST_BIN,
    MUTE_DIR,
    TRIM_DIR,
    format_srt_time,
    parse_chunk_start_dt,
    parse_srt_cues,
    probe_media_duration_cached,
)
from speaker_id import (
    DEFAULT_VOICEPRINTS_DIR,
    SpeakerIdentifier,
    _atomic_save_npy,
    _atomic_write_text,
    _utc_now_iso,
    find_cut_actor_intervals,
    find_keep_actor_cut_intervals,
    format_speaker_srt_text,
    l2_normalize,
    slugify_actor,
)

SPEAKER_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s+")


def parse_timestamp(raw: str) -> float:
    """Parses seconds ('12.4') or 'MM:SS(.ms)' / 'HH:MM:SS(.ms)' into float seconds."""
    s = str(raw).strip().replace(",", ".")
    if ":" not in s:
        return float(s)
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Invalid timestamp: {raw}")


def resolve_media_path(spec: str, use_original: bool = False) -> Path:
    """Resolves a direct file path OR a chunk name/stem across segments/ and archive folders."""
    direct = Path(spec).expanduser()
    if direct.exists() and direct.is_file():
        return direct.resolve()

    name = spec.strip()
    if not name.endswith(".mp4"):
        name = f"{name}.mp4"

    order = (
        (ACTOR_TRIM_DIR, TRIM_DIR, AD_TRIM_DIR, MUTE_DIR, CHUNK_DIR)
        if use_original
        else (CHUNK_DIR, ACTOR_TRIM_DIR, TRIM_DIR, AD_TRIM_DIR, MUTE_DIR)
    )
    for folder in order:
        cand = folder / name
        if cand.exists() and cand.stat().st_size > 0:
            return cand.resolve()
    raise FileNotFoundError(f"Could not locate media file or chunk: {spec}")


def decode_pcm_16k(media_path: Path) -> np.ndarray:
    """Decodes mono 16 kHz float32 PCM in [-1.0, 1.0] via FFmpeg without loading Whisper."""
    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-loglevel", "error",
        "-threads", "1",
        "-i", str(media_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-f", "s16le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=60)
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg PCM decode failed for {media_path.name}: {err}")
    usable = len(res.stdout) - (len(res.stdout) % 2)
    return np.frombuffer(res.stdout[:usable], dtype=np.int16).astype(np.float32) / 32768.0


def build_identifier(args: argparse.Namespace) -> SpeakerIdentifier:
    vp_dir = Path(args.voiceprints_dir).expanduser() if args.voiceprints_dir else DEFAULT_VOICEPRINTS_DIR
    return SpeakerIdentifier(
        voiceprints_dir=vp_dir,
        device=args.device,
        onnx_path=args.wespeaker_onnx,
    )


def cmd_list(args: argparse.Namespace) -> int:
    sid = build_identifier(args)
    profiles = sid.load_profiles()
    print(f"Voiceprints dir: {sid.voiceprints_dir}")
    if not profiles:
        print("No enrolled speakers found.")
        return 0

    print(f"{'Actor':<22} {'Slug':<20} {'Samples':>7} {'Speech(s)':>10} {'Consist':>8}  Model")
    print("-" * 78)
    for slug, prof in sorted(profiles.items()):
        meta_path = sid.voiceprints_dir / slug / "actor.json"
        speech_s = 0.0
        consist = 0.0
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                speech_s = float(meta.get("speechSecUsed") or 0.0)
                consist = float(meta.get("consistencyScore") or 0.0)
            except Exception:
                pass
        print(
            f"{prof.actor:<22} {slug:<20} {prof.sample_count:>7} "
            f"{speech_s:>10.2f} {consist:>8.4f}  {prof.model}"
        )
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    start_sec = parse_timestamp(args.start)
    end_sec = parse_timestamp(args.end)
    if end_sec <= start_sec:
        raise SystemExit("Error: end time must be greater than start time.")

    media_path = resolve_media_path(args.chunk, use_original=args.original)
    audio_16k = decode_pcm_16k(media_path)

    sid = build_identifier(args)
    manifest = sid.enroll_from_pcm(
        actor=args.actor.strip(),
        audio_16k=audio_16k,
        start_sec=start_sec,
        end_sec=end_sec,
        chunk_name=media_path.name,
        text=args.text or "",
        series_title=args.series,
        reassigned_from=args.reassigned_from,
    )
    print(
        f"[Enrolled] {manifest['actor']} ({manifest['actorSlug']}) | "
        f"samples={manifest['sampleCount']} | speech={manifest['speechSecUsed']}s | "
        f"consistency={manifest['consistencyScore']}"
    )

    if args.reprocess:
        if not CHUNK_NAME_REGEX.match(media_path.name):
            print("[Warning] --reprocess only applies to chunk_YYYYMMDD_HHMMSS.mp4 files; skipping.")
            return 0
        import trimmer

        cut_actors = tuple(
            part.strip()
            for entry in (args.cut_actor or [])
            for part in str(entry).split(",")
            if part.strip()
        )
        keep_actors = tuple(
            part.strip()
            for entry in (args.keep_actor or [])
            for part in str(entry).split(",")
            if part.strip()
        )
        print(f"[Reprocess] Re-running full pipeline on {media_path.name}...")
        trimmer.reprocess_chunk_file(
            media_path.name,
            identify_speakers=True,
            cut_actors=cut_actors,
            keep_actors=keep_actors,
            keep_actor_gap=args.keep_actor_gap,
            keep_actor_solo=args.keep_actor_solo,
            voiceprints_dir=str(sid.voiceprints_dir),
            speaker_min_sim=args.min_sim,
            speaker_margin=args.margin,
            speaker_merge_gap=args.merge_gap,
            speaker_device=args.device,
            wespeaker_onnx=args.wespeaker_onnx,
            no_mute=args.no_mute,
            cut_overlap=args.cut_overlap,
            overlap_min_sec=args.overlap_min_sec,
            overlap_gap=args.overlap_gap,
            overlap_threshold=args.overlap_threshold,
            overlap_min_solo=args.overlap_min_solo,
            overlap_max_chunk_ratio=args.overlap_max_chunk_ratio,
        )
        print(f"[Reprocess] Done: {media_path.name}")
    return 0


def _load_chunk_cues(mp4_path: Path) -> tuple[list[dict], dict | None, str | None]:
    json_path = mp4_path.with_suffix(".json")
    srt_path = mp4_path.with_suffix(".srt")
    if json_path.exists() and json_path.stat().st_size > 0:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for key in ("transcripts", "original_transcripts"):
            rows = data.get(key)
            if isinstance(rows, list) and rows:
                return [dict(r) for r in rows], data, key

    if srt_path.exists() and srt_path.stat().st_size > 0:
        chunk_start_dt = parse_chunk_start_dt(mp4_path)
        cues = []
        for s, e, raw_txt in parse_srt_cues(srt_path):
            clean_txt = SPEAKER_PREFIX_RE.sub("", raw_txt.replace("\n", " ").strip()).strip()
            cues.append({
                "time": (chunk_start_dt + timedelta(seconds=s)).strftime("%H:%M:%S"),
                "start": round(s, 2),
                "end": round(e, 2),
                "chunk": mp4_path.name,
                "text": clean_txt,
                "type": "transcript",
            })
        return cues, None, None

    return [], None, None


_SOURCE_BADGE = {
    "global": "G",
    "split": "S",
    "local": "L",
    "micro": "M",
    "context": "C",
}


def cmd_verify(args: argparse.Namespace) -> int:
    sid = build_identifier(args)
    profiles = sid.load_profiles()
    if not profiles:
        raise SystemExit(f"No voiceprints found in {sid.voiceprints_dir}. Enroll samples first.")

    targets: list[Path] = []
    if args.chunks:
        for spec in args.chunks:
            targets.append(resolve_media_path(spec, use_original=args.original))
    else:
        all_chunks = sorted(
            f for f in CHUNK_DIR.glob("chunk_*.mp4")
            if CHUNK_NAME_REGEX.match(f.name) and f.with_suffix(".json").exists()
        )
        targets = all_chunks[-args.last :] if args.last > 0 else []

    if not targets:
        raise SystemExit("No matching chunks found to verify.")

    cut_actors = [
        part.strip()
        for entry in (args.cut_actor or [])
        for part in str(entry).split(",")
        if part.strip()
    ]
    cut_slugs = {slugify_actor(a) for a in cut_actors}
    keep_actors = [
        part.strip()
        for entry in (args.keep_actor or [])
        for part in str(entry).split(",")
        if part.strip()
    ]
    keep_slugs = {slugify_actor(a) for a in keep_actors}

    ov_detector = None
    if args.cut_overlap:
        from overlap_detector import OverlapDetector
        ov_detector = OverlapDetector()

    prev_end_dt = None
    prev_spk: str | None = None
    prev_slug: str | None = None
    prev_active_slugs: set[str] = set()
    prev_session_centroids: dict[str, np.ndarray] = {}
    prev_ended_with_kept = False

    for mp4_path in targets:
        chunk_start_dt = parse_chunk_start_dt(mp4_path)
        contiguous = (
            prev_end_dt is not None
            and abs((chunk_start_dt - prev_end_dt).total_seconds()) <= 5.0
        )
        if not contiguous:
            prev_spk = prev_slug = None
            prev_active_slugs = set()
            prev_session_centroids = {}
            prev_ended_with_kept = False

        cues, existing_json, json_key = _load_chunk_cues(mp4_path)
        if not cues:
            print(f"\n=== {mp4_path.name} (no cues found) ===")
            prev_end_dt = None
            continue

        audio_16k = decode_pcm_16k(mp4_path)
        total_dur = probe_media_duration_cached(mp4_path, default=len(audio_16k) / 16000.0)
        tail_session_centroids: dict[str, np.ndarray] = {}

        cues = sid.identify_cues(
            audio_16k,
            cues,
            min_sim=args.min_sim,
            margin=args.margin,
            prev_tail_speaker=prev_spk,
            prev_tail_slug=prev_slug,
            prev_active_slugs=prev_active_slugs,
            prev_session_centroids=prev_session_centroids,
            out_session_centroids=tail_session_centroids,
        )

        print(f"\n=== {mp4_path.name} ({len(cues)} cues, {total_dur:.1f}s) ===")
        for c in cues:
            spk = c.get("speaker") or "?"
            sim = c.get("speaker_sim")
            sim_str = f"{sim:.3f}" if isinstance(sim, (int, float)) else "  -  "
            badge = _SOURCE_BADGE.get(str(c.get("speaker_source") or ""), " ")
            print(f"  {c['start']:5.2f}-{c['end']:5.2f}s  [{spk:<12} {sim_str} {badge}]  {c['text']}")

        if keep_slugs:
            keep_cuts, keep_idxs = find_keep_actor_cut_intervals(
                cues,
                keep_slugs,
                total_dur=total_dur,
                bridge_gap_sec=args.keep_actor_gap,
                solo_only=args.keep_actor_solo,
                prev_ended_with_kept=prev_ended_with_kept,
            )
            cut_total = sum(d for _, _, d in keep_cuts)
            print(
                f"  -> Keep-actor matched {len(keep_idxs)} cue(s); would cut "
                f"{len(keep_cuts)} span(s) ({cut_total:.1f}s): {keep_cuts}"
            )

        if cut_slugs:
            intervals, cut_idxs = find_cut_actor_intervals(
                cues,
                cut_slugs,
                total_dur=total_dur,
                merge_gap_sec=args.merge_gap,
            )
            cut_total = sum(d for _, _, d in intervals)
            print(f"  -> Would cut {len(cut_idxs)} cue(s) in {len(intervals)} span(s) ({cut_total:.1f}s): {intervals}")

        if ov_detector is not None:
            ov_cuts = ov_detector.detect_overlaps(
                audio_16k,
                total_dur=total_dur,
                prob_threshold=args.overlap_threshold,
                min_overlap_sec=args.overlap_min_sec,
                merge_gap_sec=args.overlap_gap,
                cues=cues,
                min_solo_sec=args.overlap_min_solo,
                max_chunk_ratio=args.overlap_max_chunk_ratio,
            )
            ov_total = sum(d for _, _, d in ov_cuts)
            print(f"  -> Overlap would cut {len(ov_cuts)} span(s) ({ov_total:.1f}s): {ov_cuts}")

        if args.write:
            clean_cues = [{k: v for k, v in c.items() if not k.startswith("_")} for c in cues]
            srt_lines = [
                f"{idx}\n{format_srt_time(float(c['start']))} --> {format_srt_time(float(c['end']))}\n"
                f"{format_speaker_srt_text(c)}\n"
                for idx, c in enumerate(clean_cues, start=1)
            ]
            srt_path = mp4_path.with_suffix(".srt")
            srt_tmp = srt_path.with_suffix(".srt.tmp")
            srt_tmp.write_text("\n".join(srt_lines), encoding="utf-8")
            srt_tmp.replace(srt_path)

            if existing_json is not None and json_key is not None:
                existing_json[json_key] = clean_cues
                json_path = mp4_path.with_suffix(".json")
                json_tmp = json_path.with_suffix(".json.tmp")
                json_tmp.write_text(json.dumps(existing_json, indent=2), encoding="utf-8")
                json_tmp.replace(json_path)
            print(f"  -> Updated sidecars for {mp4_path.name}")

        prev_end_dt = chunk_start_dt + timedelta(seconds=total_dur)
        last_c = cues[-1]
        if last_c.get("speaker") and last_c.get("speaker_slug") and (total_dur - float(last_c["end"])) <= max(args.merge_gap, 5.0):
            prev_spk = str(last_c["speaker"])
            prev_slug = str(last_c["speaker_slug"])
        else:
            prev_spk = prev_slug = None
        prev_active_slugs = {
            str(c["speaker_slug"])
            for c in cues
            if c.get("speaker_slug") and float(c.get("end", 0.0)) >= (total_dur - 20.0)
        }
        prev_session_centroids = tail_session_centroids
        prev_ended_with_kept = bool(keep_slugs) and any(
            c.get("speaker_slug") in keep_slugs
            and (total_dur - float(c.get("end", 0.0))) <= args.keep_actor_gap
            for c in cues
        )

    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    json_files = sorted(
        f for f in CHUNK_DIR.glob("chunk_*.json")
        if CHUNK_NAME_REGEX.match(f"{f.stem}.mp4")
    )
    json_files = json_files[-args.last :] if args.last > 0 else []
    if not json_files:
        print("No chunk sidecars found in segments/.")
        return 0

    scores: dict[str, list[float]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    unassigned = 0

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for t in data.get("transcripts", []):
            spk = t.get("speaker")
            if spk:
                counts[spk] += 1
                sim = t.get("speaker_sim")
                if isinstance(sim, (int, float)):
                    scores[spk].append(float(sim))
            else:
                unassigned += 1

    print(f"Audited {len(json_files)} chunk sidecar(s) in {CHUNK_DIR}:")
    for spk in sorted(counts):
        vals = scores.get(spk, [])
        if vals:
            print(
                f"  {spk:<18} {counts[spk]:>4} cues  "
                f"(min={min(vals):.3f}, med={statistics.median(vals):.3f}, max={max(vals):.3f})"
            )
        else:
            print(f"  {spk:<18} {counts[spk]:>4} cues")
    print(f"  {'Unassigned':<18} {unassigned:>4} cues")
    return 0


def cmd_remove_sample(args: argparse.Namespace) -> int:
    sid = build_identifier(args)
    slug = slugify_actor(args.actor)
    actor_dir = sid.voiceprints_dir / slug
    if not actor_dir.exists():
        raise SystemExit(f"Actor directory not found: {actor_dir}")

    if args.all:
        shutil.rmtree(actor_dir)
        print(f"[Removed] Deleted all voiceprint data for '{args.actor}' ({slug}).")
        return 0

    samples_dir = actor_dir / "samples"
    if not args.sample_id:
        for jf in sorted(samples_dir.glob("*.json")):
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
                print(f"  {jf.stem}  ({rec.get('episodeId')} {rec.get('startSec')}-{rec.get('endSec')}s)  {rec.get('text', '')}")
            except Exception:
                print(f"  {jf.stem}")
        return 0

    target_json = samples_dir / f"{args.sample_id}.json"
    target_wav = samples_dir / f"{args.sample_id}.wav"
    if not target_json.exists() and not target_wav.exists():
        raise SystemExit(f"Sample not found: {args.sample_id}")
    target_json.unlink(missing_ok=True)
    target_wav.unlink(missing_ok=True)

    # Rebuild voiceprint.npy + actor.json from remaining samples
    embs: list[np.ndarray] = []
    summaries: list[dict] = []
    total_speech = 0.0
    total_windows = 0
    shows: list[str] = []
    shows_lower: set[str] = set()
    actor_name = args.actor
    model_name = sid.model_name

    for jf in sorted(samples_dir.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw = d.get("embedding")
        if not isinstance(raw, list) or len(raw) < 32:
            continue
        vec = l2_normalize(np.asarray(raw, dtype=np.float32))
        if not np.all(np.isfinite(vec)):
            continue
        embs.append(vec)
        actor_name = str(d.get("actor") or actor_name)
        model_name = str(d.get("model") or model_name)
        total_speech += float(d.get("speechSecUsed") or 0.0)
        total_windows += int(d.get("windowCount") or 1)
        sh = str(d.get("seriesTitle") or "").strip()
        if sh and sh.lower() not in shows_lower:
            shows_lower.add(sh.lower())
            shows.append(sh)
        summaries.append({k: v for k, v in d.items() if k != "embedding"})

    if not embs:
        (actor_dir / "voiceprint.npy").unlink(missing_ok=True)
        (actor_dir / "actor.json").unlink(missing_ok=True)
        print(f"[Removed] Deleted last sample for '{slug}'; voiceprint cleared.")
        return 0

    prelim = l2_normalize(np.mean(embs, axis=0))
    inliers = [e for e in embs if float(np.dot(e, prelim)) >= 0.35] or embs
    centroid = l2_normalize(np.mean(inliers, axis=0))
    consistency = float(np.mean([float(np.dot(e, centroid)) for e in inliers]))

    _atomic_save_npy(actor_dir / "voiceprint.npy", centroid)
    manifest = {
        "schemaVersion": 1,
        "actor": actor_name,
        "actorSlug": slug,
        "model": model_name,
        "embeddingDim": int(centroid.shape[0]),
        "sampleCount": len(summaries),
        "embeddingWindows": int(total_windows),
        "speechSecUsed": round(total_speech, 2),
        "consistencyScore": round(consistency, 4),
        "shows": shows,
        "centroid": [round(float(x), 6) for x in centroid.tolist()],
        "samples": summaries,
        "updatedAt": _utc_now_iso(),
    }
    _atomic_write_text(actor_dir / "actor.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[Rebuilt] {actor_name}: {len(summaries)} sample(s) remaining (consistency={consistency:.4f}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone CLI for enrolling, verifying, and auditing speaker voiceprints.")
    parser.add_argument("--voiceprints-dir", default=os.getenv("BBAU_VOICEPRINTS_DIR"), help="Voiceprints directory.")
    parser.add_argument("--device", default=os.getenv("BBAU_SPEAKER_DEVICE", "cpu"), choices=["cpu", "cuda"])
    parser.add_argument("--wespeaker-onnx", default=os.getenv("BBAU_WESPEAKER_ONNX"), help="Optional ONNX model path.")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List enrolled speakers and consistency scores.")
    p_list.set_defaults(func=cmd_list)

    p_enroll = sub.add_parser("enroll", help="Enroll a voice sample from a chunk or media file.")
    p_enroll.add_argument("chunk", help="Chunk filename/stem (e.g. chunk_20261211_200500.mp4) or path to any audio/video file.")
    p_enroll.add_argument("actor", help="Housemate/actor display name (e.g. 'John').")
    p_enroll.add_argument("start", help="Start time in seconds or MM:SS(.ms) (e.g. 12.4 or 00:12.4).")
    p_enroll.add_argument("end", help="End time in seconds or MM:SS(.ms) (e.g. 19.8 or 00:19.8).")
    p_enroll.add_argument("--text", default="", help="Optional transcript line for metadata.")
    p_enroll.add_argument("--series", default="BBAU Livestream", help="Series label in sample metadata.")
    p_enroll.add_argument("--reassigned-from", default=None, help="Previous misattributed actor name.")
    p_enroll.add_argument("--original", action="store_true", help="Decode from archived untrimmed chunk instead of segments/.")
    p_enroll.add_argument("--reprocess", action="store_true", help="Re-run full Whisper + NVENC pipeline on this chunk.")
    p_enroll.add_argument("--cut-actor", action="append", default=[], help="Cut-actor list used when --reprocess is set.")
    p_enroll.add_argument("--keep-actor", action="append", default=[], help="Keep-actor list used when --reprocess is set.")
    p_enroll.add_argument("--keep-actor-gap", type=float, default=15.0)
    p_enroll.add_argument("--keep-actor-solo", action="store_true")
    p_enroll.add_argument("--min-sim", type=float, default=0.45)
    p_enroll.add_argument("--margin", type=float, default=0.03)
    p_enroll.add_argument("--merge-gap", type=float, default=6.0)
    p_enroll.add_argument("--no-mute", action="store_true")
    p_enroll.add_argument("--cut-overlap", action="store_true")
    p_enroll.add_argument("--overlap-min-sec", type=float, default=0.6)
    p_enroll.add_argument("--overlap-gap", type=float, default=2.5)
    p_enroll.add_argument("--overlap-threshold", type=float, default=0.50)
    p_enroll.add_argument("--overlap-min-solo", type=float, default=4.0)
    p_enroll.add_argument("--overlap-max-chunk-ratio", type=float, default=0.25)
    p_enroll.set_defaults(func=cmd_enroll)

    p_verify = sub.add_parser("verify", help="Dry-run CPU speaker ID on existing chunk sidecars (no Whisper).")
    p_verify.add_argument("chunks", nargs="*", help="Chunk filename(s)/path(s). Defaults to last --last chunks in segments/.")
    p_verify.add_argument("--last", type=int, default=5, help="Number of recent chunks when none are specified.")
    p_verify.add_argument("--min-sim", type=float, default=0.45)
    p_verify.add_argument("--margin", type=float, default=0.03)
    p_verify.add_argument("--merge-gap", type=float, default=6.0)
    p_verify.add_argument("--cut-actor", action="append", default=[], help="Preview merged cut intervals for these actors.")
    p_verify.add_argument("--keep-actor", action="append", default=[], help="Preview keep-actor cut intervals.")
    p_verify.add_argument("--keep-actor-gap", type=float, default=15.0)
    p_verify.add_argument("--keep-actor-solo", action="store_true")
    p_verify.add_argument("--original", action="store_true", help="Read archived untrimmed MP4/sidecars.")
    p_verify.add_argument("--cut-overlap", action="store_true", help="Preview overlapped-speech cut intervals via OverlapDetector.")
    p_verify.add_argument("--overlap-min-sec", type=float, default=0.6)
    p_verify.add_argument("--overlap-gap", type=float, default=2.5)
    p_verify.add_argument("--overlap-threshold", type=float, default=0.50)
    p_verify.add_argument("--overlap-min-solo", type=float, default=4.0)
    p_verify.add_argument("--overlap-max-chunk-ratio", type=float, default=0.25)
    p_verify.add_argument("--write", action="store_true", help="Overwrite .srt and .json sidecars with updated speaker labels.")
    p_verify.set_defaults(func=cmd_verify)

    p_audit = sub.add_parser("audit", help="Summarize speaker counts and similarity distributions across recent sidecars.")
    p_audit.add_argument("--last", type=int, default=30, help="Number of recent chunk JSONs to inspect.")
    p_audit.set_defaults(func=cmd_audit)

    p_rm = sub.add_parser("remove-sample", help="List or delete enrolled samples and rebuild voiceprint.npy.")
    p_rm.add_argument("actor", help="Actor name or slug.")
    p_rm.add_argument("sample_id", nargs="?", default=None, help="Sample ID to delete (omit to list sample IDs).")
    p_rm.add_argument("--all", action="store_true", help="Delete the entire actor voiceprint directory.")
    p_rm.set_defaults(func=cmd_remove_sample)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())