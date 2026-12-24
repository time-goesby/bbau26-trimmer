import os
import sys
import math
import shutil
import argparse
from pathlib import Path
from datetime import datetime, timedelta

from media_utils import (
    FFMPEG_INGEST_BIN,
    CHUNK_DIR,
    BURNED_DIR,
    MERGED_DIR,
    MUTE_DIR,
    TRIM_DIR,
    AD_TRIM_DIR,
    CHUNK_NAME_REGEX,
    MAX_COPY_KEYFRAME_DELTA_SEC,
    MediaSlice as HighlightClip,
    parse_chunk_start_dt,
    probe_media_duration_cached,
    probe_audio_sample_rate,
    probe_keyframe_deltas_cached,
    probe_stream_signature_cached,
    batch_specs_copy_compatible,
    find_srt_for_clip,
    build_concat_srt,
    group_chapter_spans,
    build_ffmeta_chapters,
    encode_and_concat_hybrid,
    concat_files_copy,
    run_managed_subprocess,
)

MIN_SLICE_SEC = 0.5


def _probe_duration_safe(path: Path, default: float = 0.0) -> float:
    dur = probe_media_duration_cached(path, default=default)
    if dur is None or not math.isfinite(dur) or dur < 0.0:
        return default
    return float(dur)

ARCHIVE_DIRS: dict[str, Path] = {
    "mute": MUTE_DIR,
    "trim": TRIM_DIR,
    "ad_trim": AD_TRIM_DIR,
}


def get_search_dirs(prefer_burned: bool = False) -> list[Path]:
    # Excludes MUTE_DIR and AD_DIR so relocated mute/ad chunks aren't pulled into reels
    if prefer_burned:
        return [BURNED_DIR, CHUNK_DIR]
    return [CHUNK_DIR, BURNED_DIR]


def find_chunk_file(chunk_name: str, prefer_burned: bool = False) -> Path | None:
    for folder in get_search_dirs(prefer_burned=prefer_burned):
        candidate = folder / chunk_name
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def collect_all_chunks(prefer_burned: bool = False) -> list[Path]:
    seen: set[str] = set()
    found: list[Path] = []
    for folder in get_search_dirs(prefer_burned=prefer_burned):
        if not folder.exists():
            continue
        for p in sorted(folder.glob("chunk_*.mp4"), key=lambda x: x.name):
            if p.name not in seen and CHUNK_NAME_REGEX.match(p.name) and p.stat().st_size > 0:
                seen.add(p.name)
                found.append(p)
    found.sort(key=lambda p: p.name)
    return found


def infer_default_date(chunks: list[Path]) -> str:
    if chunks:
        m = CHUNK_NAME_REGEX.match(chunks[-1].name)
        if m:
            return m.group(1)[:8]
    return datetime.now().strftime("%Y%m%d")


def parse_hms_to_dt(date_str: str, time_str: str) -> datetime:
    parts = [int(x) for x in time_str.strip().split(":")]
    if len(parts) == 2:
        h, m, s = parts[0], parts[1], 0
    elif len(parts) == 3:
        h, m, s = parts[0], parts[1], parts[2]
    else:
        raise ValueError(f"Invalid time format '{time_str}' (expected HH:MM or HH:MM:SS)")
    base = datetime.strptime(date_str, "%Y%m%d")
    return base.replace(hour=h, minute=m, second=s)


def parse_highlight_spec(
    spec: str,
    all_chunks: list[Path],
    default_date: str,
    prefer_burned: bool = False,
    section: str = "",
) -> list[HighlightClip]:
    raw = spec.strip()
    if not raw or raw.startswith("#"):
        return []

    code_part = raw.split("#", 1)[0].strip()
    if not code_part:
        return []

    archive_prefix: str | None = None
    chunk_spec = code_part
    if "/" in code_part:
        maybe_prefix, rest = code_part.split("/", 1)
        if maybe_prefix in ARCHIVE_DIRS and rest.startswith("chunk_"):
            archive_prefix = maybe_prefix
            chunk_spec = rest

    if chunk_spec.startswith("chunk_"):
        parts = chunk_spec.split(":", 1)
        chunk_name = parts[0].strip()
        slice_bounds: tuple[float, float] | None = None
        if len(parts) > 1 and parts[1].strip():
            try:
                s_str, e_str = parts[1].split("-", 1)
                slice_bounds = (float(s_str), float(e_str))
            except ValueError:
                print(f"[Warning] Invalid chunk slice '{code_part}' (expected chunk_...mp4:start-end); skipping.")
                return []

        if archive_prefix is not None:
            cand = ARCHIVE_DIRS[archive_prefix] / chunk_name
            src = cand if (cand.exists() and cand.stat().st_size > 0) else None
            min_dur = 0.25
        else:
            src = find_chunk_file(chunk_name, prefer_burned=prefer_burned)
            min_dur = MIN_SLICE_SEC

        if not src:
            print(f"[Warning] Chunk not found: {code_part}")
            return []
        total_dur = _probe_duration_safe(src)
        if slice_bounds is None:
            if total_dur < min_dur:
                return []
            return [
                HighlightClip(
                    src_mp4=src,
                    start_sec=0.0,
                    duration_sec=total_dur,
                    label=section or code_part,
                    section="",
                )
            ]
        raw_start, raw_end = slice_bounds
        if not (math.isfinite(raw_start) and math.isfinite(raw_end)):
            print(f"[Warning] Non-finite chunk range '{code_part}'; skipping.")
            return []
        if raw_end <= raw_start:
            print(f"[Warning] Inverted or zero-length chunk range '{code_part}'; skipping.")
            return []
        start_s = max(0.0, raw_start)
        end_s = min(total_dur, raw_end)
        if (end_s - start_s) < min_dur:
            return []
        return [
            HighlightClip(
                src_mp4=src,
                start_sec=start_s,
                duration_sec=end_s - start_s,
                label=section or code_part,
                section="",
            )
        ]

    date_prefix = default_date
    time_part = code_part
    if len(code_part) > 9 and code_part[:8].isdigit() and code_part[8] == ":":
        date_prefix, time_part = code_part[:8], code_part[9:]

    if "-" not in time_part:
        raise ValueError(f"Invalid range '{code_part}' (missing '-' between start and end)")

    start_str, end_str = [t.strip() for t in time_part.split("-", 1)]
    win_start = parse_hms_to_dt(date_prefix, start_str)
    win_end = parse_hms_to_dt(date_prefix, end_str)
    if win_end == win_start:
        print(f"[Warning] Zero-length time range '{code_part}'; skipping.")
        return []
    if win_end < win_start:
        win_end += timedelta(days=1)

    clips: list[HighlightClip] = []
    for p in all_chunks:
        c_start = parse_chunk_start_dt(p)
        c_dur = _probe_duration_safe(p)
        c_end = c_start + timedelta(seconds=c_dur)

        ov_start = max(win_start, c_start)
        ov_end = min(win_end, c_end)
        if ov_end > ov_start:
            rel_start = (ov_start - c_start).total_seconds()
            rel_dur = (ov_end - ov_start).total_seconds()
            if rel_dur >= MIN_SLICE_SEC:
                clips.append(
                    HighlightClip(
                        src_mp4=p,
                        start_sec=rel_start,
                        duration_sec=rel_dur,
                        label=code_part,
                        section=section,
                    )
                )

    if not clips:
        print(f"[Warning] No overlapping chunks found for range: {code_part}")
    return clips


def parse_lines_with_sections(lines: list[str]) -> list[tuple[str, str]]:
    """Returns `(line_text, active_section)` pairs while tracking `#` comment headers."""
    items: list[tuple[str, str]] = []
    current_section = ""
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            header = stripped.lstrip("#").strip()
            if header:
                current_section = header
            continue
        items.append((raw_line, current_section))
    return items


def _clip_resolution(sl: HighlightClip) -> tuple[int, int] | None:
    sig = probe_stream_signature_cached(sl.src_mp4)
    if sig and sig[0] and sig[0][2] and sig[0][3]:
        return (int(sig[0][2]), int(sig[0][3]))
    return None


def _is_full_file_slice(sl: HighlightClip) -> bool:
    file_dur = _probe_duration_safe(sl.src_mp4, default=0.0)
    return (
        sl.start_sec <= 0.001
        and file_dur > 0.0
        and abs(sl.duration_sec - file_dur) <= 0.15
    )


def _can_direct_copy_batch(clips: list[HighlightClip]) -> bool:
    """True when every clip is an untouched full chunk sharing copy-compatible streams."""
    if not clips or not all(_is_full_file_slice(c) for c in clips):
        return False
    paths = [c.src_mp4 for c in clips]
    if len(paths) == 1:
        return True
    sig_set = {probe_stream_signature_cached(p) for p in paths}
    if None in sig_set or len(sig_set) != 1:
        return False
    for p in paths:
        deltas = probe_keyframe_deltas_cached(p)
        if not deltas or max(deltas) > MAX_COPY_KEYFRAME_DELTA_SEC:
            return False
    return batch_specs_copy_compatible(paths)


def partition_clip_batches(
    clips: list[HighlightClip],
    batch_size: int | None,
    allow_mixed_res: bool = False,
) -> list[list[HighlightClip]]:
    if not clips:
        return []
    if batch_size is None:
        return [clips]

    batches: list[list[HighlightClip]] = []
    cur_batch: list[HighlightClip] = []
    cur_res: tuple[int, int] | None = None

    for sl in clips:
        res = _clip_resolution(sl) if not allow_mixed_res else None
        res_changed = (
            not allow_mixed_res
            and cur_batch
            and cur_res is not None
            and res is not None
            and res != cur_res
        )
        if cur_batch and (len(cur_batch) >= batch_size or res_changed):
            batches.append(cur_batch)
            cur_batch = []
            cur_res = None

        cur_batch.append(sl)
        if cur_res is None and res is not None:
            cur_res = res

    if cur_batch:
        batches.append(cur_batch)
    return batches


def _mux_mkv_softsubs_and_chapters(
    video_mp4: Path,
    srt_path: Path,
    meta_path: Path | None,
    out_mkv: Path,
) -> bool:
    cmd = [
        FFMPEG_INGEST_BIN, "-y", "-nostdin", "-loglevel", "error",
        "-i", str(video_mp4),
    ]
    next_idx = 1

    has_subs = srt_path.exists() and srt_path.stat().st_size > 0
    sub_idx: int | None = None
    if has_subs:
        cmd += ["-i", str(srt_path)]
        sub_idx = next_idx
        next_idx += 1

    has_meta = meta_path is not None and meta_path.exists() and meta_path.stat().st_size > 0
    meta_idx: int | None = None
    if has_meta:
        cmd += ["-f", "ffmetadata", "-i", str(meta_path)]
        meta_idx = next_idx
        next_idx += 1

    cmd += ["-map", "0:v", "-map", "0:a?", "-c:v", "copy", "-c:a", "copy"]
    if sub_idx is not None:
        cmd += ["-map", f"{sub_idx}:s", "-c:s", "srt", "-metadata:s:s:0", "language=eng"]
    if meta_idx is not None:
        cmd += ["-map_metadata", str(meta_idx)]

    cmd.append(str(out_mkv))

    rc, err_msg = run_managed_subprocess(cmd, timeout=300, label="MKV Mux")
    if rc != 0 or not out_mkv.exists() or out_mkv.stat().st_size == 0:
        print(f"[MKV Mux Error] {err_msg}")
        out_mkv.unlink(missing_ok=True)
        return False
    return True


def build_highlights(
    clips: list[HighlightClip],
    out_name: str | None = None,
    cq: int = 21,
    preset: str = "p1",
) -> Path | None:
    if not clips:
        print("[Highlights] Nothing to merge.")
        return None

    MERGED_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_name = out_name or f"highlights_{stamp}.mkv"
    stem = Path(raw_name).stem
    final_mkv = MERGED_DIR / f"{stem}.mkv"
    final_srt = MERGED_DIR / f"{stem}.srt"
    tmp_mkv = MERGED_DIR / f".{stem}.tmp.mkv"

    total_sec = sum(c.duration_sec for c in clips)
    print(f"[Highlights] Merging {len(clips)} segment(s) (~{total_sec:.1f}s total) -> {final_mkv.name}")

    cue_count = build_concat_srt(clips, final_srt)
    print(f"[Highlights] Sliced {cue_count} subtitle cue(s) -> {final_srt.name}")

    tmp_dir = MERGED_DIR / f".hl_{stem}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chapters_meta = tmp_dir / "chapters.ffmeta"
    chapter_count = build_ffmeta_chapters(clips, chapters_meta)
    print(f"[Highlights] Built {chapter_count} chapter(s)")

    try:
        reel_mp4 = tmp_dir / "reel.mp4"
        if _can_direct_copy_batch(clips):
            audio_rate = probe_audio_sample_rate(clips[0].src_mp4, default_rate=48000)
            ok = concat_files_copy(
                [c.src_mp4 for c in clips],
                reel_mp4,
                timeout=300,
                label="Highlights Copy",
                sync_audio=(len(clips) > 1),
                audio_rate=audio_rate,
            )
            mode_label = "copy+resync-audio" if len(clips) > 1 else "copy"
        else:
            ok, n_copy, n_enc = encode_and_concat_hybrid(
                clips,
                reel_mp4,
                cq=cq,
                preset=preset,
                on_batch_progress=lambda batch_num, count: print(
                    f"[Highlights] Encoding run {batch_num} ({count} clips)..."
                ),
                label="Highlights Hybrid",
                sync_audio=True,
            )
            mode_label = f"hybrid: {n_copy} copy + {n_enc} nvenc"

        if not ok:
            return None

        if not _mux_mkv_softsubs_and_chapters(reel_mp4, final_srt, chapters_meta, tmp_mkv):
            return None

        tmp_mkv.replace(final_mkv)
        print(f"[Highlights] Saved {final_mkv} ({mode_label})")
        return final_mkv
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_highlights_batched(
    clips: list[HighlightClip],
    batch_size: int | None = None,
    allow_mixed_res: bool = False,
    out_name: str | None = None,
    cq: int = 21,
    preset: str = "p1",
) -> tuple[list[Path], int]:
    batches = partition_clip_batches(
        clips,
        batch_size=batch_size,
        allow_mixed_res=allow_mixed_res,
    )
    if not batches:
        print("[Highlights] Nothing to merge.")
        return [], 0

    if batch_size is None:
        out = build_highlights(batches[0], out_name=out_name, cq=cq, preset=preset)
        return ([out] if out else []), 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_stem = Path(out_name).stem if out_name else f"highlights_{stamp}"
    pad_w = max(2, len(str(len(batches))))
    outputs: list[Path] = []
    print(f"[Highlights] Splitting {len(clips)} clip(s) into {len(batches)} batch(es) (batch_size={batch_size}).")
    for idx, grp in enumerate(batches, start=1):
        part_name = f"{base_stem}_part{idx:0{pad_w}d}.mkv"
        out = build_highlights(grp, out_name=part_name, cq=cq, preset=preset)
        if not out:
            print(f"[Highlights Error] Aborted on batch {idx}/{len(batches)} ({part_name}).")
            return outputs, len(batches)
        outputs.append(out)
    return outputs, len(batches)


def main():
    parser = argparse.ArgumentParser(
        description="Merge notable stream moments or chunk ranges with soft subs and chapters into bb/."
    )
    parser.add_argument(
        "--merge",
        nargs="*",
        default=[],
        metavar="SPEC",
        help="Time ranges ('01:38:00-02:29:12', '20261123:08:48-09:10') or chunk specs ('chunk_...mp4:10-45').",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Optional text file with one range/chunk spec per line (# comments supported).",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Default YYYYMMDD date for HH:MM[:SS] ranges (defaults to latest chunk date).",
    )
    parser.add_argument(
        "--burned",
        action="store_true",
        help="Prefer burned/ chunks over plain segments/ when both exist.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="Split output into multiple partNN.mkv files of up to N clips each (auto-splits on resolution changes unless --allow-mixed-res is set).",
    )
    parser.add_argument(
        "--allow-mixed-res",
        action="store_true",
        help="Allow mixed resolutions inside the same --batch-size output file.",
    )
    parser.add_argument(
        "-o", "--out",
        default=None,
        help="Output filename inside bb/ (default: highlights_YYYYMMDD_HHMMSS.mkv; adds _partNN when --batch-size is set).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print matched chunks, SRTs, chapters, and slice offsets without running FFmpeg.",
    )
    args = parser.parse_args()

    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    spec_items: list[tuple[str, str]] = []
    if args.file:
        if not args.file.exists():
            print(f"[Error] Spec file not found: {args.file}")
            sys.exit(1)
        spec_items.extend(parse_lines_with_sections(args.file.read_text(encoding="utf-8").splitlines()))
    for inline_spec in args.merge:
        spec_items.append((inline_spec, ""))

    if not spec_items:
        parser.error("Provide at least one range via --merge or --file.")

    all_chunks = collect_all_chunks(prefer_burned=args.burned)
    default_date = args.date or infer_default_date(all_chunks)

    clips: list[HighlightClip] = []
    for spec, section in spec_items:
        clips.extend(
            parse_highlight_spec(
                spec,
                all_chunks=all_chunks,
                default_date=default_date,
                prefer_burned=args.burned,
                section=section,
            )
        )

    if args.dry_run:
        if args.batch_size is not None:
            batches = partition_clip_batches(
                clips,
                batch_size=args.batch_size,
                allow_mixed_res=args.allow_mixed_res,
            )
            base_stem = Path(args.out).stem if args.out else "highlights"
            pad_w = max(2, len(str(len(batches))))
            for b_idx, grp in enumerate(batches, start=1):
                part_name = f"{base_stem}_part{b_idx:0{pad_w}d}.mkv"
                dur_s = sum(c.duration_sec for c in grp)
                res = _clip_resolution(grp[0])
                res_str = f"{res[0]}x{res[1]}" if res else "unknown"
                full_cnt = sum(1 for c in grp if _is_full_file_slice(c))
                mode = "direct-copy" if _can_direct_copy_batch(grp) else f"hybrid ({full_cnt}/{len(grp)} full)"
                print(
                    f"=== Batch {b_idx:0{pad_w}d}/{len(batches)} -> {part_name}  "
                    f"clips={len(grp)}  dur={dur_s:.1f}s ({dur_s / 60.0:.1f}m)  res={res_str}  mode={mode} ==="
                )
                print(f"  Span: {grp[0].src_mp4.name} -> {grp[-1].src_mp4.name}")
                for s_ms, e_ms, title in group_chapter_spans(grp):
                    print(f"  ch {s_ms / 1000.0:7.2f}s -> {e_ms / 1000.0:7.2f}s : {title}")
            print(
                f"Total batches: {len(batches)}, total clips: {len(clips)}, "
                f"total duration: {sum(c.duration_sec for c in clips):.1f}s"
            )
            return

        cursor_s = 0.0
        for c in clips:
            srt_p = find_srt_for_clip(c.src_mp4)
            srt_label = srt_p.name if srt_p else "NONE"
            ch_title = f"{c.section} - {c.label}" if c.section else (c.label or "Cut")
            print(
                f"[{cursor_s:7.2f}s -> {cursor_s + c.duration_sec:7.2f}s]  "
                f"{c.src_mp4.parent.name}/{c.src_mp4.name}  "
                f"start={c.start_sec:.2f}s  dur={c.duration_sec:.2f}s  srt={srt_label}  ch='{ch_title}'"
            )
            cursor_s += c.duration_sec

        spans = group_chapter_spans(clips)
        print(f"Chapters ({len(spans)}):")
        for s_ms, e_ms, title in spans:
            print(f"  {s_ms / 1000.0:7.2f}s -> {e_ms / 1000.0:7.2f}s : {title}")

        print(f"Total clips: {len(clips)}, total duration: {sum(c.duration_sec for c in clips):.1f}s")
        return

    outputs, expected = build_highlights_batched(
        clips,
        batch_size=args.batch_size,
        allow_mixed_res=args.allow_mixed_res,
        out_name=args.out,
    )
    sys.exit(0 if (outputs and len(outputs) == expected) else 1)


if __name__ == "__main__":
    main()