#!/usr/bin/env python3
"""
Merge processed livestream chunks into duration-targeted batch files via trimmer.py.

Examples:
    python merge.py --out-dir ./bb --target-min 240
    python merge.py -o /path/to/NotInEpisode --target-min 180 --dry-run
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import media_utils
import trimmer

DEFAULT_TARGET_MIN = 240.0
DEFAULT_CHUNK_DURATION_SEC = 60.0
DEFAULT_MANIFEST_NAME = ".merged_plain_chunks.json"


def _positive_finite_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a number, got {raw!r}.") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"Value must be finite and > 0, got {raw!r}.")
    return val


def _safe_duration(path: Path, default: float = DEFAULT_CHUNK_DURATION_SEC) -> float:
    dur = media_utils.probe_media_duration_cached(path, default=default)
    if dur is None or not math.isfinite(dur) or dur <= 0.0:
        return default
    return float(dur)


def build_buckets(
    chunks: list[Path],
    target_sec: float,
    default_chunk_sec: float = DEFAULT_CHUNK_DURATION_SEC,
) -> tuple[list[int], list[float]]:
    """Groups contiguous chunks into duration-capped buckets."""
    bucket_sizes: list[int] = []
    bucket_durs: list[float] = []
    cur_count = 0
    cur_dur = 0.0

    for p in chunks:
        d = _safe_duration(p, default=default_chunk_sec)
        if cur_count > 0 and (cur_dur + d) > target_sec:
            bucket_sizes.append(cur_count)
            bucket_durs.append(cur_dur)
            cur_count = 0
            cur_dur = 0.0
        cur_count += 1
        cur_dur += d

    if cur_count > 0:
        bucket_sizes.append(cur_count)
        bucket_durs.append(cur_dur)

    return bucket_sizes, bucket_durs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge pending processed chunks into target-length batches using trimmer.py."
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=media_utils.MERGED_DIR,
        help=f"Output directory for merged files and manifest (default: {media_utils.MERGED_DIR}).",
    )
    parser.add_argument(
        "--target-min",
        type=_positive_finite_float,
        default=DEFAULT_TARGET_MIN,
        help=f"Target max duration per merged part in minutes, > 0 (default: {DEFAULT_TARGET_MIN:g}).",
    )
    parser.add_argument(
        "--include-burned",
        action="store_true",
        help="Include burned/ chunks when collecting pending chunks.",
    )
    parser.add_argument(
        "--strict-res",
        action="store_true",
        help="Disable mixed-resolution merging (sets allow_mixed_res=False).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and print merge buckets without creating output files or calling FFmpeg.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir.expanduser()
    target_sec = args.target_min * 60.0

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    trimmer.MERGED_DIR = out_dir
    trimmer.MERGED_PLAIN_MANIFEST = out_dir / DEFAULT_MANIFEST_NAME
    trimmer.load_existing_index()
    trimmer.producers_done_event.set()

    already_merged = trimmer.merged_plain_chunks
    processed = trimmer.processed_chunks

    all_chunks = media_utils.collect_chunks(include_burned=args.include_burned)
    pending: list[Path] = []
    skipped_unprocessed: Path | None = None
    unprocessed_remaining = 0

    for idx, p in enumerate(all_chunks):
        if p.name in already_merged:
            continue
        if p.name not in processed:
            skipped_unprocessed = p
            unprocessed_remaining = sum(
                1 for rem in all_chunks[idx:] if rem.name not in already_merged
            )
            break
        pending.append(p)

    if skipped_unprocessed is not None:
        print(
            f"[Warning] Stopping contiguous scan at unprocessed chunk '{skipped_unprocessed.name}' "
            f"({unprocessed_remaining} subsequent unmerged chunk(s) not included)."
        )

    if not pending:
        print("No pending processed chunks to merge.")
        return 0

    bucket_sizes, bucket_durs = build_buckets(pending, target_sec=target_sec)
    total_min = sum(bucket_durs) / 60.0
    print(
        f"Merging {len(pending)} chunk(s) (~{total_min:.1f} min) into "
        f"{len(bucket_sizes)} part(s): {bucket_sizes} -> {out_dir}"
    )

    if args.dry_run:
        for idx, (n, dur) in enumerate(zip(bucket_sizes, bucket_durs), start=1):
            print(f"  [Dry-run] Part {idx}/{len(bucket_sizes)}: {n} chunk(s), ~{dur / 60.0:.1f} min")
        return 0

    allow_mixed_res = not args.strict_res
    for idx, n in enumerate(bucket_sizes, start=1):
        with trimmer.merge_lock:
            out = trimmer._merge_chunk_batch_locked(
                batch_size=n,
                from_burned=False,
                flush_partial=True,
                allow_mixed_res=allow_mixed_res,
            )
        if out is None:
            print(f"[Error] Stopped on part {idx}/{len(bucket_sizes)}")
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())