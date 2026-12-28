#!/usr/bin/env python3
"""
map_studio_moments.py

Maps Gemini / AI Studio scene picks ([L####]-[L####], L####-L####, HH:MM:SS-HH:MM:SS,
or raw Gemini JSON output) directly to `chunk_YYYYMMDD_HHMMSS.mp4:<start_sec>-<end_sec>`
slices for `highlights.py`.

Prefers `dump/line_index.json` written by `find_comedy_candidates.py` for instant,
sub-second, midnight-safe, episode-overlap-safe, neighbor-clamped mapping; falls back
cleanly to scanning `dump/*.txt` + SRTs when no `line_index.json` is present.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

try:
    from media_utils import (
        collect_chunks,
        find_srt_for_clip,
        parse_chunk_start_dt,
        parse_srt_cues,
        probe_media_duration_cached,
    )
    HAS_MEDIA_UTILS = True
except ModuleNotFoundError:
    HAS_MEDIA_UTILS = False

BATCH_LINE_RE = re.compile(
    r"^\[L(\d+)\]\s+(\d{2}):(\d{2}):(\d{2})(?:\s+(.*))?$"
)
HEADER_RE = re.compile(r"^(?:#{1,6})\s*(.+)$")
BOLD_HEADER_RE = re.compile(r"^(?:\d+[.)]\s+|[-*]\s+)?\*\*([^*]+?)\*\*\s*:?\s*$")
LINE_RANGE_RE = re.compile(
    r"`?\[?L(\d+)\]?`?\s*(?:[-–—]+|\bto\b)\s*`?\[?L(\d+)\]?`?"
    r"(?:\s*\(\s*(\d{2}:\d{2}:\d{2})\s*[-–—]\s*(\d{2}:\d{2}:\d{2})\s*\))?",
    re.IGNORECASE,
)
TIME_RANGE_RE = re.compile(
    r"\(?\b(\d{2}:\d{2}:\d{2})\s*[-–—]\s*(\d{2}:\d{2}:\d{2})\b\)?"
)
EPISODE_SCENE_CHUNK_RE = re.compile(r"_ep\d+_\d+\.mp4$", re.IGNORECASE)
GENERIC_FIELD_LABELS = {
    "line",
    "lines",
    "line range",
    "range",
    "time",
    "times",
    "timestamp",
    "timestamps",
    "clip",
    "span",
}


@dataclass
class ChunkSpan:
    name: str
    path: Path | None
    start_dt: datetime
    end_dt: datetime
    duration_sec: float


@dataclass
class BatchLineInfo:
    line_id: int
    hms: str
    text: str
    chunk: str | None = None
    chunk_start: float | None = None
    chunk_end: float | None = None
    wall_dt: datetime | None = None
    end_dt: datetime | None = None
    is_virtual: bool = False


@dataclass
class ParsedMoment:
    order_idx: int
    header: str
    start_line: int | None
    end_line: int | None
    start_hms: str | None
    end_hms: str | None


def _hms_to_seconds(hms: str) -> int | None:
    try:
        h, m, s = (int(x) for x in hms.split(":"))
    except (ValueError, AttributeError):
        return None
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        return None
    return h * 3600 + m * 60 + s


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def _fmt_sec(val: float) -> str:
    txt = f"{val:.2f}".rstrip("0").rstrip(".")
    return txt if txt else "0"


def _is_episode_scene_chunk(name: str) -> bool:
    return bool(EPISODE_SCENE_CHUNK_RE.search(name))


def build_chunk_timeline(prefer_burned: bool = False) -> list[ChunkSpan]:
    if not HAS_MEDIA_UTILS:
        return []
    chunks = collect_chunks(include_burned=True, prefer_burned=prefer_burned)
    spans: list[ChunkSpan] = []
    for path in chunks:
        s_dt = parse_chunk_start_dt(path)
        dur = probe_media_duration_cached(path, default=60.0)
        if dur <= 0.0:
            continue
        spans.append(
            ChunkSpan(
                name=path.name,
                path=path,
                start_dt=s_dt,
                end_dt=s_dt + timedelta(seconds=dur),
                duration_sec=dur,
            )
        )
    spans.sort(key=lambda x: (x.start_dt, x.name))
    return spans


def load_line_index_json(
    index_path: Path,
) -> tuple[dict[int, BatchLineInfo], list[ChunkSpan]]:
    """Loads exact line & chunk mappings produced by find_comedy_candidates.py in playback order."""
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    lines: dict[int, BatchLineInfo] = {}
    chunks: list[ChunkSpan] = []

    for rec in raw.get("chunks") or []:
        s_dt = _parse_iso_dt(rec.get("start_iso"))
        dur = float(rec.get("duration_sec") or 0.0)
        if s_dt is None or dur <= 0.0:
            continue
        e_dt = _parse_iso_dt(rec.get("end_iso")) or (s_dt + timedelta(seconds=dur))
        chunks.append(
            ChunkSpan(
                name=str(rec["chunk"]),
                path=None,
                start_dt=s_dt,
                end_dt=e_dt,
                duration_sec=dur,
            )
        )

    for k, ent in (raw.get("lines") or {}).items():
        lid = int(ent.get("line_id", k))
        w_dt = _parse_iso_dt(ent.get("wall_iso"))
        e_dt = _parse_iso_dt(ent.get("end_iso"))
        if w_dt is not None and e_dt is None:
            e_dt = w_dt + timedelta(seconds=3.0)
        lines[lid] = BatchLineInfo(
            line_id=lid,
            hms=str(ent.get("wall_time") or "00:00:00"),
            text=str(ent.get("text") or ""),
            chunk=ent.get("chunk"),
            chunk_start=float(ent["chunk_start"]) if ent.get("chunk_start") is not None else None,
            chunk_end=float(ent["chunk_end"]) if ent.get("chunk_end") is not None else None,
            wall_dt=w_dt,
            end_dt=e_dt,
            is_virtual=bool(ent.get("is_virtual", False)),
        )

    return lines, chunks


def _resolve_wall_dt_from_hms(
    hms: str,
    chunks: list[ChunkSpan],
    prev_dt: datetime | None = None,
) -> datetime | None:
    if not chunks:
        return None
    sec_of_day = _hms_to_seconds(hms)
    if sec_of_day is None:
        return None
    base_dates = sorted({c.start_dt.date() for c in chunks})
    candidates: list[datetime] = []
    for d in base_dates:
        dt = datetime(d.year, d.month, d.day) + timedelta(seconds=sec_of_day)
        candidates.append(dt)
    last_date = base_dates[-1]
    candidates.append(
        datetime(last_date.year, last_date.month, last_date.day)
        + timedelta(days=1, seconds=sec_of_day)
    )

    def _chunk_distance(dt: datetime) -> float:
        best = float("inf")
        for c in chunks:
            if c.start_dt <= dt <= c.end_dt:
                return 0.0
            dist = min(
                abs((dt - c.start_dt).total_seconds()),
                abs((dt - c.end_dt).total_seconds()),
            )
            if dist < best:
                best = dist
        return best

    ordered = sorted(
        candidates,
        key=lambda dt: (
            _chunk_distance(dt),
            0 if (prev_dt is None or dt >= prev_dt - timedelta(seconds=5)) else 1,
        ),
    )
    return ordered[0]


def load_batch_lines_fallback(
    dump_dir: Path,
    chunks: list[ChunkSpan],
) -> dict[int, BatchLineInfo]:
    """Legacy fallback when dump_dir/line_index.json does not exist."""
    lines: dict[int, BatchLineInfo] = {}
    if not dump_dir.exists():
        return lines

    batch_files = sorted(
        p for p in dump_dir.glob("*.txt")
        if not p.name.startswith("00_system_prompt")
    )
    prev_dt: datetime | None = None
    for bf in batch_files:
        for raw in bf.read_text(encoding="utf-8", errors="replace").splitlines():
            m = BATCH_LINE_RE.match(raw.strip())
            if not m:
                continue
            lid = int(m.group(1))
            hms = f"{m.group(2)}:{m.group(3)}:{m.group(4)}"
            rest = (m.group(5) or "").strip()
            clean_txt = re.sub(
                r"^(?:\[(?:LAUGH|BANTER|RMS|EP\d+)[^\]]*\]\s*)+",
                "",
                rest,
                flags=re.IGNORECASE,
            ).strip()
            w_dt = _resolve_wall_dt_from_hms(hms, chunks, prev_dt=prev_dt)
            if w_dt is not None:
                prev_dt = w_dt
            lines[lid] = BatchLineInfo(
                line_id=lid,
                hms=hms,
                text=clean_txt,
                wall_dt=w_dt,
                is_virtual=(clean_txt == "(non-speech audio reaction)"),
            )

    if not HAS_MEDIA_UTILS:
        for info in lines.values():
            if info.wall_dt is not None:
                info.end_dt = info.wall_dt + timedelta(seconds=3.0)
        return lines

    srt_cache: dict[str, list[tuple[datetime, datetime, str]]] = {}
    for info in lines.values():
        if info.wall_dt is None:
            continue
        for c in chunks:
            if c.path is not None and c.start_dt <= info.wall_dt <= c.end_dt:
                if c.name not in srt_cache:
                    srt_path = find_srt_for_clip(c.path)
                    cues = parse_srt_cues(srt_path) if srt_path else []
                    srt_cache[c.name] = [
                        (
                            c.start_dt + timedelta(seconds=s),
                            c.start_dt + timedelta(seconds=e),
                            " ".join(t.split()),
                        )
                        for s, e, t in cues
                    ]
                best_end: datetime | None = None
                for cs, ce, ct in srt_cache[c.name]:
                    if abs((cs - info.wall_dt).total_seconds()) <= 1.5:
                        if not info.text or info.text == ct or info.text in ct or ct in info.text:
                            best_end = ce
                            break
                        if best_end is None:
                            best_end = ce
                info.end_dt = best_end or (info.wall_dt + timedelta(seconds=3.0))
                break

    return lines


def _clean_inline_title(raw_title: str) -> str:
    t = raw_title.strip()
    t = re.sub(r"^(?:[-*•]+|\d+[a-z]?[.)])\s*", "", t, flags=re.IGNORECASE)
    t = t.replace("**", "")
    t = re.sub(r"(?<!\w)\*([^*\n]+?)\*(?!\w)", r"\1", t)
    t = t.strip(" -–—:|*")
    return t.strip()


def _try_parse_json_moments(text: str) -> list[ParsedMoment] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    items = data.get("scenes") if isinstance(data, dict) else (data if isinstance(data, list) else None)
    if not isinstance(items, list):
        return None

    moments: list[ParsedMoment] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if "start_line" not in item or "end_line" not in item:
            continue
        try:
            s_id = int(item["start_line"])
            e_id = int(item["end_line"])
        except (TypeError, ValueError):
            continue
        cat = str(item.get("category") or "").strip()
        title = str(item.get("title") or "Highlight Moment").strip()
        header = f"{cat}: {title}" if (cat and not title.lower().startswith(cat.lower() + ":")) else title
        moments.append(
            ParsedMoment(
                order_idx=len(moments),
                header=header,
                start_line=s_id,
                end_line=e_id,
                start_hms=None,
                end_hms=None,
            )
        )
    return moments if moments else None


def parse_studio_output(text: str) -> list[ParsedMoment]:
    json_moments = _try_parse_json_moments(text)
    if json_moments is not None:
        return json_moments

    moments: list[ParsedMoment] = []
    cur_header = "Highlight Moment"

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        lm = LINE_RANGE_RE.search(line)
        if lm:
            before = _clean_inline_title(line[: lm.start()])
            header = (
                before
                if (len(before) >= 3 and before.lower() not in GENERIC_FIELD_LABELS)
                else cur_header
            )
            moments.append(
                ParsedMoment(
                    order_idx=len(moments),
                    header=header,
                    start_line=int(lm.group(1)),
                    end_line=int(lm.group(2)),
                    start_hms=lm.group(3),
                    end_hms=lm.group(4),
                )
            )
            continue

        hm = HEADER_RE.match(line)
        if hm:
            cur_header = _clean_inline_title(hm.group(1)) or cur_header
            continue

        tm = TIME_RANGE_RE.search(line)
        if tm:
            before = _clean_inline_title(line[: tm.start()])
            header = (
                before
                if (len(before) >= 3 and before.lower() not in GENERIC_FIELD_LABELS)
                else cur_header
            )
            moments.append(
                ParsedMoment(
                    order_idx=len(moments),
                    header=header,
                    start_line=None,
                    end_line=None,
                    start_hms=tm.group(1),
                    end_hms=tm.group(2),
                )
            )
            continue

        bm = BOLD_HEADER_RE.match(line)
        if bm:
            cleaned = _clean_inline_title(bm.group(1))
            if len(cleaned) >= 3:
                cur_header = cleaned

    return moments


def clamp_pad_to_neighbor_lines(
    s_id: int,
    e_id: int,
    s_dt: datetime,
    e_dt: datetime,
    padded_s: datetime,
    padded_e: datetime,
    real_lines: list[BatchLineInfo],
    real_line_ids: list[int],
    margin_sec: float = 0.15,
) -> tuple[datetime, datetime, bool, bool]:
    """
    Clamps padded wall-clock lead-in/tail boundaries so they stop cleanly before
    the nearest unselected speech line, without ever clipping [s_dt, e_dt].
    Returns `(clamped_s, clamped_e, did_clamp_start, did_clamp_end)`.
    """
    clamped_s = padded_s
    clamped_e = padded_e
    did_clamp_s = False
    did_clamp_e = False
    margin = max(0.0, margin_sec)

    prev_idx = bisect_left(real_line_ids, s_id) - 1
    if prev_idx >= 0:
        prev_ln = real_lines[prev_idx]
        prev_end = prev_ln.end_dt or prev_ln.wall_dt
        if prev_end is not None:
            gap = (s_dt - prev_end).total_seconds()
            if gap <= 0.0:
                lower_bound = s_dt
            else:
                lower_bound = prev_end + timedelta(seconds=min(margin, gap * 0.5))
            if lower_bound > clamped_s:
                clamped_s = lower_bound
                did_clamp_s = True

    next_idx = bisect_right(real_line_ids, e_id)
    if next_idx < len(real_lines):
        next_ln = real_lines[next_idx]
        next_start = next_ln.wall_dt
        if next_start is not None:
            gap = (next_start - e_dt).total_seconds()
            if gap <= 0.0:
                upper_bound = e_dt
            else:
                upper_bound = next_start - timedelta(seconds=min(margin, gap * 0.5))
            if upper_bound < clamped_e:
                clamped_e = upper_bound
                did_clamp_e = True

    return clamped_s, clamped_e, did_clamp_s, did_clamp_e


def resolve_line_pick_to_chunk_window(
    s_info: BatchLineInfo,
    e_info: BatchLineInfo,
    chunks: list[ChunkSpan],
    chunk_order: dict[str, int],
    real_lines: list[BatchLineInfo],
    real_line_ids: list[int],
    pad_before: float,
    pad_after: float,
    margin_sec: float = 0.15,
    clamp_neighbors: bool = True,
) -> tuple[
    tuple[int, float],
    tuple[int, float],
    tuple[int, float],
    tuple[int, float],
    bool,
    bool,
]:
    """
    Resolves [Lstart]-[Lend] directly via `(chunk_idx, sec_in_chunk)` so overlapping
    wall-clock timestamps on inserted `_epNN_XX.mp4` episode scenes never pull in
    duplicate or neighboring chunks.
    """
    idx_s = chunk_order[s_info.chunk]  # type: ignore[index]
    idx_e = chunk_order[e_info.chunk]  # type: ignore[index]
    raw_s_t = float(s_info.chunk_start if s_info.chunk_start is not None else 0.0)
    raw_e_t = float(e_info.chunk_end if e_info.chunk_end is not None else raw_s_t + 3.0)
    if (idx_s, raw_s_t) > (idx_e, raw_e_t):
        s_info, e_info = e_info, s_info
        idx_s, idx_e = idx_e, idx_s
        raw_s_t = float(s_info.chunk_start if s_info.chunk_start is not None else 0.0)
        raw_e_t = float(e_info.chunk_end if e_info.chunk_end is not None else raw_s_t + 3.0)

    cur_s_dur = chunks[idx_s].duration_sec
    cur_e_dur = chunks[idx_e].duration_sec
    raw_s_t = max(0.0, min(cur_s_dur, raw_s_t))
    raw_e_t = max(0.0, min(cur_e_dur, raw_e_t))
    if idx_s == idx_e and raw_e_t <= raw_s_t:
        raw_e_t = min(cur_e_dur, raw_s_t + 2.0)

    margin = max(0.0, margin_sec)
    prev_idx = bisect_left(real_line_ids, s_info.line_id) - 1
    prev_ln = real_lines[prev_idx] if prev_idx >= 0 else None
    next_idx = bisect_right(real_line_ids, e_info.line_id)
    next_ln = real_lines[next_idx] if next_idx < len(real_lines) else None

    # Lead-in pad (never spills across _epNN_XX episode-scene boundaries or non-contiguous gaps)
    start_idx = idx_s
    padded_s = raw_s_t - max(0.0, pad_before)
    did_clamp_s = False
    if (
        clamp_neighbors
        and prev_ln is not None
        and prev_ln.chunk == s_info.chunk
        and prev_ln.chunk_end is not None
    ):
        gap = raw_s_t - prev_ln.chunk_end
        lower = raw_s_t if gap <= 0.0 else prev_ln.chunk_end + min(margin, gap * 0.5)
        if lower > padded_s:
            padded_s = lower
            did_clamp_s = True

    if padded_s < 0.0:
        rem = -padded_s
        can_spill_prev = (
            idx_s > 0
            and not _is_episode_scene_chunk(chunks[idx_s].name)
            and not _is_episode_scene_chunk(chunks[idx_s - 1].name)
            and abs((chunks[idx_s].start_dt - chunks[idx_s - 1].end_dt).total_seconds()) <= 5.0
        )
        if can_spill_prev:
            prev_ch = chunks[idx_s - 1]
            cand_s = max(0.0, prev_ch.duration_sec - rem)
            if (
                clamp_neighbors
                and prev_ln is not None
                and prev_ln.chunk == prev_ch.name
                and prev_ln.chunk_end is not None
            ):
                gap = max(0.0, prev_ch.duration_sec - prev_ln.chunk_end) + raw_s_t
                lower = (
                    prev_ch.duration_sec
                    if gap <= 0.0
                    else min(prev_ch.duration_sec, prev_ln.chunk_end + min(margin, gap * 0.5))
                )
                if lower > cand_s:
                    cand_s = lower
                    did_clamp_s = True
            if (prev_ch.duration_sec - cand_s) >= 0.5:
                start_idx = idx_s - 1
                padded_s = cand_s
            else:
                padded_s = 0.0
        else:
            padded_s = 0.0

    # Tail pad (never spills across _epNN_XX episode-scene boundaries or non-contiguous gaps)
    end_idx = idx_e
    padded_e = raw_e_t + max(0.0, pad_after)
    did_clamp_e = False
    if (
        clamp_neighbors
        and next_ln is not None
        and next_ln.chunk == e_info.chunk
        and next_ln.chunk_start is not None
    ):
        gap = next_ln.chunk_start - raw_e_t
        upper = raw_e_t if gap <= 0.0 else next_ln.chunk_start - min(margin, gap * 0.5)
        if upper < padded_e:
            padded_e = upper
            did_clamp_e = True

    if padded_e > cur_e_dur:
        rem = padded_e - cur_e_dur
        can_spill_next = (
            idx_e + 1 < len(chunks)
            and not _is_episode_scene_chunk(chunks[idx_e].name)
            and not _is_episode_scene_chunk(chunks[idx_e + 1].name)
            and abs((chunks[idx_e + 1].start_dt - chunks[idx_e].end_dt).total_seconds()) <= 5.0
        )
        if can_spill_next:
            next_ch = chunks[idx_e + 1]
            cand_e = min(next_ch.duration_sec, rem)
            if (
                clamp_neighbors
                and next_ln is not None
                and next_ln.chunk == next_ch.name
                and next_ln.chunk_start is not None
            ):
                gap = max(0.0, cur_e_dur - raw_e_t) + next_ln.chunk_start
                upper = (
                    0.0
                    if gap <= 0.0
                    else max(0.0, next_ln.chunk_start - min(margin, gap * 0.5))
                )
                if upper < cand_e:
                    cand_e = upper
                    did_clamp_e = True
            if cand_e >= 0.5:
                end_idx = idx_e + 1
                padded_e = cand_e
            else:
                padded_e = cur_e_dur
        else:
            padded_e = cur_e_dur

    return (
        (idx_s, raw_s_t),
        (idx_e, raw_e_t),
        (start_idx, padded_s),
        (end_idx, padded_e),
        did_clamp_s,
        did_clamp_e,
    )


def _window_to_chunk_slices(
    pad_s: tuple[int, float],
    pad_e: tuple[int, float],
    chunks: list[ChunkSpan],
) -> list[tuple[int, float, float]]:
    s_idx, s_sec = pad_s
    e_idx, e_sec = pad_e
    if s_idx > e_idx:
        return []
    if s_idx == e_idx:
        a = max(0.0, s_sec)
        b = min(chunks[s_idx].duration_sec, e_sec)
        return [(s_idx, a, b)] if b > a else []

    out: list[tuple[int, float, float]] = [
        (s_idx, max(0.0, s_sec), chunks[s_idx].duration_sec)
    ]
    for k in range(s_idx + 1, e_idx):
        out.append((k, 0.0, chunks[k].duration_sec))
    out.append((e_idx, 0.0, min(chunks[e_idx].duration_sec, e_sec)))
    return [(ci, a, b) for ci, a, b in out if b > a]


def _map_wall_interval_to_positions(
    start_dt: datetime,
    end_dt: datetime,
    chunks: list[ChunkSpan],
    min_overlap_sec: float = 0.25,
) -> tuple[tuple[int, float], tuple[int, float]] | None:
    if end_dt <= start_dt:
        end_dt = start_dt + timedelta(seconds=2)

    hits: list[tuple[int, float, float]] = []
    for idx, c in enumerate(chunks):
        ov_s = max(start_dt, c.start_dt)
        ov_e = min(end_dt, c.end_dt)
        if (ov_e - ov_s).total_seconds() < min_overlap_sec:
            continue
        rel_s = max(0.0, (ov_s - c.start_dt).total_seconds())
        rel_e = min(c.duration_sec, (ov_e - c.start_dt).total_seconds())
        if rel_e > rel_s:
            hits.append((idx, rel_s, rel_e))

    if not hits:
        return None
    return (hits[0][0], hits[0][1]), (hits[-1][0], hits[-1][2])


def map_interval_to_chunk_slices(
    start_dt: datetime,
    end_dt: datetime,
    chunks: list[ChunkSpan],
    min_overlap_sec: float = 0.25,
) -> list[str]:
    if end_dt <= start_dt:
        end_dt = start_dt + timedelta(seconds=2)

    slices: list[str] = []
    for c in chunks:
        ov_s = max(start_dt, c.start_dt)
        ov_e = min(end_dt, c.end_dt)
        if (ov_e - ov_s).total_seconds() < min_overlap_sec:
            continue
        rel_s = round(max(0.0, (ov_s - c.start_dt).total_seconds()), 2)
        rel_e = round(min(c.duration_sec, (ov_e - c.start_dt).total_seconds()), 2)
        if rel_e > rel_s:
            slices.append(f"{c.name}:{_fmt_sec(rel_s)}-{_fmt_sec(rel_e)}")
    return slices


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Map AI Studio / Gemini [L####]-[L####], JSON, or HH:MM:SS picks to highlights.py chunk specs."
    )
    ap.add_argument(
        "studio_file",
        type=Path,
        help="Text or JSON file containing pasted AI Studio / Gemini output.",
    )
    ap.add_argument(
        "--dump-dir",
        type=Path,
        default=Path("dump"),
        help="Folder containing line_index.json and/or batch .txt files (default: dump).",
    )
    ap.add_argument(
        "--line-index",
        type=Path,
        default=None,
        help="Optional explicit path to line_index.json (defaults to <dump-dir>/line_index.json).",
    )
    ap.add_argument(
        "-o", "--out",
        type=Path,
        default=Path("studio_moments.txt"),
        help="Output spec file for highlights.py (default: studio_moments.txt).",
    )
    ap.add_argument(
        "--pad-before",
        type=float,
        default=4.0,
        help="Max lead-in pad in seconds before start line/time (default: 4.0; auto-clamped to previous line).",
    )
    ap.add_argument(
        "--pad-after",
        type=float,
        default=5.0,
        help="Max tail pad in seconds after end line/time (default: 5.0; auto-clamped to next line).",
    )
    ap.add_argument(
        "--neighbor-margin",
        type=float,
        default=0.15,
        help="Buffer in seconds kept clear of adjacent unselected lines when clamping padding (default: 0.15).",
    )
    ap.add_argument(
        "--no-neighbor-clamp",
        action="store_true",
        help="Disable stopping --pad-before/--pad-after at adjacent unselected lines.",
    )
    ap.add_argument(
        "--burned",
        action="store_true",
        help="Prefer burned/ chunks when available.",
    )
    ap.add_argument(
        "--keep-input-order",
        action="store_true",
        help="Preserve exact input order instead of sorting chronologically.",
    )
    args = ap.parse_args(argv)

    if not args.studio_file.exists():
        print(f"[Error] File not found: {args.studio_file}", file=sys.stderr)
        return 1

    index_path = args.line_index or (args.dump_dir / "line_index.json")
    batch_lines: dict[int, BatchLineInfo] = {}
    index_chunks: list[ChunkSpan] = []

    if index_path.exists():
        batch_lines, index_chunks = load_line_index_json(index_path)
        print(f"[Index] Loaded {len(batch_lines)} line(s) from {index_path}")

    disk_chunks = build_chunk_timeline(prefer_burned=args.burned)
    if index_chunks:
        # Preserve line_index.json playback order while refreshing exact durations from disk
        disk_map = {c.name: c for c in disk_chunks}
        chunks: list[ChunkSpan] = []
        for ic in index_chunks:
            dc = disk_map.get(ic.name)
            if dc is not None and dc.duration_sec > 0.0:
                chunks.append(
                    ChunkSpan(
                        name=ic.name,
                        path=dc.path,
                        start_dt=ic.start_dt,
                        end_dt=ic.start_dt + timedelta(seconds=dc.duration_sec),
                        duration_sec=dc.duration_sec,
                    )
                )
            else:
                chunks.append(ic)
    else:
        chunks = disk_chunks

    if not chunks:
        print("[Error] No chunks found via media_utils.collect_chunks() or line_index.json.", file=sys.stderr)
        return 1

    if not batch_lines:
        batch_lines = load_batch_lines_fallback(args.dump_dir, chunks)

    chunk_order = {c.name: i for i, c in enumerate(chunks)}
    chunk_offsets: list[float] = []
    acc_dur = 0.0
    for c in chunks:
        chunk_offsets.append(acc_dur)
        acc_dur += c.duration_sec
    total_timeline_sec = acc_dur

    def _pos_to_abs(pos: tuple[int, float]) -> float:
        return chunk_offsets[pos[0]] + pos[1]

    def _abs_to_pos(abs_t: float, prefer_end: bool = False) -> tuple[int, float]:
        t = max(0.0, min(total_timeline_sec, abs_t))
        if prefer_end:
            idx = bisect_left(chunk_offsets, t) - 1
            if idx < 0:
                return (0, 0.0)
            return (idx, min(chunks[idx].duration_sec, max(0.0, t - chunk_offsets[idx])))
        idx = bisect_right(chunk_offsets, t) - 1
        idx = max(0, min(len(chunks) - 1, idx))
        return (idx, min(chunks[idx].duration_sec, max(0.0, t - chunk_offsets[idx])))

    real_lines = sorted(
        (
            ln
            for ln in batch_lines.values()
            if not ln.is_virtual and (ln.wall_dt is not None or ln.chunk is not None)
        ),
        key=lambda x: x.line_id,
    )
    real_line_ids = [ln.line_id for ln in real_lines]

    moments = parse_studio_output(args.studio_file.read_text(encoding="utf-8", errors="replace"))
    if not moments:
        print("[Error] No [L####]-[L####], JSON scenes, or HH:MM:SS - HH:MM:SS ranges found in input.", file=sys.stderr)
        return 1

    # Step 1: Resolve every pick onto (chunk_idx, sec_in_chunk) windows with neighbor clamping
    windows: list[dict] = []
    prev_dt: datetime | None = None
    clamped_start_count = 0
    clamped_end_count = 0

    for m in moments:
        resolved_direct = False
        s_info: BatchLineInfo | None = None
        e_info: BatchLineInfo | None = None

        if m.start_line is not None and m.end_line is not None and batch_lines:
            s_id, e_id = sorted((m.start_line, m.end_line))
            s_info = batch_lines.get(s_id) or min(
                batch_lines.values(), key=lambda x: abs(x.line_id - s_id)
            )
            e_info = batch_lines.get(e_id) or min(
                batch_lines.values(), key=lambda x: abs(x.line_id - e_id)
            )
            if (
                s_info.chunk in chunk_order
                and e_info.chunk in chunk_order
                and s_info.chunk_start is not None
                and e_info.chunk_start is not None
            ):
                raw_s, raw_e, pad_s, pad_e, did_s, did_e = resolve_line_pick_to_chunk_window(
                    s_info,
                    e_info,
                    chunks,
                    chunk_order,
                    real_lines,
                    real_line_ids,
                    pad_before=args.pad_before,
                    pad_after=args.pad_after,
                    margin_sec=args.neighbor_margin,
                    clamp_neighbors=not args.no_neighbor_clamp,
                )
                if did_s:
                    clamped_start_count += 1
                if did_e:
                    clamped_end_count += 1
                if e_info.end_dt or e_info.wall_dt:
                    prev_dt = e_info.end_dt or e_info.wall_dt
                windows.append(
                    {
                        "raw_s": raw_s,
                        "raw_e": raw_e,
                        "pad_s": pad_s,
                        "pad_e": pad_e,
                        "header": m.header,
                    }
                )
                resolved_direct = True

        if resolved_direct:
            continue

        # Fallback path for HH:MM:SS picks or legacy dump/*.txt without line_index.json
        s_dt: datetime | None = None
        e_dt: datetime | None = None
        resolved_s_id: int | None = None
        resolved_e_id: int | None = None

        if s_info is not None and e_info is not None:
            s_dt = s_info.wall_dt
            e_dt = e_info.end_dt or e_info.wall_dt
            resolved_s_id = s_info.line_id
            resolved_e_id = e_info.line_id

        if (s_dt is None or e_dt is None) and m.start_hms and m.end_hms:
            s_dt = _resolve_wall_dt_from_hms(m.start_hms, chunks, prev_dt=prev_dt)
            e_dt = _resolve_wall_dt_from_hms(m.end_hms, chunks, prev_dt=s_dt)

        if s_dt is None or e_dt is None:
            print(f"[Warning] Could not resolve timestamps for: {m.header}")
            continue

        if e_dt < s_dt:
            e_dt += timedelta(days=1)

        prev_dt = e_dt
        padded_s_dt = s_dt - timedelta(seconds=args.pad_before)
        padded_e_dt = e_dt + timedelta(seconds=args.pad_after)

        if (
            not args.no_neighbor_clamp
            and resolved_s_id is not None
            and resolved_e_id is not None
            and real_lines
        ):
            padded_s_dt, padded_e_dt, did_s, did_e = clamp_pad_to_neighbor_lines(
                resolved_s_id,
                resolved_e_id,
                s_dt,
                e_dt,
                padded_s_dt,
                padded_e_dt,
                real_lines,
                real_line_ids,
                margin_sec=args.neighbor_margin,
            )
            if did_s:
                clamped_start_count += 1
            if did_e:
                clamped_end_count += 1

        pad_pos = _map_wall_interval_to_positions(padded_s_dt, padded_e_dt, chunks, min_overlap_sec=1.5)
        if pad_pos is None:
            pad_pos = _map_wall_interval_to_positions(padded_s_dt, padded_e_dt, chunks, min_overlap_sec=0.25)
        if pad_pos is None:
            print(f"[Warning] No overlapping chunks found for: {m.header} ({padded_s_dt} - {padded_e_dt})")
            continue

        raw_pos = _map_wall_interval_to_positions(s_dt, e_dt, chunks, min_overlap_sec=0.05) or pad_pos
        windows.append(
            {
                "raw_s": raw_pos[0],
                "raw_e": raw_pos[1],
                "pad_s": pad_pos[0],
                "pad_e": pad_pos[1],
                "header": m.header,
            }
        )

    if not args.no_neighbor_clamp and (clamped_start_count or clamped_end_count):
        print(
            f"[Clamp] Clamped {clamped_start_count} lead-in and {clamped_end_count} tail pad(s) "
            f"to adjacent unselected lines (margin={args.neighbor_margin:.2f}s)."
        )

    if not args.keep_input_order:
        windows.sort(key=lambda w: w["raw_s"])

    # Step 2: Split overlapping padded boundaries between adjacent forward-ordered moments
    for i in range(len(windows) - 1):
        w1, w2 = windows[i], windows[i + 1]
        if w2["raw_s"] < w1["raw_s"]:
            continue
        pad_s1_abs = _pos_to_abs(w1["pad_s"])
        pad_e1_abs = _pos_to_abs(w1["pad_e"])
        pad_s2_abs = _pos_to_abs(w2["pad_s"])
        pad_e2_abs = _pos_to_abs(w2["pad_e"])
        if pad_s2_abs < pad_e1_abs:
            raw_e1_abs = _pos_to_abs(w1["raw_e"])
            raw_s2_abs = _pos_to_abs(w2["raw_s"])
            if raw_e1_abs <= raw_s2_abs:
                mid_abs = (raw_e1_abs + raw_s2_abs) / 2.0
            else:
                mid_abs = max(
                    pad_s1_abs + 1.0,
                    min(pad_e2_abs - 1.0, (pad_s2_abs + pad_e1_abs) / 2.0),
                )
            w1["pad_e"] = _abs_to_pos(mid_abs, prefer_end=True)
            w2["pad_s"] = _abs_to_pos(mid_abs, prefer_end=False)

    # Step 3: Emit chunk slices, enforce monotonic playback when sorted, merge consecutive identical headers
    grouped: list[tuple[str, list[tuple[str, float, float]]]] = []
    last_chunk_idx: int | None = None
    last_end_sec: float = 0.0

    for w in windows:
        raw_slices = _window_to_chunk_slices(w["pad_s"], w["pad_e"], chunks)
        if not raw_slices:
            print(f"[Warning] No valid chunk slices for: {w['header']}")
            continue

        parsed_slices: list[tuple[str, float, float]] = []
        for c_idx, s_sec, e_sec in raw_slices:
            if not args.keep_input_order and last_chunk_idx is not None:
                if c_idx < last_chunk_idx:
                    continue
                if c_idx == last_chunk_idx and s_sec < last_end_sec:
                    s_sec = last_end_sec
            s_sec = round(s_sec, 2)
            e_sec = round(e_sec, 2)
            if (e_sec - s_sec) < 0.5:
                continue
            parsed_slices.append((chunks[c_idx].name, s_sec, e_sec))
            if not args.keep_input_order:
                last_chunk_idx = c_idx
                last_end_sec = e_sec

        if not parsed_slices:
            continue

        header = w["header"]
        if grouped and grouped[-1][0] == header:
            grouped[-1][1].extend(parsed_slices)
        else:
            grouped.append((header, parsed_slices))

    out_lines: list[str] = [
        f"# Generated by map_studio_moments.py on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"# Usage: python highlights.py --file {args.out.name} --dry-run",
        "",
    ]
    total_slices = 0
    for header, slices in grouped:
        out_lines.append(f"# {header}")
        out_lines.extend(f"{c}:{_fmt_sec(s)}-{_fmt_sec(e)}" for c, s, e in slices)
        out_lines.append("")
        total_slices += len(slices)

    args.out.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
    print(f"[Done] Mapped {len(grouped)} chapter(s) ({total_slices} chunk slice(s)) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())