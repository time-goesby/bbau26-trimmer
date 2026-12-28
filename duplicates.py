#!/usr/bin/env python3
"""
Detect duplicated episode-vs-livestream scenes inside a trimmed highlights SRT/VTT.
Strips [Speaker] tags before matching and groups chronological line matches into scene blocks.
"""

import argparse
import csv
import json
import re
import subprocess
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

try:
    from rapidfuzz import fuzz

    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False

TIME_RE = re.compile(
    r"(?:(\d{1,3}):)?(\d{2}):(\d{2})[,.](\d{3})"
    r"\s*-->\s*"
    r"(?:(\d{1,3}):)?(\d{2}):(\d{2})[,.](\d{3})"
)
MEDIAINFO_CHAP_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*:\s*(.+)$")
# Strip HTML tags <...>, ASS tags {...}, and diarization speaker tags [...]
TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}|\[[^\]]+\]")
APOSTROPHE_RE = re.compile(r"['’]")
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
SPACE_RE = re.compile(r"\s+")

# Common generic filler words that shouldn't carry a match on their own
STOPWORDS = {
    "a", "an", "and", "are", "be", "but", "do", "dont", "for", "go", "got",
    "have", "he", "her", "him", "i", "im", "in", "is", "it", "its", "just",
    "know", "like", "me", "my", "no", "not", "of", "oh", "ok", "okay", "on",
    "or", "really", "right", "she", "so", "that", "thats", "the", "then",
    "there", "they", "this", "to", "um", "uh", "was", "we", "well", "what",
    "with", "yeah", "yes", "you", "your", "youre",
}

SPEAKER_BRACKET_RE = re.compile(r"\[([^\]]{1,32})\]")
PA_PREFIX_RE = re.compile(r"^(?:this is big brother|housemates)\b[\s,.:;-]*", re.IGNORECASE)

SPELLING_CANONICAL_MAP = {
    "centimetre": "centimeter", "centimetres": "centimeters",
    "metre": "meter", "metres": "meters",
    "kilometre": "kilometer", "kilometres": "kilometers",
    "colour": "color", "colours": "colors", "coloured": "colored",
    "favourite": "favorite", "favourites": "favorites",
    "behaviour": "behavior", "behaviours": "behaviors",
    "rumour": "rumor", "rumours": "rumors",
    "humour": "humor", "honour": "honor",
    "neighbour": "neighbor", "neighbours": "neighbors",
    "centre": "center", "centres": "centers", "theatre": "theater",
    "realise": "realize", "realised": "realized", "realising": "realizing",
    "apologise": "apologize", "apologised": "apologized", "apologising": "apologizing",
    "organise": "organize", "organised": "organized",
    "recognise": "recognize", "recognised": "recognized",
    "travelling": "traveling", "cancelled": "canceled",
    "defence": "defense", "offence": "offense",
    "practise": "practice", "licence": "license",
}

NUMBER_WORD_MAP = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
}
TENS_WORDS = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
ONES_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
MULTIPLIER_WORDS = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
ONE_PRONOUN_PREFIXES = {
    "no", "some", "any", "every", "that", "this", "the", "which",
    "another", "each", "either", "neither", "only", "someone", "anyone", "everyone",
}
GENERIC_SPEAKER_ROLES = {
    "big brother", "bb", "narrator", "announcer", "audience",
    "housemates", "housemate", "all", "others", "man", "woman", "unknown",
}

COMMON_NON_NAME_WORDS = {
    "heat", "health", "healthy", "aussie", "aussies", "marsh", "charity",
}


@dataclass
class Chapter:
    number: int
    start: float
    end: float
    title: str


@dataclass
class Cue:
    idx: int
    srt_id: str
    start: float
    end: float
    raw_text: str
    clean_text: str
    chapter_idx: int = -1
    speaker: str | None = None
    is_bb: bool = False


@dataclass
class MatchUnit:
    cue_indices: tuple[int, ...]
    srt_ids: str
    start: float
    end: float
    raw_text: str
    clean_text: str
    word_count: int
    content_words: int
    chapter_idx: int
    is_bb: bool = False


def to_seconds(hours: str | None, mins: str, secs: str, ms: str) -> float:
    return int(hours or 0) * 3600 + int(mins) * 60 + int(secs) + int(ms) / 1000.0


def format_time(seconds: float, signed: bool = False) -> str:
    sign = "-" if seconds < 0 else ("+" if signed else "")
    total_ms = round(abs(seconds) * 1000)
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{sign}{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def normalize_text(text: str) -> str:
    text = TAG_RE.sub(" ", text)
    text = APOSTROPHE_RE.sub("", text.lower())
    text = PUNCT_RE.sub(" ", text)
    toks = [SPELLING_CANONICAL_MAP.get(w, w) for w in SPACE_RE.sub(" ", text).strip().split()]
    return " ".join(toks)


def extract_numbers(norm_text: str) -> set[int]:
    collapsed = re.sub(
        r"\b(\d{1,3}(?:\s+\d{3})+)\b",
        lambda m: m.group(1).replace(" ", ""),
        norm_text,
    )
    collapsed = re.sub(r"\b(\d+)k\b", lambda m: str(int(m.group(1)) * 1000), collapsed)
    collapsed = re.sub(r"\b(\d+)(?=[a-z])", r"\1 ", collapsed)
    toks = collapsed.split()
    nums: set[int] = set()
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok.isdigit():
            val = int(tok)
            if i + 1 < n and toks[i + 1] in MULTIPLIER_WORDS:
                val *= MULTIPLIER_WORDS[toks[i + 1]]
                i += 1
            nums.add(val)
            i += 1
            continue
        if tok in NUMBER_WORD_MAP:
            if tok == "one" and i > 0 and toks[i - 1] in ONE_PRONOUN_PREFIXES:
                i += 1
                continue
            val = NUMBER_WORD_MAP[tok]
            if tok in TENS_WORDS and i + 1 < n and toks[i + 1] in ONES_WORDS:
                val += NUMBER_WORD_MAP[toks[i + 1]]
                i += 1
            if i + 1 < n and toks[i + 1] in MULTIPLIER_WORDS:
                mult = MULTIPLIER_WORDS[toks[i + 1]]
                val *= mult
                i += 1
                if mult == 100 and i + 1 < n:
                    j = i + 1
                    if toks[j] == "and" and j + 1 < n:
                        j += 1
                    if toks[j] in NUMBER_WORD_MAP:
                        val += NUMBER_WORD_MAP[toks[j]]
                        i = j
                        if toks[j] in TENS_WORDS and i + 1 < n and toks[i + 1] in ONES_WORDS:
                            val += NUMBER_WORD_MAP[toks[i + 1]]
                            i += 1
            nums.add(val)
            i += 1
            continue
        i += 1
    return nums


def has_number_conflict(norm_a: str, norm_b: str) -> bool:
    na = extract_numbers(norm_a)
    nb = extract_numbers(norm_b)
    if not na or not nb:
        return False
    return na.isdisjoint(nb)


def _edit_dist_le2(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 2:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1] <= 2


def names_equivalent(a: str, b: str) -> bool:
    a_l, b_l = a.lower(), b.lower()
    if a_l == b_l:
        return True
    # Require same starting letter and length >= 4 for fuzzy matching (prevents ran->ryan, death->heath)
    if len(a_l) < 4 or len(b_l) < 4 or a_l[0] != b_l[0]:
        return False
    ratio = (
        float(fuzz.ratio(a_l, b_l)) / 100.0
        if HAS_RAPIDFUZZ
        else SequenceMatcher(None, a_l, b_l).ratio()
    )
    if ratio >= 0.82:
        return True
    if len(a_l) == len(b_l) and len(a_l) >= 6 and _edit_dist_le2(a_l, b_l):
        return True
    return False


def collect_cast_names(cues: list[Cue]) -> set[str]:
    names: set[str] = set()
    for c in cues:
        spk = (c.speaker or "").strip().lower()
        if spk and spk not in GENERIC_SPEAKER_ROLES and " " not in spk and len(spk) >= 3:
            clean_n = re.sub(r"[^a-z]", "", spk)
            if len(clean_n) >= 3:
                names.add(clean_n)
    return names


def extract_mentioned_cast(norm_text: str, cast_names: set[str]) -> set[str]:
    if not cast_names:
        return set()
    mentioned: set[str] = set()
    for tok in norm_text.split():
        if len(tok) < 3 or tok in STOPWORDS or tok in COMMON_NON_NAME_WORDS:
            continue
        base = tok[:-1] if (tok.endswith("s") and len(tok) >= 4 and tok not in cast_names) else tok
        if base in STOPWORDS or base in COMMON_NON_NAME_WORDS:
            continue
        for cand in (tok, base):
            if cand in cast_names:
                mentioned.add(cand)
                break
            for cn in cast_names:
                if names_equivalent(cand, cn):
                    mentioned.add(cn)
                    break
            else:
                continue
            break
    return mentioned


def has_cast_name_conflict(norm_a: str, norm_b: str, cast_names: set[str]) -> bool:
    if not cast_names:
        return False
    na = extract_mentioned_cast(norm_a, cast_names)
    nb = extract_mentioned_cast(norm_b, cast_names)
    if not na or not nb:
        return False
    return not any(names_equivalent(x, y) for x in na for y in nb)


def load_chapters_from_video(video_path: Path) -> list[Chapter]:
    ffprobe_bin = "ffprobe"
    try:
        from media_utils import FFMPEG_INGEST_BIN
        cand = Path(FFMPEG_INGEST_BIN).with_name("ffprobe.exe" if Path(FFMPEG_INGEST_BIN).suffix.lower() == ".exe" else "ffprobe")
        if cand.exists():
            ffprobe_bin = str(cand)
    except Exception:
        pass
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_chapters",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []

    data = json.loads(proc.stdout or "{}")
    chapters: list[Chapter] = []
    for i, ch in enumerate(data.get("chapters", []), start=1):
        start = float(ch.get("start_time", 0.0))
        end = float(ch.get("end_time", start))
        title = (ch.get("tags") or {}).get("title", f"Chapter {i}").strip()
        chapters.append(Chapter(number=i, start=start, end=end, title=title))

    chapters.sort(key=lambda c: c.start)
    for i, ch in enumerate(chapters, start=1):
        ch.number = i
    return chapters


def load_chapters_from_text(path: Path) -> list[Chapter]:
    raw_entries: list[tuple[float, str]] = []
    seen_menu_block = False

    for raw_line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if line.lower().startswith("menu #2"):
            break
        m = MEDIAINFO_CHAP_RE.match(line)
        if m:
            seen_menu_block = True
            start = to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
            raw_entries.append((start, m.group(5).strip()))
        elif seen_menu_block and not line and raw_entries:
            break

    chapters: list[Chapter] = []
    for i, (start, title) in enumerate(raw_entries):
        end = raw_entries[i + 1][0] if i + 1 < len(raw_entries) else float("inf")
        chapters.append(Chapter(number=i + 1, start=start, end=end, title=title))
    return chapters


def parse_subtitles(path: Path) -> list[Cue]:
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip())
    cues: list[Cue] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue

        time_line_idx = None
        match = None
        for idx, line in enumerate(lines):
            m = TIME_RE.search(line)
            if m:
                time_line_idx = idx
                match = m
                break

        if match is None or time_line_idx is None:
            continue

        text_lines = lines[time_line_idx + 1 :]
        if not text_lines:
            continue

        raw_text = " ".join(text_lines)
        clean_text = normalize_text(raw_text)
        if not clean_text:
            continue

        srt_id = (
            lines[0]
            if time_line_idx > 0 and lines[0].isdigit()
            else str(len(cues) + 1)
        )
        start = to_seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end = to_seconds(match.group(5), match.group(6), match.group(7), match.group(8))

        spk_match = SPEAKER_BRACKET_RE.search(raw_text)
        speaker = spk_match.group(1).strip() if spk_match else None
        is_bb = bool(
            (speaker and speaker.lower() in {"big brother", "bb"})
            or PA_PREFIX_RE.match(clean_text)
        )
        cues.append(
            Cue(
                idx=0,
                srt_id=srt_id,
                start=start,
                end=end,
                raw_text=raw_text,
                clean_text=clean_text,
                speaker=speaker,
                is_bb=is_bb,
            )
        )

    cues.sort(key=lambda c: c.start)
    for i, cue in enumerate(cues):
        cue.idx = i
    return cues


def assign_chapters(cues: list[Cue], chapters: list[Chapter]) -> None:
    if not chapters:
        return
    starts = [c.start for c in chapters]
    for cue in cues:
        pos = bisect_right(starts, cue.start) - 1
        cue.chapter_idx = max(0, pos)


def build_units(
    cues: list[Cue],
    min_words: int,
    min_content_words: int = 2,
    max_window: int = 2,
    max_merge_gap: float = 2.5,
) -> list[MatchUnit]:
    units: list[MatchUnit] = []
    n = len(cues)

    for i in range(n):
        c0 = cues[i]
        merged_indices = [c0.idx]
        merged_ids = [c0.srt_id]
        merged_raw = [c0.raw_text]
        merged_clean = [c0.clean_text]
        last_end = c0.end

        for w in range(1, max_window + 1):
            if w > 1:
                nxt_idx = i + w - 1
                if nxt_idx >= n:
                    break
                cn = cues[nxt_idx]
                if cn.chapter_idx != c0.chapter_idx:
                    break
                if cn.start - last_end > max_merge_gap:
                    break
                merged_indices.append(cn.idx)
                merged_ids.append(cn.srt_id)
                merged_raw.append(cn.raw_text)
                merged_clean.append(cn.clean_text)
                last_end = cn.end

            clean_joined = " ".join(merged_clean)
            tokens = clean_joined.split()
            wc = len(tokens)
            if wc < min_words:
                continue

            content_wc = len({tok for tok in tokens if tok not in STOPWORDS})
            if content_wc < min_content_words:
                continue

            srt_label = (
                merged_ids[0]
                if len(merged_ids) == 1
                else f"{merged_ids[0]}-{merged_ids[-1]}"
            )
            unit_is_bb = any(cues[ci].is_bb for ci in merged_indices)
            units.append(
                MatchUnit(
                    cue_indices=tuple(merged_indices),
                    srt_ids=srt_label,
                    start=c0.start,
                    end=last_end,
                    raw_text=" / ".join(merged_raw) if len(merged_raw) > 1 else merged_raw[0],
                    clean_text=clean_joined,
                    word_count=wc,
                    content_words=content_wc,
                    chapter_idx=c0.chapter_idx,
                    is_bb=unit_is_bb,
                )
            )

    return units


def similarity(a: str, b: str, threshold: float) -> float:
    if a == b:
        return 1.0

    la, lb = len(a), len(b)
    if (2 * min(la, lb)) / (la + lb) < threshold:
        return 0.0

    if HAS_RAPIDFUZZ:
        return fuzz.ratio(a, b, score_cutoff=threshold * 100.0) / 100.0

    sm = SequenceMatcher(None, a, b)
    if sm.quick_ratio() < threshold:
        return 0.0
    return sm.ratio()


def find_line_matches(
    units: list[MatchUnit],
    chapters: list[Chapter],
    threshold: float = 0.72,
    cross_chapter_only: bool = True,
    min_time_diff: float = 5.0,
    max_time_diff: float | None = None,
    max_repeats: int = 4,
    cast_names: set[str] | None = None,
    conflicts_out: list[dict] | None = None,
) -> list[dict]:
    if len(units) < 2:
        return []

    has_chapters = len(chapters) > 0

    word_df: Counter[str] = Counter()
    unit_words: list[set[str]] = []
    for u in units:
        words = set(u.clean_text.split())
        unit_words.append(words)
        word_df.update(words)

    df_cap = max(40, int(len(units) * 0.05))
    fallback_cap = max(80, int(len(units) * 0.15))
    inverted_index: dict[str, list[int]] = defaultdict(list)

    for idx, words in enumerate(unit_words):
        indexed = [w for w in words if w not in STOPWORDS and word_df[w] <= df_cap]
        if not indexed:
            rarest = min(words, key=lambda w: word_df[w])
            if word_df[rarest] <= fallback_cap:
                indexed = [rarest]
        for w in indexed:
            inverted_index[w].append(idx)

    raw_pairs: list[tuple[int, int, float]] = []

    for i, ua in enumerate(units):
        candidates: set[int] = set()
        for w in unit_words[i]:
            postings = inverted_index.get(w)
            if not postings:
                continue
            pos = bisect_right(postings, i)
            candidates.update(postings[pos:])

        a_cues = set(ua.cue_indices)
        for j in sorted(candidates):
            ub = units[j]
            if not a_cues.isdisjoint(ub.cue_indices):
                continue

            same_chapter = has_chapters and ua.chapter_idx == ub.chapter_idx
            if same_chapter and cross_chapter_only:
                continue

            gap = abs(ub.start - ua.start)
            if (not has_chapters or same_chapter) and gap < min_time_diff:
                continue
            if max_time_diff is not None and gap > max_time_diff:
                continue

            score = similarity(ua.clean_text, ub.clean_text, threshold)
            if score >= threshold:
                conflict_kind: str | None = None
                if has_number_conflict(ua.clean_text, ub.clean_text):
                    conflict_kind = "number"
                elif cast_names and has_cast_name_conflict(ua.clean_text, ub.clean_text, cast_names):
                    conflict_kind = "cast_name"
                if conflict_kind is not None:
                    if conflicts_out is not None:
                        u1, u2 = (ua, ub) if ua.start <= ub.start else (ub, ua)
                        ch1 = chapters[u1.chapter_idx].number if has_chapters else 0
                        ch2 = chapters[u2.chapter_idx].number if has_chapters else 0
                        conflicts_out.append(
                            {
                                "a_ch_num": ch1,
                                "b_ch_num": ch2,
                                "a_start": u1.start,
                                "b_start": u2.start,
                                "reason": conflict_kind,
                            }
                        )
                    continue
                raw_pairs.append((i, j, score))

    # Keep highest-scoring non-overlapping cue pairs per chapter-pair
    raw_pairs.sort(
        key=lambda item: (
            round(item[2], 3),
            -(len(units[item[0]].cue_indices) + len(units[item[1]].cue_indices)),
        ),
        reverse=True,
    )

    kept_pairs: list[tuple[int, int, float]] = []
    used_in_pair: dict[tuple[int, int], tuple[set[int], set[int]]] = defaultdict(lambda: (set(), set()))

    for i, j, score in raw_pairs:
        ua, ub = units[i], units[j]
        if ua.start > ub.start:
            i, j = j, i
            ua, ub = ub, ua

        ch_key = (ua.chapter_idx, ub.chapter_idx)
        used_a, used_b = used_in_pair[ch_key]
        if any(c in used_a for c in ua.cue_indices) or any(c in used_b for c in ub.cue_indices):
            continue
        used_a.update(ua.cue_indices)
        used_b.update(ub.cue_indices)
        kept_pairs.append((i, j, score))

    # Filter out generic phrases repeated across many different chapters
    if max_repeats > 0:
        cue_hits: dict[int, set[int]] = defaultdict(set)
        for i, j, _ in kept_pairs:
            ua, ub = units[i], units[j]
            target_b = ub.chapter_idx if has_chapters else ub.cue_indices[0]
            target_a = ua.chapter_idx if has_chapters else ua.cue_indices[0]
            for ci in ua.cue_indices:
                cue_hits[ci].add(target_b)
            for cj in ub.cue_indices:
                cue_hits[cj].add(target_a)

        kept_pairs = [
            (i, j, score)
            for i, j, score in kept_pairs
            if max(len(cue_hits[ci]) for ci in units[i].cue_indices) <= max_repeats
            and max(len(cue_hits[cj]) for cj in units[j].cue_indices) <= max_repeats
        ]

    kept_pairs.sort(key=lambda item: (units[item[0]].start, units[item[1]].start))

    matches: list[dict] = []
    for i, j, score in kept_pairs:
        ua, ub = units[i], units[j]
        ch_a = chapters[ua.chapter_idx] if has_chapters else None
        ch_b = chapters[ub.chapter_idx] if has_chapters else None
        gap = ub.start - ua.start
        matches.append(
            {
                "similarity": round(score * 100, 1),
                "gap_sec": round(gap, 3),
                "gap_fmt": format_time(gap, signed=True),
                "a_ch_num": ch_a.number if ch_a else 0,
                "a_chapter": ch_a.title if ch_a else "",
                "a_ids": ua.srt_ids,
                "a_start": ua.start,
                "a_end": ua.end,
                "a_time": format_time(ua.start),
                "a_text": ua.raw_text,
                "b_ch_num": ch_b.number if ch_b else 0,
                "b_chapter": ch_b.title if ch_b else "",
                "b_ids": ub.srt_ids,
                "b_start": ub.start,
                "b_end": ub.end,
                "b_time": format_time(ub.start),
                "b_text": ub.raw_text,
                "is_bb": bool(ua.is_bb or ub.is_bb),
            }
        )

    return matches


def build_scene_clusters(
    matches: list[dict],
    max_scene_gap: float = 180.0,
    min_cluster_lines: int = 2,
    conflicts: list[dict] | None = None,
    cues: list[Cue] | None = None,
    cast_names: set[str] | None = None,
) -> list[dict]:
    """
    Group matches between the same chapter pair into chronological scene blocks
    (both timestamps advancing within max_scene_gap seconds), trimming isolated
    Big Brother PA lead/tail lines or cues separated by a number/cast-name conflict.
    """
    by_pair: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for m in matches:
        by_pair[(m["a_ch_num"], m["b_ch_num"])].append(m)

    conflicts_by_pair: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for cf in (conflicts or ()):
        conflicts_by_pair[(cf["a_ch_num"], cf["b_ch_num"])].append(cf)

    def _has_conflict_between(pair_conflicts: list[dict], x: dict, y: dict) -> bool:
        a_lo, a_hi = min(x["a_start"], y["a_start"]), max(x["a_end"], y["a_end"])
        b_lo, b_hi = min(x["b_start"], y["b_start"]) - 2.0, max(x["b_end"], y["b_end"]) + 2.0
        return any(
            a_lo <= cf["a_start"] <= a_hi and b_lo <= cf["b_start"] <= b_hi
            for cf in pair_conflicts
        )

    clusters: list[dict] = []
    for (ch_a, ch_b), items in by_pair.items():
        items.sort(key=lambda x: (x["a_start"], x["b_start"]))
        used = [False] * len(items)
        pair_conflicts = conflicts_by_pair.get((ch_a, ch_b), [])

        for idx, seed in enumerate(items):
            if used[idx]:
                continue
            used[idx] = True
            block = [seed]
            last_a = seed["a_start"]
            last_b = seed["b_start"]

            for nxt_idx in range(idx + 1, len(items)):
                if used[nxt_idx]:
                    continue
                cand = items[nxt_idx]
                da = cand["a_start"] - last_a
                db = cand["b_start"] - last_b
                # Monotonic forward progression (allows 5s jitter for tight episode cuts)
                if 0 <= da <= max_scene_gap and -5.0 <= db <= max_scene_gap:
                    used[nxt_idx] = True
                    block.append(cand)
                    last_a = cand["a_start"]
                    last_b = max(last_b, cand["b_start"])

            # Trim isolated BB PA lead/tail lines or cues separated by a contradicted template cue
            while len(block) > min_cluster_lines:
                head_gap = max(
                    block[1]["a_start"] - block[0]["a_start"],
                    abs(block[1]["b_start"] - block[0]["b_start"]),
                )
                tail_gap = max(
                    block[-1]["a_start"] - block[-2]["a_start"],
                    abs(block[-1]["b_start"] - block[-2]["b_start"]),
                )
                trim_head = _has_conflict_between(pair_conflicts, block[0], block[1]) or (
                    bool(block[0].get("is_bb")) and head_gap > 45.0
                )
                trim_tail = _has_conflict_between(pair_conflicts, block[-2], block[-1]) or (
                    bool(block[-1].get("is_bb")) and tail_gap > 45.0
                )
                if trim_head and (not trim_tail or head_gap >= tail_gap):
                    block.pop(0)
                elif trim_tail:
                    block.pop()
                else:
                    break

            if len(block) < min_cluster_lines:
                continue

            # Reject PA-template-only blocks when adjacent to a number or cast-name conflict
            if all(bool(x.get("is_bb")) for x in block):
                a_s = min(x["a_start"] for x in block) - 20.0
                a_e = max(x["a_end"] for x in block) + 20.0
                b_s = min(x["b_start"] for x in block) - 20.0
                b_e = max(x["b_end"] for x in block) + 20.0
                if any(
                    a_s <= cf["a_start"] <= a_e and b_s <= cf["b_start"] <= b_e
                    for cf in pair_conflicts
                ):
                    continue
                if cues and cast_names:
                    names_a: set[str] = set()
                    names_b: set[str] = set()
                    for c in cues:
                        if len(c.clean_text.split()) <= 6:
                            if a_s <= c.start <= a_e:
                                names_a.update(extract_mentioned_cast(c.clean_text, cast_names))
                            if b_s <= c.start <= b_e:
                                names_b.update(extract_mentioned_cast(c.clean_text, cast_names))
                    if names_a and names_b and not any(
                        names_equivalent(x, y) for x in names_a for y in names_b
                    ):
                        continue

            avg_sim = sum(x["similarity"] for x in block) / len(block)
            clusters.append(
                {
                    "lines": block,
                    "count": len(block),
                    "avg_sim": round(avg_sim, 1),
                    "a_ch_num": ch_a,
                    "a_chapter": block[0]["a_chapter"],
                    "a_range": f"{format_time(block[0]['a_start'])} -> {format_time(block[-1]['a_end'])}",
                    "b_ch_num": ch_b,
                    "b_chapter": block[0]["b_chapter"],
                    "b_range": (
                        f"{format_time(min(x['b_start'] for x in block))} -> "
                        f"{format_time(max(x['b_end'] for x in block))}"
                    ),
                }
            )

    clusters.sort(key=lambda c: (c["count"], c["avg_sim"]), reverse=True)
    return clusters

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find duplicated scenes across chapters in a highlights SRT/VTT (ignores [Speaker] tags)."
    )
    parser.add_argument("subtitle_file", type=Path, help="Path to highlights .srt or .vtt")
    parser.add_argument("--video", type=Path, default=None, help="Optional MP4/MKV for ffprobe chapters")
    parser.add_argument("--chapters", type=Path, default=None, help="Optional MediaInfo text file")
    parser.add_argument("-t", "--threshold", type=float, default=0.72, help="Min similarity 0.0-1.0 (default: 0.72)")
    parser.add_argument("-w", "--min-words", type=int, default=4, help="Min spoken words excluding [Speaker] (default: 4)")
    parser.add_argument("--min-content-words", type=int, default=2, help="Min non-filler words per match (default: 2)")
    parser.add_argument("--window", type=int, default=2, help="Max adjacent cues to merge (default: 2)")
    parser.add_argument("--min-cluster", type=int, default=2, help="Min chronological matching lines to report a scene (default: 2)")
    parser.add_argument("--max-scene-gap", type=float, default=180.0, help="Max seconds between matched lines in one scene (default: 180)")
    parser.add_argument("--include-same-chapter", action="store_true", help="Also scan inside the same chapter")
    parser.add_argument("--max-repeats", type=int, default=4, help="Skip phrases repeating in >N chapters (default: 4)")
    parser.add_argument("--show-singles", action="store_true", help="Also print isolated 1-line matches")
    parser.add_argument("--csv", type=Path, default=None, help="Export matched scene lines to CSV")
    args = parser.parse_args()

    chapters: list[Chapter] = []
    if args.chapters:
        chapters = load_chapters_from_text(args.chapters)
    else:
        video_path = args.video
        if video_path is None:
            for ext in (".mp4", ".mkv"):
                candidate = args.subtitle_file.with_suffix(ext)
                if candidate.exists():
                    video_path = candidate
                    break
        if video_path and video_path.exists():
            chapters = load_chapters_from_video(video_path)

    cues = parse_subtitles(args.subtitle_file)
    assign_chapters(cues, chapters)
    units = build_units(
        cues,
        min_words=args.min_words,
        min_content_words=args.min_content_words,
        max_window=max(1, args.window),
    )

    engine = "rapidfuzz" if HAS_RAPIDFUZZ else "difflib"
    print(f"Loaded {len(cues)} cues ({len(units)} units) | {len(chapters)} chapters | {engine}")
    print(
        f"Settings: threshold={args.threshold:.0%}, min_words={args.min_words} (excluding [Speaker]), "
        f"min_cluster={args.min_cluster}\n"
    )

    cast_names = collect_cast_names(cues)
    conflicts: list[dict] = []
    matches = find_line_matches(
        units,
        chapters=chapters,
        threshold=args.threshold,
        cross_chapter_only=not args.include_same_chapter,
        max_repeats=args.max_repeats,
        cast_names=cast_names,
        conflicts_out=conflicts,
    )
    clusters = build_scene_clusters(
        matches,
        max_scene_gap=args.max_scene_gap,
        min_cluster_lines=args.min_cluster,
        conflicts=conflicts,
        cues=cues,
        cast_names=cast_names,
    )

    print(f"=== DUPLICATE SCENE BLOCKS ({len(clusters)} found) ===")
    for idx, cl in enumerate(clusters, start=1):
        print(f"\n[Block #{idx} | {cl['count']} chronological lines | avg {cl['avg_sim']:.1f}%]")
        print(f"  Ch {cl['a_ch_num']:02d} ({cl['a_range']}): {cl['a_chapter']}")
        print(f"  Ch {cl['b_ch_num']:02d} ({cl['b_range']}): {cl['b_chapter']}")
        for m in cl["lines"]:
            print(f"    [{m['similarity']:5.1f}%] {m['a_time']} {m['a_text']}")
            print(f"             {m['b_time']} {m['b_text']}")

    if args.show_singles:
        clustered_ids = {
            (m["a_ids"], m["b_ids"]) for cl in clusters for m in cl["lines"]
        }
        singles = [m for m in matches if (m["a_ids"], m["b_ids"]) not in clustered_ids]
        print(f"\n=== ISOLATED 1-LINE MATCHES ({len(singles)} found) ===")
        for m in singles:
            print(
                f"[{m['similarity']:5.1f}%] Ch {m['a_ch_num']:02d} ({m['a_time']}): {m['a_text']}  ||  "
                f"Ch {m['b_ch_num']:02d} ({m['b_time']}): {m['b_text']}"
            )

    if args.csv:
        csv_rows = []
        for idx, cl in enumerate(clusters, start=1):
            for m in cl["lines"]:
                csv_rows.append(
                    {
                        "block_id": idx,
                        "block_lines": cl["count"],
                        "similarity": m["similarity"],
                        "gap_fmt": m["gap_fmt"],
                        "a_ch_num": m["a_ch_num"],
                        "a_chapter": m["a_chapter"],
                        "a_time": m["a_time"],
                        "a_text": m["a_text"],
                        "b_ch_num": m["b_ch_num"],
                        "b_chapter": m["b_chapter"],
                        "b_time": m["b_time"],
                        "b_text": m["b_text"],
                    }
                )
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "block_id", "block_lines", "similarity", "gap_fmt",
                    "a_ch_num", "a_chapter", "a_time", "a_text",
                    "b_ch_num", "b_chapter", "b_time", "b_text",
                ],
            )
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nSaved {len(csv_rows)} clustered lines to {args.csv}")


if __name__ == "__main__":
    main()