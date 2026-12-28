#!/usr/bin/env python3
"""
episode_align.py

Aligns broadcast BBAU episodes (video + 10 Play Red Bee SRT) against archived
livestream chunks in `segments/`, supporting:
  1. Faster-Whisper (CUDA int8) + WeSpeaker (CPU) + Red Bee SRT sidecar fusion
  2. Dry-run multi-day alignment (`epNN_alignment.json`) with mute-gap slotting
  3. Reversible chronological merging into `segments/` (`--apply-merge` / `--revert`)
  4. Unseen-only livestream export (`--exclude-episodes`, with `--keep-extended`
     and `--filter-moments` support)
"""
from __future__ import annotations

import argparse
import difflib
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# Ensure Windows finds CUDA/cuDNN/torch DLLs when Faster-Whisper uses CUDA
if sys.platform == "win32":
    _site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    for _nv_dir in (
        _site_packages / "nvidia" / "cublas" / "bin",
        _site_packages / "nvidia" / "cudnn" / "bin",
        _site_packages / "torch" / "lib",
    ):
        if _nv_dir.exists():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(_nv_dir))
            os.environ["PATH"] = str(_nv_dir) + os.pathsep + os.environ.get("PATH", "")

import numpy as np

try:
    from rapidfuzz import fuzz as rf_fuzz
    HAS_RAPIDFUZZ = True
except ImportError:
    rf_fuzz = None
    HAS_RAPIDFUZZ = False

try:
    from media_utils import (
        BURNED_DIR,
        CHUNK_DIR,
        CHUNK_NAME_REGEX,
        FFMPEG_BIN,
        FFMPEG_INGEST_BIN,
        MUTE_DIR,
        NVENC_LEVEL,
        NVENC_PROFILE,
        NVENC_SURFACES,
        NVENC_TUNE,
        collect_chunks,
        find_srt_for_clip,
        parse_chunk_start_dt,
        parse_srt_cues,
        probe_media_duration_cached,
    )
    HAS_MEDIA_UTILS = True
except ModuleNotFoundError:
    HAS_MEDIA_UTILS = False
    FFMPEG_BIN = shutil.which("ffmpeg") or "ffmpeg"
    FFMPEG_INGEST_BIN = FFMPEG_BIN
    NVENC_PROFILE = "high"
    NVENC_LEVEL = "4.1"
    NVENC_SURFACES = "8"
    NVENC_TUNE = ""
    CHUNK_DIR = Path("segments")
    BURNED_DIR = Path("burned")
    MUTE_DIR = Path("mute")

# Extended chunk regex shared with media_utils.CHUNK_NAME_REGEX (case-insensitive)
EXT_CHUNK_REGEX = (
    CHUNK_NAME_REGEX
    if HAS_MEDIA_UTILS
    else re.compile(
        r"^chunk_(\d{8}_\d{6})(?:_(ep\d+)(?:_(?:\d+|head|tail|keep\d+))?)?\.mp4$",
        re.IGNORECASE,
    )
)
EPISODE_SCENE_CHUNK_RE = re.compile(r"_ep\d+_\d+\.mp4$", re.IGNORECASE)
SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
SDH_PAREN_RE = re.compile(r"\(([^)]{1,60})\)")
REDBEE_SPEAKER_RE = re.compile(
    r"^(BIG BROTHER|BB|ANNOUNCER|NARRATOR|AUDIENCE|HOUSEMATES|ALL|OTHERS|"
    r"MAN(?:\s*\d+)?|WOMAN(?:\s*\d+)?|HOUSEMATE|"
    r"[A-Z][A-Za-z]{2,14})\s*:\s*(.*)$"
)
LIVE_SPEAKER_TAG_RE = re.compile(r"^\[([^\]]{1,32})\]\s*(.*)$")
WORD_RE = re.compile(r"[a-z0-9]+")

RECAP_START_RE = re.compile(
    r"\b(?:previously on big brother|last night on big brother)\b",
    re.IGNORECASE,
)
TONIGHT_PIVOT_RE = re.compile(r"^\s*tonight\b", re.IGNORECASE)
OUTRO_RE = re.compile(
    r"\b(?:captions by red bee|tune in tomorrow|see you tomorrow|next time on|"
    r"that's tonight's show done|keep watching for|watch the live stream now)\b",
    re.IGNORECASE,
)
AD_OUTRO_RE = re.compile(
    r"\b(?:after the break|don't go anywhere|all will be revealed)\b",
    re.IGNORECASE,
)
WELCOME_BACK_RE = re.compile(
    r"\bwelcome back(?:\s+to\s+(?:the\s+launch\s+of\s+)?big brother)?\b",
    re.IGNORECASE,
)
DAY_ROLLOVER_RE = re.compile(
    r"\b(?:it's a new day|good morning|time for all housemates.*wake up|"
    r"housemates,\s*good\s*night|goodnight,\s*housemates|day one done)\b",
    re.IGNORECASE,
)
STAGE_CLUE_RE = re.compile(
    r"\b(?:welcome to big brother|live audience|mel tracina|give it up for|"
    r"please welcome|say hello to|welcome (?:him|her) into the house|on stage)\b",
    re.IGNORECASE,
)

STOP_SHINGLE_WORDS = {
    "oh", "my", "god", "yeah", "no", "yes", "like", "just", "im", "i", "you",
    "it", "is", "the", "a", "to", "and", "that", "so", "ok", "okay", "um", "uh",
}

STOP_CONTENT_WORDS = STOP_SHINGLE_WORDS | {
    "an", "are", "be", "but", "do", "dont", "for", "go", "got", "have", "he",
    "her", "him", "in", "its", "know", "me", "not", "of", "on", "or", "really",
    "right", "she", "thats", "then", "there", "they", "this", "was", "we",
    "well", "what", "with", "your", "youre",
}

SPELLING_CANONICAL_MAP = {
    "centimetre": "centimeter",
    "centimetres": "centimeters",
    "metre": "meter",
    "metres": "meters",
    "kilometre": "kilometer",
    "kilometres": "kilometers",
    "colour": "color",
    "colours": "colors",
    "coloured": "colored",
    "favourite": "favorite",
    "favourites": "favorites",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "rumour": "rumor",
    "rumours": "rumors",
    "humour": "humor",
    "honour": "honor",
    "neighbour": "neighbor",
    "neighbours": "neighbors",
    "centre": "center",
    "centres": "centers",
    "theatre": "theater",
    "realise": "realize",
    "realised": "realized",
    "realising": "realizing",
    "apologise": "apologize",
    "apologised": "apologized",
    "apologising": "apologizing",
    "organise": "organize",
    "organised": "organized",
    "recognise": "recognize",
    "recognised": "recognized",
    "travelling": "traveling",
    "cancelled": "canceled",
    "defence": "defense",
    "offence": "offense",
    "practise": "practice",
    "licence": "license",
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
    "heat", "health", "healthy", "aussie", "aussies", "marsh",
}

STOP_AFFINITY_WORDS = STOP_SHINGLE_WORDS | {
    "this", "with", "have", "from", "they", "them", "their", "there", "what",
    "when", "where", "which", "would", "could", "should", "about", "going",
    "gonna", "really", "think", "know", "just", "want", "need", "make", "made",
    "been", "were", "will", "here", "then", "than", "into", "over", "back",
    "good", "well", "very", "much", "more", "some", "your", "dont", "cant",
    "thats", "youre", "theyre", "were", "ive", "hes", "shes", "brother",
    "house", "housemates", "guys", "everyone", "people", "thing", "things",
    "time", "right", "actually", "literally", "basically", "sorry", "thank",
}

BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:this is big brother|housemates)\b[\s,.:;-]*",
    re.IGNORECASE,
)

WEAK_HINT_BOILERPLATE_RE = re.compile(
    r"\b(?:three two one|3 2 1|on the sound of the klaxon|"
    r"your time starts now|the game will begin in|you may begin|"
    r"please come to the diary room|good morning housemates|"
    r"goodnight housemates|this is big brother)\b",
    re.IGNORECASE,
)

BOILERPLATE_ANCHOR_RE = re.compile(
    r"^(?:this is big brother|housemates|all housemates to the \w+|"
    r"thank you(?:,?\s*big brother)?|that is all|"
    r"please leave the big brother house|it'?s time to go)\b",
    re.IGNORECASE,
)

DEFAULT_REPLACED_ROOT = Path("replaced_by_ep")

DEFAULT_WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
WHISPER_BASE_PROMPT = (
    "Big Brother, housemates, diary room, living area, eviction, nomination, garden."
)
WHISPER_VAD_PARAMETERS = {
    "threshold": 0.32,
    "min_silence_duration_ms": 200,
    "max_speech_duration_s": 15,
    "speech_pad_ms": 150,
}
MAX_WORD_GAP_SECONDS = 0.70
PUNCT_WORD_GAP_SECONDS = 0.25
MAX_SINGLE_WORD_SECONDS = 1.25
_SENTENCE_END_RE = re.compile(r"""[.?!…]["')\]]*$""")


@dataclass
class EpisodeCue:
    idx: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    redbee_speaker: str | None = None
    sdh_tags: list[str] = field(default_factory=list)
    is_sdh_only: bool = False
    is_narrator: bool = False
    is_big_brother: bool = False
    is_recap: bool = False
    is_outro: bool = False
    is_ad_replay: bool = False
    is_stage_hint: bool = False
    is_day_marker: bool = False


@dataclass
class EpisodeScene:
    scene_id: int
    start_sec: float
    end_sec: float
    kind: str  # WRAPPER | STAGE | DIARY_ROOM | HOUSE_SCENE
    label: str
    cue_indices: list[int]
    speech_sec: float
    day_hint: str | None = None
    speakers: list[str] = field(default_factory=list)
    preview: str = ""
    flags: list[str] = field(default_factory=list)


@dataclass
class LiveCue:
    idx: int
    chunk_name: str
    chunk_path: str
    chunk_start: float
    chunk_end: float
    wall_dt: datetime
    end_dt: datetime
    speaker: str | None
    text: str
    norm_text: str
    tokens: list[str]


@dataclass
class LiveChunkInfo:
    name: str
    path: Path
    start_dt: datetime
    end_dt: datetime
    duration_sec: float


@dataclass
class MuteGap:
    start_dt: datetime
    end_dt: datetime
    duration_sec: float
    source: str  # "mute_dir" | "segments_gap"
    claimed: bool = False
    cursor_dt: datetime | None = None


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def fmt_hms(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    h, rem = divmod(sec_i, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_srt_ts(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000.0)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_sec_compact(val: float) -> str:
    txt = f"{val:.2f}".rstrip("0").rstrip(".")
    return txt if txt else "0"


def normalize_text(text: str) -> str:
    t = text.replace("¤", "$").lower()
    t = re.sub(r"['’]", "", t)
    t = re.sub(r"[^a-z0-9\s]+", " ", t)
    toks = [SPELLING_CANONICAL_MAP.get(w, w) for w in t.split()]
    return " ".join(toks)


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(normalize_text(text))


def extract_numbers(norm_text: str) -> set[int]:
    """
    Extracts canonical integer quantities from normalized text so '30 centimeters'
    vs 'five centimetres' resolves to {30} vs {5}, while '50 000' vs '50,000'
    and 'five' vs '5' resolve to the same integer.
    """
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
            # Skip pronoun 'one' ('no one', 'that one', 'the one', etc.)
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
    """True when both cues express explicit numeric quantities that are completely disjoint."""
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
    """Whisper-tolerant housemate name matching (e.g. Tahlia/Talia, Kyrah/Kyra, Pheobe/Phoebe)."""
    a_l, b_l = a.lower(), b.lower()
    if a_l == b_l:
        return True
    # Require same starting letter and length >= 4 for fuzzy matching (prevents ran->ryan, death->heath)
    if len(a_l) < 4 or len(b_l) < 4 or a_l[0] != b_l[0]:
        return False
    ratio = (
        float(rf_fuzz.ratio(a_l, b_l)) / 100.0
        if (HAS_RAPIDFUZZ and rf_fuzz is not None)
        else difflib.SequenceMatcher(None, a_l, b_l).ratio()
    )
    if ratio >= 0.82:
        return True
    if len(a_l) == len(b_l) and len(a_l) >= 6 and _edit_dist_le2(a_l, b_l):
        return True
    return False


def collect_known_cast_names(
    live_cues: list[LiveCue],
    ep_cues_by_idx: dict[int, dict[str, Any]] | None = None,
) -> set[str]:
    """Harvests single-word housemate names from [Speaker] tags across livestream and episode cues."""
    names: set[str] = set()
    for lc in live_cues:
        spk = (lc.speaker or "").strip().lower()
        if spk and spk not in GENERIC_SPEAKER_ROLES and " " not in spk and len(spk) >= 3:
            names.add(re.sub(r"[^a-z]", "", spk))
    if ep_cues_by_idx:
        for ec in ep_cues_by_idx.values():
            spk = (ec.get("speaker") or "").strip().lower()
            if spk and spk not in GENERIC_SPEAKER_ROLES and " " not in spk and len(spk) >= 3:
                names.add(re.sub(r"[^a-z]", "", spk))
    return {n for n in names if len(n) >= 3}


def extract_mentioned_cast(norm_text: str, cast_names: set[str]) -> set[str]:
    """Finds known cast names (including close Whisper spelling variants) mentioned inside cue text."""
    if not cast_names:
        return set()
    mentioned: set[str] = set()
    for tok in norm_text.split():
        if len(tok) < 3 or tok in STOP_CONTENT_WORDS or tok in COMMON_NON_NAME_WORDS:
            continue
        base = tok[:-1] if (tok.endswith("s") and len(tok) >= 4 and tok not in cast_names) else tok
        if base in STOP_CONTENT_WORDS or base in COMMON_NON_NAME_WORDS:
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
    """True when both cues explicitly name housemates and zero mentioned names match."""
    if not cast_names:
        return False
    na = extract_mentioned_cast(norm_a, cast_names)
    nb = extract_mentioned_cast(norm_b, cast_names)
    if not na or not nb:
        return False
    return not any(names_equivalent(x, y) for x in na for y in nb)


def strip_boilerplate_prefix(norm: str) -> str:
    """Strips leading PA prefixes ('this is big brother', 'housemates') while preserving substantive content."""
    return BOILERPLATE_PREFIX_RE.sub("", norm).strip()


def make_shingles(tokens: list[str], n: int = 3) -> list[str]:
    if len(tokens) < n:
        return []
    out: list[str] = []
    for i in range(len(tokens) - n + 1):
        gram = tokens[i : i + n]
        if all(w in STOP_SHINGLE_WORDS for w in gram):
            continue
        out.append(" ".join(gram))
    return out


def make_fallback_shingles(tokens: list[str]) -> list[str]:
    """2-grams and skip-1 bigrams (w[i] _ w[i+2]) to survive single-word Whisper drift."""
    out = make_shingles(tokens, n=2)
    for i in range(len(tokens) - 2):
        a, b = tokens[i], tokens[i + 2]
        if a in STOP_SHINGLE_WORDS and b in STOP_SHINGLE_WORDS:
            continue
        out.append(f"{a} _ {b}")
    return out


def build_fallback_shingle_index(live_cues: list[LiveCue]) -> dict[str, list[int]]:
    """Builds a pruned 2-gram + skip-1-bigram index over livestream cues for Whisper-drift fallback."""
    fb_index: dict[str, list[int]] = defaultdict(list)
    for lc in live_cues:
        stripped = strip_boilerplate_prefix(lc.norm_text)
        toks = tokenize(stripped) if stripped else lc.tokens
        shingles = set(make_fallback_shingles(toks))
        if stripped and stripped != lc.norm_text:
            shingles.update(make_fallback_shingles(lc.tokens))
        for sh in shingles:
            fb_index[sh].append(lc.idx)
    max_df = max(25, len(live_cues) // 200)
    return {k: v for k, v in fb_index.items() if len(v) <= max_df}


def fuzzy_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if HAS_RAPIDFUZZ and rf_fuzz is not None:
        return 0.65 * float(rf_fuzz.token_set_ratio(a, b)) + 0.35 * float(rf_fuzz.ratio(a, b))
    # Stdlib fallback
    seq = difflib.SequenceMatcher(None, a, b).ratio() * 100.0
    sa, sb = set(a.split()), set(b.split())
    jacc = (len(sa & sb) / float(max(1, len(sa | sb)))) * 100.0
    return 0.55 * jacc + 0.45 * seq


def release_vram() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def normalize_ep_id(raw: str) -> str:
    m = re.search(r"(\d+)", raw)
    if m:
        return f"ep{int(m.group(1)):02d}"
    clean = re.sub(r"[^a-zA-Z0-9]+", "", raw).lower()
    return clean if clean.startswith("ep") else f"ep{clean}"


def parse_chunk_dt_safe(path: Path) -> datetime | None:
    m = EXT_CHUNK_REGEX.match(path.name)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
        except ValueError:
            return None
    if HAS_MEDIA_UTILS:
        try:
            return parse_chunk_start_dt(path)
        except Exception:
            return None
    return None


def probe_duration_safe(path: Path) -> float:
    if HAS_MEDIA_UTILS:
        try:
            dur = float(probe_media_duration_cached(path, default=0.0))
            if dur > 0.0:
                return dur
        except Exception:
            pass
    ffprobe = shutil.which("ffprobe") or str(Path(FFMPEG_INGEST_BIN).with_name("ffprobe.exe"))
    try:
        res = subprocess.run(
            [
                ffprobe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip())
    except Exception:
        pass
    return 0.0


def parse_srt_file(srt_path: Path) -> list[tuple[float, float, str]]:
    if HAS_MEDIA_UTILS:
        try:
            cues = parse_srt_cues(srt_path)
            if cues:
                return cues
        except Exception:
            pass
    raw = srt_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        return []
    out: list[tuple[float, float, str]] = []
    for blk in re.split(r"\r?\n\s*\r?\n", raw):
        lines = [ln.rstrip("\r") for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        t_idx = 1 if SRT_TIME_RE.search(lines[1]) else 0
        m = SRT_TIME_RE.search(lines[t_idx])
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
        e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
        txt = "\n".join(lines[t_idx + 1 :]).strip()
        if txt and e > s:
            out.append((s, e, txt))
    return out


def write_srt_cues(cues: list[tuple[float, float, str]], out_path: Path) -> int:
    lines: list[str] = []
    idx = 0
    for s, e, txt in cues:
        clean = txt.strip()
        if not clean or e <= s:
            continue
        idx += 1
        lines.append(str(idx))
        lines.append(f"{fmt_srt_ts(s)} --> {fmt_srt_ts(e)}")
        lines.append(clean)
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return idx


# ---------------------------------------------------------------------------
# Stage 1: Red Bee SRT Parsing, Blackdetect, Faster-Whisper, WeSpeaker
# ---------------------------------------------------------------------------

def parse_redbee_srt(srt_path: Path) -> list[EpisodeCue]:
    """
    Parses 10 Play Red Bee Media captions, preserving narrator/BB/stage/SDH signals,
    normalizing currency glitches, and flagging recap intros, outros, and post-ad
    cliffhanger replays.
    """
    raw_cues = parse_srt_file(srt_path)
    cues: list[EpisodeCue] = []

    for idx, (s, e, raw_txt) in enumerate(raw_cues):
        txt = raw_txt.replace("¤", "$")
        txt = re.sub(r"<[^>]+>", "", txt)
        sdh_tags = [m.group(1).strip().upper() for m in SDH_PAREN_RE.finditer(txt)]
        no_sdh = SDH_PAREN_RE.sub(" ", txt)
        no_sdh = " ".join(no_sdh.split()).strip()
        no_sdh = re.sub(r"^\.\.+\s*", "", no_sdh).strip()

        rb_speaker: str | None = None
        m_sp = REDBEE_SPEAKER_RE.match(no_sdh)
        if m_sp:
            cand_sp = m_sp.group(1).strip()
            rest = m_sp.group(2).strip()
            # Keep speaker label when uppercase or known role
            if cand_sp.isupper() or cand_sp.lower() in {"big brother", "bb", "announcer", "narrator"}:
                rb_speaker = cand_sp.title() if cand_sp.upper() != "BB" else "Big Brother"
                no_sdh = rest

        is_narrator = bool(rb_speaker and rb_speaker.lower() in {"announcer", "narrator"})
        is_bb = bool(rb_speaker and rb_speaker.lower() in {"big brother", "bb"})
        if not is_bb and re.match(r"^(?:this is big brother|housemates[,.])", no_sdh, re.IGNORECASE):
            is_bb = True

        stage_sdh = any(
            tok in tag for tag in sdh_tags for tok in ("CHEER", "APPLAUSE", "AUDIENCE")
        )
        is_stage = stage_sdh or (rb_speaker == "Audience") or bool(STAGE_CLUE_RE.search(no_sdh))
        is_day = bool(DAY_ROLLOVER_RE.search(no_sdh))

        cues.append(
            EpisodeCue(
                idx=idx,
                start=round(s, 3),
                end=round(e, 3),
                text=no_sdh,
                redbee_speaker=rb_speaker,
                sdh_tags=sdh_tags,
                is_sdh_only=(len(no_sdh) == 0),
                is_narrator=is_narrator,
                is_big_brother=is_bb,
                is_stage_hint=is_stage,
                is_day_marker=is_day,
            )
        )

    if not cues:
        return cues

    # 1. Detect opening recap / "Tonight..." teaser wrapper
    recap_seen = False
    tonight_seen = False
    recap_end_idx = -1
    for i, c in enumerate(cues):
        if c.start > 210.0:
            break
        if RECAP_START_RE.search(c.text):
            recap_seen = True
        if TONIGHT_PIVOT_RE.search(c.text):
            tonight_seen = True
        if (recap_seen or tonight_seen) and i + 1 < len(cues):
            gap = cues[i + 1].start - c.end
            # Title card / intro music gap marks the end of the opening recap/teaser
            if gap >= 8.0:
                recap_end_idx = i
                break

    if recap_end_idx >= 0:
        for i in range(0, recap_end_idx + 1):
            cues[i].is_recap = True

    # 2. Detect end-of-episode outro / caption credit
    for i in range(len(cues) - 1, max(-1, len(cues) - 25), -1):
        if OUTRO_RE.search(cues[i].text) or any(OUTRO_RE.search(tag) for tag in cues[i].sdh_tags):
            for j in range(i, len(cues)):
                cues[j].is_outro = True
            break

    # 3. Detect post-ad-break cliffhanger replays (strict enough to spare dramatic eviction pauses)
    for i in range(len(cues) - 1):
        gap = cues[i + 1].start - cues[i].end
        if gap < 8.0:
            continue
        pre_cues = [
            c for c in cues[max(0, i - 25) : i + 1]
            if not c.is_sdh_only and len(tokenize(c.text)) >= 4
        ]
        post_start = i + 1
        post_cues = [
            c for c in cues[post_start : min(len(cues), post_start + 30)]
            if (c.start - cues[post_start].start) <= 65.0
            and not c.is_sdh_only
            and len(tokenize(c.text)) >= 4
        ]
        if not pre_cues or not post_cues:
            continue

        matched_post: list[tuple[int, int, float]] = []  # (idx, n_words, score)
        for pc in post_cues:
            p_toks = tokenize(pc.text)
            p_norm = " ".join(p_toks)
            best = max(fuzzy_score(p_norm, normalize_text(bc.text)) for bc in pre_cues)
            if best >= 84.0:
                matched_post.append((pc.idx, len(p_toks), best))

        total_words = sum(w for _, w, _ in matched_post)
        if len(matched_post) >= 3 and total_words >= 15:
            rep_s = matched_post[0][0]
            if (cues[rep_s].start - cues[post_start].start) <= 10.0:
                rep_s = post_start
            rep_e = matched_post[-1][0]
            if (cues[rep_e].end - cues[rep_s].start) <= 45.0:
                for k in range(rep_s, rep_e + 1):
                    cues[k].is_ad_replay = True

        for k in range(max(0, i - 4), i + 1):
            if AD_OUTRO_RE.search(cues[k].text):
                cues[k].is_outro = True

    return cues


def detect_black_breaks(video_path: Path, min_black_sec: float = 0.35) -> list[tuple[float, float]]:
    """Fast FFmpeg blackdetect pass to locate exact broadcast commercial/act fades."""
    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-hide_banner",
        "-i", str(video_path),
        "-vf", f"blackdetect=d={min_black_sec:.2f}:pix_th=0.10",
        "-an",
        "-f", "null",
        "-",
    ]
    print(f"[Video] Scanning black-frame ad/act breaks in {video_path.name}...")
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    breaks: list[tuple[float, float]] = []
    rx = re.compile(r"black_start:([\d.]+)\s+black_end:([\d.]+)")
    for line in res.stderr.splitlines():
        m = rx.search(line)
        if m:
            breaks.append((float(m.group(1)), float(m.group(2))))
    print(f"[Video] Found {len(breaks)} black-frame break(s).")
    return breaks


def extract_wav_16k(video_path: Path, out_wav: Path) -> float:
    cmd = [
        FFMPEG_INGEST_BIN,
        "-y", "-nostdin", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    with wave.open(str(out_wav), "rb") as wf:
        return float(wf.getnframes()) / float(wf.getframerate())


def collect_enrolled_cast_names(voiceprints_dir: Path | None) -> list[str]:
    """Reads enrolled housemate display names from `voice/` for Whisper initial_prompt biasing."""
    if voiceprints_dir is None or not voiceprints_dir.exists():
        return []
    seen: dict[str, str] = {}
    for entry in sorted(voiceprints_dir.iterdir(), key=lambda p: p.name.lower()):
        name_low = entry.name.lower()
        if name_low.startswith((".", "_")) or name_low == "models":
            continue
        display_name: str | None = None
        if entry.is_dir():
            actor_json = entry / "actor.json"
            if actor_json.is_file():
                try:
                    meta = json.loads(actor_json.read_text(encoding="utf-8"))
                    for key in ("name", "display_name", "actor", "speaker"):
                        val = str(meta.get(key) or "").strip()
                        if val:
                            display_name = val
                            break
                except Exception:
                    pass
            if display_name is None:
                samples_dir = entry / "samples"
                has_profile = (
                    (entry / "voiceprint.npy").is_file()
                    or any(entry.glob("*.npy"))
                    or any(entry.glob("sample_*.json"))
                    or (samples_dir.is_dir() and any(samples_dir.glob("*.json")))
                )
                if has_profile:
                    display_name = entry.name.replace("_", " ").replace("-", " ").strip().title()
        elif entry.is_file() and entry.suffix.lower() == ".npy":
            display_name = entry.stem.replace("_", " ").replace("-", " ").strip().title()

        if not display_name:
            continue
        clean = " ".join(display_name.split()).strip()
        key = clean.lower()
        if len(clean) < 2 or key in GENERIC_SPEAKER_ROLES:
            continue
        if key not in seen:
            seen[key] = clean
    return sorted(seen.values(), key=lambda s: s.lower())


def build_whisper_initial_prompt(speakers_dir: Path | None = None) -> str:
    """Builds the shared Whisper initial_prompt enriched with enrolled cast names from `voice/`."""
    names = collect_enrolled_cast_names(speakers_dir)
    if names:
        return f"{WHISPER_BASE_PROMPT} Housemates: {', '.join(names)}."
    return WHISPER_BASE_PROMPT


def _tighten_span_with_rms(
    audio_16k: np.ndarray | None,
    start_s: float,
    end_s: float,
    max_dur: float,
    sr: int = 16000,
) -> tuple[float, float]:
    """Locates the active energy core inside a stretched Whisper boundary/solo word (mirrors trimmer.py)."""
    if audio_16k is None or (end_s - start_s) <= max_dur:
        return start_s, end_s
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(audio_16k), int(round(end_s * sr)))
    seg = audio_16k[i0:i1]
    win = int(0.02 * sr)
    if len(seg) < win * 2:
        return max(start_s, end_s - max_dur), end_s
    n_frames = len(seg) // win
    frames = seg[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    p90 = float(np.percentile(rms, 90))
    if p90 < 1e-4:
        return max(start_s, end_s - max_dur), end_s
    active = np.where(rms >= p90 * 0.15)[0]
    if len(active) == 0:
        return max(start_s, end_s - max_dur), end_s
    a_start = start_s + int(active[0]) * 0.02
    a_end = start_s + (int(active[-1]) + 1) * 0.02
    if (a_end - a_start) > max_dur:
        a_start = max(a_start, a_end - max_dur)
    return max(start_s, a_start), min(end_s, max(a_end, a_start + 0.20))


def _extract_tight_cues(segments, audio_16k: np.ndarray | None = None) -> list[tuple[float, float, str]]:
    """
    Rebuilds tight cues from `segment.words`, splitting conversational turns on >0.70s pauses
    or >=0.25s post-punctuation pauses and tightening stretched solo/boundary words via RMS
    (identical to trimmer._extract_tight_cues so episode and livestream cue boundaries align).
    """
    cues: list[tuple[float, float, str]] = []
    for segment in segments:
        words = getattr(segment, "words", None)
        if not words:
            text = " ".join((getattr(segment, "text", "") or "").split()).strip()
            if text:
                cues.append((float(segment.start), float(segment.end), text))
            continue

        groups: list[list] = []
        for w in words:
            if not getattr(w, "word", None) or not w.word.strip():
                continue
            if not groups:
                groups.append([w])
                continue
            prev_w = groups[-1][-1]
            gap = float(w.start) - float(prev_w.end)
            after_punct = bool(_SENTENCE_END_RE.search(prev_w.word.strip()))
            if gap > MAX_WORD_GAP_SECONDS or (after_punct and gap >= PUNCT_WORD_GAP_SECONDS):
                groups.append([w])
            else:
                groups[-1].append(w)

        for grp in groups:
            text = " ".join("".join(w.word for w in grp).split()).strip()
            if not text:
                continue

            first_w, last_w = grp[0], grp[-1]
            g_start = float(first_w.start)
            g_end = float(last_w.end)

            if len(grp) == 1:
                if (g_end - g_start) > MAX_SINGLE_WORD_SECONDS:
                    g_start, g_end = _tighten_span_with_rms(
                        audio_16k, g_start, g_end, MAX_SINGLE_WORD_SECONDS
                    )
            else:
                if (float(first_w.end) - g_start) > MAX_SINGLE_WORD_SECONDS:
                    g_start, _ = _tighten_span_with_rms(
                        audio_16k, g_start, float(first_w.end), MAX_SINGLE_WORD_SECONDS
                    )
                if (g_end - float(last_w.start)) > MAX_SINGLE_WORD_SECONDS:
                    _, g_end = _tighten_span_with_rms(
                        audio_16k, float(last_w.start), g_end, MAX_SINGLE_WORD_SECONDS
                    )

            if g_end <= g_start:
                g_end = g_start + 0.25

            cues.append((max(0.0, g_start), g_end, text))

    return cues


def _load_wav_16k_float32(wav_path: Path) -> np.ndarray | None:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                return None
            raw = wf.readframes(wf.getnframes())
        if not raw:
            return None
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None


def _transcribe_episode_safe(
    model: Any,
    wav_path: Path,
    audio_16k: np.ndarray | None,
    beam_size: int,
    prompt: str,
) -> list[tuple[float, float, str]]:
    """
    Runs Faster-Whisper across a full episode with automatic fallback on faster-whisper's
    numpy word-alignment/VAD IndexError. When 16 kHz PCM is loaded, keeps cues already
    decoded before the error and resumes from the last completed timestamp.
    """
    attempts: list[tuple[str, dict[str, Any]]] = [
        (
            f"default(beam={beam_size})",
            dict(
                beam_size=beam_size,
                vad_filter=True,
                vad_parameters=dict(WHISPER_VAD_PARAMETERS),
                word_timestamps=True,
                hallucination_silence_threshold=2.0,
            ),
        ),
    ]
    if beam_size > 1:
        attempts.append(
            (
                "beam=1",
                dict(
                    beam_size=1,
                    vad_filter=True,
                    vad_parameters=dict(WHISPER_VAD_PARAMETERS),
                    word_timestamps=True,
                    hallucination_silence_threshold=2.0,
                ),
            )
        )
    attempts.extend(
        [
            (
                "vad_filter=False",
                dict(
                    beam_size=1,
                    vad_filter=False,
                    word_timestamps=True,
                    hallucination_silence_threshold=2.0,
                ),
            ),
            (
                "word_timestamps=False",
                dict(
                    beam_size=1,
                    vad_filter=True,
                    vad_parameters=dict(WHISPER_VAD_PARAMETERS),
                    word_timestamps=False,
                    hallucination_silence_threshold=None,
                ),
            ),
            (
                "vad_filter=False,word_timestamps=False",
                dict(
                    beam_size=1,
                    vad_filter=False,
                    word_timestamps=False,
                    hallucination_silence_threshold=None,
                ),
            ),
        ]
    )

    sr = 16000
    total_sec = (len(audio_16k) / float(sr)) if audio_16k is not None else 0.0
    offset_sec = 0.0
    collected: list[tuple[float, float, str]] = []
    last_err: Exception | None = None

    for label, opts in attempts:
        if audio_16k is not None:
            i0 = int(round(offset_sec * sr))
            if i0 >= len(audio_16k) or (total_sec - offset_sec) < 0.25:
                return collected
            slice_audio = audio_16k[i0:]
            whisper_input: Any = slice_audio
        else:
            slice_audio = None
            whisper_input = str(wav_path)

        raw_segs: list[Any] = []
        try:
            segments_iter, _info = model.transcribe(
                whisper_input,
                language="en",
                temperature=[0.0, 0.2, 0.4],
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                condition_on_previous_text=False,
                initial_prompt=prompt,
                **opts,
            )
            for seg in segments_iter:
                raw_segs.append(seg)
        except IndexError as e:
            last_err = e
            if audio_16k is not None and raw_segs:
                try:
                    partial = [
                        (offset_sec + s_t, offset_sec + e_t, txt)
                        for s_t, e_t, txt in _extract_tight_cues(raw_segs, audio_16k=slice_audio)
                        if len(txt) >= 2 and e_t > s_t
                    ]
                    last_rel_end = max(float(getattr(seg, "end", 0.0)) for seg in raw_segs)
                except Exception as extract_err:
                    print(
                        f"[Whisper Fallback] Partial cue rescue skipped on {label} ({extract_err}); "
                        f"retrying from {fmt_hms(offset_sec)}..."
                    )
                else:
                    collected.extend(partial)
                    if last_rel_end > 0.0:
                        offset_sec = min(total_sec, offset_sec + last_rel_end)
            elif audio_16k is None:
                collected.clear()
            print(
                f"[Whisper Fallback] {wav_path.name} hit IndexError on {label} "
                f"at {fmt_hms(offset_sec)} ({e}); resuming with next fallback..."
            )
        else:
            for s_t, e_t, txt in _extract_tight_cues(raw_segs, audio_16k=slice_audio):
                if len(txt) < 2 or e_t <= s_t:
                    continue
                collected.append((offset_sec + s_t, offset_sec + e_t, txt))
            return collected
    if collected:
        print(
            f"[Whisper Warning] Returning {len(collected)} cue(s) decoded before final error: {last_err}"
        )
        return collected
    raise last_err  # type: ignore[misc]


def run_faster_whisper(
    wav_path: Path,
    model_size: str = "large-v3-turbo",
    device: str = "cuda",
    compute_type: str = "int8",
    beam_size: int = DEFAULT_WHISPER_BEAM_SIZE,
    initial_prompt: str | None = None,
    speakers_dir: Path | None = None,
) -> list[EpisodeCue]:
    """
    Runs Faster-Whisper on CUDA (int8) with word timestamps, tight Silero VAD,
    cast-aware initial_prompt, tight cue splitting, and IndexError fallback mirroring trimmer.py.
    """
    from faster_whisper import WhisperModel

    resolved_dev = device
    if resolved_dev == "auto":
        try:
            import torch
            resolved_dev = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            resolved_dev = "cpu"
    if resolved_dev == "cpu" and compute_type == "float16":
        compute_type = "int8"

    resolved_beam = max(1, int(beam_size))
    prompt = initial_prompt if initial_prompt is not None else build_whisper_initial_prompt(speakers_dir)
    audio_16k = _load_wav_16k_float32(wav_path)

    print(f"[Whisper] Loading {model_size} ({compute_type}, beam={resolved_beam}) on {resolved_dev}...")
    model = None
    cues: list[EpisodeCue] = []
    try:
        model = WhisperModel(model_size, device=resolved_dev, compute_type=compute_type)
        decoded = _transcribe_episode_safe(
            model=model,
            wav_path=wav_path,
            audio_16k=audio_16k,
            beam_size=resolved_beam,
            prompt=prompt,
        )
        for s_t, e_t, txt in decoded:
            cues.append(
                EpisodeCue(
                    idx=len(cues),
                    start=round(s_t, 3),
                    end=round(e_t, 3),
                    text=txt,
                )
            )
        print(f"[Whisper] Transcribed {len(cues)} tight cue(s).")
    finally:
        model = None
        release_vram()
        print("[Whisper] Released model & cleared VRAM.")

    return cues

def tag_cues_with_wespeaker(
    wav_path: Path,
    cues: list[EpisodeCue],
    speakers_dir: Path,
    min_sim: float = 0.45,
    margin: float = 0.04,
) -> int:
    """
    Delegates episode speaker tagging directly to local `speaker_id.SpeakerIdentifier`
    so the exact same checkpoint (`voice/models/...`), multi-exemplar profiles,
    cue-splitting, and local-cast rescue are used as in `trimmer.py`.
    """
    if not cues:
        return 0

    try:
        import speaker_id as local_spkid  # type: ignore
    except Exception as e:
        print(f"[WeSpeaker Warning] Could not import speaker_id.py ({e}); skipping speaker tagging.")
        return 0

    models_subdir = speakers_dir / "models"
    if models_subdir.is_dir():
        local_spkid.DEFAULT_MODELS_DIR = models_subdir

    try:
        ident = local_spkid.SpeakerIdentifier(
            voiceprints_dir=speakers_dir,
            model_name=os.getenv("CW_WESPEAKER_MODEL", "english"),
            device="cpu",
        )
        profiles = ident.load_profiles()
        if not profiles:
            print(f"[WeSpeaker] No enrolled profiles found in {speakers_dir}; skipping speaker ID.")
            return 0

        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        cue_dicts = [
            {
                "time": fmt_hms(c.start),
                "start": c.start,
                "end": c.end,
                "text": c.text,
            }
            for c in cues
        ]
        print(f"[WeSpeaker] Identifying speakers across {len(cue_dicts)} cue(s) ({len(profiles)} enrolled profiles)...")
        ident.identify_cues(
            audio,
            cue_dicts,
            sr=sr,
            min_sim=min_sim,
            margin=margin,
            local_rescue=True,
        )

        # Rebuild cues in-place (preserves Pass 1b multi-speaker splits from speaker_id.py)
        rebuilt: list[EpisodeCue] = []
        tagged_count = 0
        for idx, d in enumerate(cue_dicts):
            spk = d.get("speaker")
            if spk:
                tagged_count += 1
            rebuilt.append(
                EpisodeCue(
                    idx=idx,
                    start=round(float(d["start"]), 3),
                    end=round(float(d["end"]), 3),
                    text=str(d["text"]),
                    speaker=spk,
                )
            )
        cues[:] = rebuilt
        print(f"[WeSpeaker] Tagged {tagged_count}/{len(cues)} episode cue(s) via speaker_id.py.")
        return tagged_count
    except Exception as e:
        print(f"[WeSpeaker Warning] Skipping speaker tagging ({e}). Whisper sidecar will still be saved.")
        return 0


def fuse_whisper_and_redbee(
    whisper_cues: list[EpisodeCue],
    redbee_cues: list[EpisodeCue],
    attach_pad_sec: float = 1.2,
) -> list[EpisodeCue]:
    """
    Transfers Red Bee structural flags (recap, outro, ad_replay, narrator, BB,
    stage, day_marker, fallback speaker) onto exact-timed Whisper cues.
    """
    if not whisper_cues:
        return redbee_cues
    if not redbee_cues:
        return whisper_cues

    for wc in whisper_cues:
        overlapping = [
            rc for rc in redbee_cues
            if rc.end >= (wc.start - attach_pad_sec) and rc.start <= (wc.end + attach_pad_sec)
        ]
        if not overlapping:
            continue
        # Pick strongest overlap by time + text similarity
        wc_norm = normalize_text(wc.text)
        best_rc = max(
            overlapping,
            key=lambda rc: (
                max(0.0, min(wc.end, rc.end) - max(wc.start, rc.start)) * 20.0
                + fuzzy_score(wc_norm, normalize_text(rc.text))
            ),
        )
        wc.redbee_speaker = best_rc.redbee_speaker
        wc.sdh_tags = list(best_rc.sdh_tags)
        wc.is_narrator = best_rc.is_narrator
        wc.is_big_brother = best_rc.is_big_brother or bool(
            re.match(r"^(?:this is big brother|housemates[,.])", wc.text, re.IGNORECASE)
        )
        wc.is_recap = any(rc.is_recap for rc in overlapping)
        wc.is_outro = any(rc.is_outro for rc in overlapping)
        wc.is_ad_replay = any(rc.is_ad_replay for rc in overlapping)
        wc.is_stage_hint = any(rc.is_stage_hint for rc in overlapping)
        wc.is_day_marker = any(rc.is_day_marker for rc in overlapping) or bool(
            DAY_ROLLOVER_RE.search(wc.text)
        )
        if wc.speaker is None and best_rc.redbee_speaker:
            if best_rc.redbee_speaker.lower() not in {"man", "woman", "all", "housemates", "others", "audience"}:
                wc.speaker = best_rc.redbee_speaker

    return whisper_cues


def _effective_silence_gap(
    t0: float,
    t1: float,
    sdh_spans: list[tuple[float, float]] | None,
) -> float:
    """Returns the longest uncovered silent sub-gap after bridging Red Bee non-speech SDH cues."""
    raw_gap = max(0.0, t1 - t0)
    if not sdh_spans or raw_gap <= 0.0:
        return raw_gap
    bridging = sorted(
        (max(t0, s), min(t1, e))
        for s, e in sdh_spans
        if e > t0 and s < t1
    )
    if not bridging:
        return raw_gap
    cursor = t0
    max_sub = 0.0
    for s, e in bridging:
        if s > cursor:
            max_sub = max(max_sub, s - cursor)
        cursor = max(cursor, e)
    return max(max_sub, t1 - cursor)


def partition_episode_scenes(
    cues: list[EpisodeCue],
    black_breaks: list[tuple[float, float]],
    ep_duration: float,
    gap_split_sec: float = 6.5,
    sdh_spans: list[tuple[float, float]] | None = None,
) -> list[EpisodeScene]:
    """
    Partitions episode cues into clean atomic scenes on recap/outro bounds,
    ad-break black frames, post-ad replays, narrator transitions, and long gaps.
    """
    if not cues:
        return []

    def _has_black_between(t0: float, t1: float) -> bool:
        return any(bs <= t1 and be >= t0 for bs, be in black_breaks)

    def _bucket_kind(c: EpisodeCue) -> str:
        if c.is_recap or c.is_outro or c.is_ad_replay:
            return "WRAPPER"
        return "CONTENT"

    groups: list[list[EpisodeCue]] = [[cues[0]]]
    for prev, cur in zip(cues, cues[1:]):
        gap = cur.start - prev.end
        b_prev = _bucket_kind(prev)
        b_cur = _bucket_kind(cur)

        split = False
        if b_prev != b_cur:
            split = True
        elif b_cur == "CONTENT":
            eff_gap = _effective_silence_gap(prev.end, cur.start, sdh_spans)
            recent_speakers = {c.speaker for c in groups[-1][-5:] if c.speaker}
            new_speaker_cut = (
                not black_breaks
                and eff_gap >= 4.5
                and bool(cur.speaker)
                and cur.speaker not in recent_speakers
            )
            if eff_gap >= gap_split_sec:
                split = True
            elif new_speaker_cut:
                split = True
            elif gap >= 2.0 and _has_black_between(prev.end - 0.5, cur.start + 0.5):
                split = True
            elif cur.is_narrator and not prev.is_narrator and gap >= 1.8:
                split = True
            elif WELCOME_BACK_RE.search(cur.text) and gap >= 3.0:
                split = True
            elif cur.is_day_marker and gap >= 3.0:
                split = True

        if split:
            groups.append([cur])
        else:
            groups[-1].append(cur)

    # Merge tiny non-wrapper fragments (< 12s) into neighbors unless separated by a big break
    merged_groups: list[list[EpisodeCue]] = []
    for grp in groups:
        is_wrap = (_bucket_kind(grp[0]) == "WRAPPER")
        dur = grp[-1].end - grp[0].start
        if (
            merged_groups
            and not is_wrap
            and _bucket_kind(merged_groups[-1][0]) != "WRAPPER"
            and dur < 12.0
            and (grp[0].start - merged_groups[-1][-1].end) < 6.0
        ):
            merged_groups[-1].extend(grp)
        else:
            merged_groups.append(grp)

    scenes: list[EpisodeScene] = []
    for idx, grp in enumerate(merged_groups, start=1):
        s_t = max(0.0, grp[0].start - 0.25)
        e_t = min(ep_duration if ep_duration > 0 else grp[-1].end + 0.5, grp[-1].end + 0.35)
        if scenes and s_t < scenes[-1].end_sec:
            mid = round((scenes[-1].end_sec + grp[0].start) / 2.0, 3)
            scenes[-1].end_sec = min(scenes[-1].end_sec, mid)
            s_t = max(s_t, mid)

        spoken = [c for c in grp if not c.is_sdh_only and c.text]
        speech_sec = round(sum(max(0.0, c.end - c.start) for c in spoken), 2)
        speakers = sorted({c.speaker for c in spoken if c.speaker})

        flags: list[str] = []
        if any(c.is_recap for c in grp):
            flags.append("recap")
        if any(c.is_ad_replay for c in grp):
            flags.append("ad_replay")
        if any(c.is_outro for c in grp):
            flags.append("outro")
        if any(c.is_day_marker for c in grp):
            flags.append("day_marker")

        day_hint = None
        for c in spoken:
            if c.is_day_marker:
                low = c.text.lower()
                if "morning" in low or "wake up" in low or "new day" in low:
                    day_hint = "morning"
                elif "goodnight" in low or "good night" in low or "day one done" in low:
                    day_hint = "night"
                break

        if _bucket_kind(grp[0]) == "WRAPPER":
            kind = "WRAPPER"
        else:
            stage_ratio = sum(1 for c in grp if c.is_stage_hint) / float(max(1, len(grp)))
            bb_cues = sum(1 for c in spoken if c.is_big_brother)
            non_bb_speakers = [sp for sp in speakers if sp.lower() not in {"big brother", "narrator", "announcer"}]
            if stage_ratio >= 0.25 or any(WELCOME_BACK_RE.search(c.text) for c in grp[:4]):
                kind = "STAGE"
            elif bb_cues >= 2 and len(non_bb_speakers) <= 2 and (e_t - s_t) <= 240.0:
                kind = "DIARY_ROOM"
            else:
                kind = "HOUSE_SCENE"

        preview_lines = [c.text for c in spoken if not c.is_narrator][:2] or [c.text for c in spoken][:2]
        preview = " / ".join(preview_lines)
        if len(preview) > 105:
            preview = preview[:102].rstrip() + "..."

        label = f"{kind} ({fmt_hms(s_t)}-{fmt_hms(e_t)})"
        if flags:
            label += f" [{'+'.join(flags)}]"

        scenes.append(
            EpisodeScene(
                scene_id=idx,
                start_sec=round(s_t, 3),
                end_sec=round(e_t, 3),
                kind=kind,
                label=label,
                cue_indices=[c.idx for c in grp],
                speech_sec=speech_sec,
                day_hint=day_hint,
                speakers=speakers,
                preview=preview,
                flags=flags,
            )
        )

    return scenes


def build_or_load_sidecar(
    ep_id: str,
    video_path: Path | None,
    srt_path: Path | None,
    sidecar_path: Path,
    speakers_dir: Path,
    whisper_model: str = "large-v3-turbo",
    whisper_device: str = "auto",
    whisper_compute: str = "int8",
    whisper_beam_size: int = DEFAULT_WHISPER_BEAM_SIZE,
    srt_only: bool = False,
    skip_speaker: bool = False,
    skip_blackdetect: bool = False,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    if sidecar_path.exists() and not force_rebuild:
        print(f"[Sidecar] Reusing cached sidecar: {sidecar_path}")
        return json.loads(sidecar_path.read_text(encoding="utf-8"))

    redbee_cues = parse_redbee_srt(srt_path) if (srt_path and srt_path.exists()) else []
    if srt_path and srt_path.exists():
        print(f"[RedBee] Parsed {len(redbee_cues)} caption cue(s) from {srt_path.name}")

    ep_duration = probe_duration_safe(video_path) if (video_path and video_path.exists()) else 0.0
    if ep_duration <= 0.0 and redbee_cues:
        ep_duration = redbee_cues[-1].end + 5.0

    black_breaks: list[tuple[float, float]] = []
    whisper_cues: list[EpisodeCue] = []

    if video_path and video_path.exists() and not srt_only:
        if not skip_blackdetect:
            black_breaks = detect_black_breaks(video_path)
        with tempfile.TemporaryDirectory(prefix=f"ep_align_{ep_id}_") as tmp:
            wav_path = Path(tmp) / f"{ep_id}_16k.wav"
            print(f"[Audio] Extracting 16 kHz mono WAV from {video_path.name}...")
            ep_duration = extract_wav_16k(video_path, wav_path)
            whisper_cues = run_faster_whisper(
                wav_path,
                model_size=whisper_model,
                device=whisper_device,
                compute_type=whisper_compute,
                beam_size=whisper_beam_size,
                speakers_dir=speakers_dir,
            )
            if not skip_speaker:
                tag_cues_with_wespeaker(wav_path, whisper_cues, speakers_dir=speakers_dir)
    elif not redbee_cues:
        raise RuntimeError("Need either --srt (for --srt-only) or --video to build an episode sidecar.")

    sdh_spans = [(c.start, c.end) for c in redbee_cues if c.is_sdh_only]
    fused_cues = fuse_whisper_and_redbee(whisper_cues, redbee_cues)
    scenes = partition_episode_scenes(
        fused_cues, black_breaks, ep_duration, sdh_spans=sdh_spans
    )

    payload = {
        "schema_version": 1,
        "episode_id": ep_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video_path": str(video_path.resolve()) if video_path else None,
        "srt_path": str(srt_path.resolve()) if srt_path else None,
        "duration_sec": round(ep_duration, 3),
        "srt_only": bool(srt_only or video_path is None),
        "black_breaks": [[round(a, 3), round(b, 3)] for a, b in black_breaks],
        "sdh_spans": [[round(a, 3), round(b, 3)] for a, b in sdh_spans],
        "cues": [asdict(c) for c in fused_cues],
        "scenes": [asdict(sc) for sc in scenes],
    }
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Sidecar] Saved {len(scenes)} scene(s) ({len(fused_cues)} cues) -> {sidecar_path}")
    return payload


# ---------------------------------------------------------------------------
# Stage 2: Livestream Indexing & Multi-Day Monotonic Alignment
# ---------------------------------------------------------------------------

def parse_days_range(days_spec: str | None) -> tuple[datetime | None, datetime | None]:
    """
    Parses:
      - '20261101'              -> [2026-11-01 05:00, 2026-11-02 05:00)
      - '20261101..20261103'    -> [2026-11-01 05:00, 2026-11-04 05:00)
      - '20261101,20261102'     -> [min 05:00, max+1d 05:00)
    """
    if not days_spec:
        return None, None
    raw = days_spec.strip()
    parts = re.split(r"\.\.|,|to|-", raw)
    dates = []
    for p in parts:
        digits = re.sub(r"[^0-9]", "", p)
        if len(digits) == 8:
            dates.append(datetime.strptime(digits, "%Y%m%d"))
    if not dates:
        raise ValueError(f"Invalid --days '{days_spec}' (use YYYYMMDD or YYYYMMDD..YYYYMMDD)")
    start_dt = min(dates).replace(hour=5, minute=0, second=0)
    end_dt = (max(dates) + timedelta(days=1)).replace(hour=5, minute=0, second=0)
    return start_dt, end_dt


def collect_livestream_chunks(
    segments_dir: Path,
    burned_dir: Path | None = None,
    prefer_burned: bool = False,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
    include_episode_chunks: bool = False,
) -> list[LiveChunkInfo]:
    folders = [burned_dir, segments_dir] if (prefer_burned and burned_dir) else [segments_dir, burned_dir]
    seen: set[str] = set()
    infos: list[LiveChunkInfo] = []

    for folder in folders:
        if folder is None or not folder.exists():
            continue
        for p in sorted(folder.glob("chunk_*.mp4"), key=lambda x: x.name):
            if p.name in seen or p.stat().st_size == 0:
                continue
            m = EXT_CHUNK_REGEX.match(p.name)
            if not m:
                continue
            if not include_episode_chunks and m.group(2) is not None:
                continue
            c_dt = parse_chunk_dt_safe(p)
            if c_dt is None:
                continue
            if start_dt is not None and c_dt < start_dt:
                continue
            if end_dt is not None and c_dt >= end_dt:
                continue
            dur = probe_duration_safe(p)
            if dur <= 0.0:
                continue
            seen.add(p.name)
            infos.append(
                LiveChunkInfo(
                    name=p.name,
                    path=p,
                    start_dt=c_dt,
                    end_dt=c_dt + timedelta(seconds=dur),
                    duration_sec=dur,
                )
            )

    infos.sort(key=lambda x: (x.start_dt, x.name))
    return infos


def collect_mute_gaps(
    live_chunks: list[LiveChunkInfo],
    mute_dir: Path,
    start_dt: datetime | None = None,
    end_dt: datetime | None = None,
    min_gap_sec: float = 45.0,
) -> list[MuteGap]:
    gaps: list[MuteGap] = []

    # 1. Explicit relocated mute/FISH_CAM chunks
    if mute_dir.exists():
        raw_mutes: list[tuple[datetime, datetime]] = []
        for p in sorted(mute_dir.glob("chunk_*.mp4"), key=lambda x: x.name):
            c_dt = parse_chunk_dt_safe(p)
            if c_dt is None:
                continue
            if start_dt and c_dt < start_dt:
                continue
            if end_dt and c_dt >= end_dt:
                continue
            dur = probe_duration_safe(p) or 60.0
            raw_mutes.append((c_dt, c_dt + timedelta(seconds=dur)))
        raw_mutes.sort(key=lambda x: x[0])
        for ms, me in raw_mutes:
            if gaps and gaps[-1].source == "mute_dir" and (ms - gaps[-1].end_dt).total_seconds() <= 15.0:
                gaps[-1].end_dt = max(gaps[-1].end_dt, me)
                gaps[-1].duration_sec = (gaps[-1].end_dt - gaps[-1].start_dt).total_seconds()
            else:
                gaps.append(MuteGap(ms, me, (me - ms).total_seconds(), "mute_dir"))

    # 2. Wall-clock gaps between surviving segments/ chunks
    for a, b in zip(live_chunks, live_chunks[1:]):
        delta = (b.start_dt - a.end_dt).total_seconds()
        if delta >= min_gap_sec:
            already_covered = any(
                g.start_dt <= a.end_dt + timedelta(seconds=20)
                and g.end_dt >= b.start_dt - timedelta(seconds=20)
                for g in gaps
            )
            if not already_covered:
                gaps.append(MuteGap(a.end_dt, b.start_dt, delta, "segments_gap"))

    gaps.sort(key=lambda g: g.start_dt)
    return gaps


def load_livestream_cues(
    live_chunks: list[LiveChunkInfo],
) -> tuple[list[LiveCue], dict[str, list[int]]]:
    live_cues: list[LiveCue] = []
    shingle_index: dict[str, list[int]] = defaultdict(list)

    for ch in live_chunks:
        srt_p = find_srt_for_clip(ch.path) if HAS_MEDIA_UTILS else ch.path.with_suffix(".srt")
        if srt_p is None or not srt_p.exists():
            continue
        for cs, ce, raw_txt in parse_srt_file(srt_p):
            txt = " ".join(raw_txt.split()).strip()
            if not txt:
                continue
            spk: str | None = None
            m = LIVE_SPEAKER_TAG_RE.match(txt)
            if m:
                spk = m.group(1).strip()
                txt = m.group(2).strip()
            norm = normalize_text(txt)
            toks = tokenize(norm)
            if not toks:
                continue
            idx = len(live_cues)
            w_s = ch.start_dt + timedelta(seconds=max(0.0, cs))
            w_e = ch.start_dt + timedelta(seconds=min(ch.duration_sec, max(cs + 0.1, ce)))
            live_cues.append(
                LiveCue(
                    idx=idx,
                    chunk_name=ch.name,
                    chunk_path=str(ch.path),
                    chunk_start=round(max(0.0, cs), 2),
                    chunk_end=round(min(ch.duration_sec, max(cs + 0.1, ce)), 2),
                    wall_dt=w_s,
                    end_dt=w_e,
                    speaker=spk,
                    text=txt,
                    norm_text=norm,
                    tokens=toks,
                )
            )
            shingles_3 = set(make_shingles(toks, n=3))
            stripped_norm = strip_boilerplate_prefix(norm)
            if stripped_norm and stripped_norm != norm:
                shingles_3.update(make_shingles(tokenize(stripped_norm), n=3))
            for sh in shingles_3:
                shingle_index[sh].append(idx)

    # Prune overly frequent boilerplate shingles so matching stays fast and sharp
    max_df = max(25, len(live_cues) // 250)
    pruned = {k: v for k, v in shingle_index.items() if len(v) <= max_df}
    return live_cues, pruned


def _has_enough_content_words(tokens: list[str], min_content_words: int = 2) -> bool:
    return len({tok for tok in tokens if tok not in STOP_CONTENT_WORDS}) >= min_content_words


def _is_big_brother_ep_cue(ec: dict[str, Any]) -> bool:
    if ec.get("is_big_brother"):
        return True
    spk = (ec.get("speaker") or ec.get("redbee_speaker") or "").strip().lower()
    if spk in {"big brother", "bb"}:
        return True
    raw = (ec.get("text") or "").strip()
    return bool(BOILERPLATE_PREFIX_RE.match(raw))


def _is_big_brother_live_cue(lc: LiveCue) -> bool:
    spk = (lc.speaker or "").strip().lower()
    if spk in {"big brother", "bb"}:
        return True
    return bool(BOILERPLATE_PREFIX_RE.match(lc.norm_text))


def _build_ep_search_units(
    scene_cues: list[dict[str, Any]],
    max_merge_gap: float = 2.0,
    min_content_words: int = 2,
) -> list[tuple[float, tuple[int, ...], str, list[str], str, bool]]:
    """
    Builds 1-cue and adjacent 2-cue merged search units from episode cues so
    Whisper cue-splitting differences between broadcast and livestream still match.
    Returns tuples of (start_sec, cue_indices_tuple, clean_norm, tokens, speaker_lower, is_bb).
    """
    spoken = [
        ec for ec in scene_cues
        if not (
            ec.get("is_sdh_only")
            or ec.get("is_narrator")
            or ec.get("is_recap")
            or ec.get("is_ad_replay")
        )
    ]
    units: list[tuple[float, tuple[int, ...], str, list[str], str, bool]] = []
    for i, ec in enumerate(spoken):
        raw_norm = normalize_text(ec.get("text") or "")
        norm = strip_boilerplate_prefix(raw_norm)
        toks = tokenize(norm)
        spk = (ec.get("speaker") or "").lower()
        is_bb = _is_big_brother_ep_cue(ec)
        if (
            len(toks) >= 4
            and _has_enough_content_words(toks, min_content_words)
            and not BOILERPLATE_ANCHOR_RE.fullmatch(norm)
        ):
            units.append((float(ec["start"]), (int(ec["idx"]),), norm, toks, spk, is_bb))

        if i + 1 < len(spoken):
            nxt = spoken[i + 1]
            if (float(nxt["start"]) - float(ec["end"])) <= max_merge_gap:
                comb_raw = normalize_text(f"{ec.get('text') or ''} {nxt.get('text') or ''}")
                comb_norm = strip_boilerplate_prefix(comb_raw)
                comb_toks = tokenize(comb_norm)
                comb_bb = is_bb and _is_big_brother_ep_cue(nxt)
                if (
                    4 <= len(comb_toks) <= 22
                    and _has_enough_content_words(comb_toks, min_content_words)
                    and not BOILERPLATE_ANCHOR_RE.fullmatch(comb_norm)
                ):
                    units.append(
                        (
                            float(ec["start"]),
                            (int(ec["idx"]), int(nxt["idx"])),
                            comb_norm,
                            comb_toks,
                            spk,
                            comb_bb,
                        )
                    )
    return units


def _score_live_candidate(
    ep_norm: str,
    ep_tok_len: int,
    ep_spk: str,
    live_cues: list[LiveCue],
    l_idx: int,
    max_merge_gap: float = 2.0,
    cast_names: set[str] | None = None,
) -> tuple[float, str | None]:
    """
    Scores an episode unit against a livestream cue, also checking boilerplate-stripped
    text and adjacent split livestream cues (within max_merge_gap seconds in same chunk).
    Returns (score, conflict_reason) where conflict_reason is 'number', 'cast_name', or None.
    """
    lc = live_cues[l_idx]
    candidates: list[str] = [lc.norm_text]
    lc_stripped = strip_boilerplate_prefix(lc.norm_text)
    if lc_stripped and lc_stripped != lc.norm_text:
        candidates.append(lc_stripped)

    # If livestream Whisper split a single episode sentence across two adjacent cues
    if len(lc.tokens) < ep_tok_len:
        if l_idx + 1 < len(live_cues):
            nxt = live_cues[l_idx + 1]
            if (
                nxt.chunk_name == lc.chunk_name
                and 0.0 <= (nxt.wall_dt - lc.end_dt).total_seconds() <= max_merge_gap
                and (len(lc.tokens) + len(nxt.tokens)) <= ep_tok_len + 8
            ):
                candidates.append(strip_boilerplate_prefix(f"{lc.norm_text} {nxt.norm_text}"))
        if l_idx - 1 >= 0:
            prev = live_cues[l_idx - 1]
            if (
                prev.chunk_name == lc.chunk_name
                and 0.0 <= (lc.wall_dt - prev.end_dt).total_seconds() <= max_merge_gap
                and (len(prev.tokens) + len(lc.tokens)) <= ep_tok_len + 8
            ):
                candidates.append(strip_boilerplate_prefix(f"{prev.norm_text} {lc.norm_text}"))

    best_text = max(candidates, key=lambda cand: fuzzy_score(ep_norm, cand))
    sc = fuzzy_score(ep_norm, best_text)
    if ep_spk and lc.speaker and ep_spk == lc.speaker.lower():
        sc += 6.0
    sc = min(100.0, sc)

    if has_number_conflict(ep_norm, best_text):
        return (sc, "number")
    if cast_names and has_cast_name_conflict(ep_norm, best_text, cast_names):
        return (sc, "cast_name")
    return (sc, None)


def match_scene_to_livestream(
    scene: dict[str, Any],
    ep_cues_by_idx: dict[int, dict[str, Any]],
    live_cues: list[LiveCue],
    shingle_index: dict[str, list[int]],
    min_cue_score: float = 72.0,
    min_match_cues: int = 3,
    max_live_cluster_sec: float = 1500.0,
    fallback_index: dict[str, list[int]] | None = None,
    cast_names: set[str] | None = None,
    min_mono_ratio: float = 0.60,
) -> dict[str, Any] | None:
    """
    Matches an episode scene's spoken cues against livestream cues via 3-gram +
    2-gram/skip-bigram fallback retrieval, 1-to-2 cue window scoring, number and
    cast-name conflict guards, top-K candidate retention, monotonic temporal
    clustering, contradicted-boundary / isolated-PA / outlier-tail trimming,
    and PA-template-only scene rejection.
    """
    if not live_cues:
        return None

    # Gather candidate (ep_cue_time, live_cue_idx, score, ep_cue_indices_tuple, is_bb) hits
    hits: list[tuple[float, int, float, tuple[int, ...], bool]] = []
    # Track high-similarity template pairs rejected due to number/cast-name conflicts
    # (ep_cue_time, live_dt, conflict_reason)
    conflicts: list[tuple[float, datetime, str]] = []

    scene_cues = [ep_cues_by_idx[i] for i in scene["cue_indices"] if i in ep_cues_by_idx]
    ep_units = _build_ep_search_units(scene_cues)
    lazy_fb_index: dict[str, list[int]] | None = fallback_index
    resolved_cast = (
        cast_names
        if cast_names is not None
        else collect_known_cast_names(live_cues, ep_cues_by_idx)
    )

    for ep_start, ep_idx_tuple, norm, toks, ep_spk, ep_is_bb in ep_units:
        # 1. Primary 3-gram shingle lookup
        cand_counts: Counter[int] = Counter()
        for sh in make_shingles(toks, n=3):
            for l_idx in shingle_index.get(sh, ()):
                cand_counts[l_idx] += 2

        # 2. Fallback 2-gram + skip-1-bigram lookup when 3-grams miss or cue is short
        if not cand_counts or len(toks) <= 7:
            if lazy_fb_index is None:
                lazy_fb_index = build_fallback_shingle_index(live_cues)
            for sh in make_fallback_shingles(toks):
                for l_idx in lazy_fb_index.get(sh, ()):
                    cand_counts[l_idx] += 1

        if not cand_counts:
            continue

        top_cands = [l_idx for l_idx, _ in cand_counts.most_common(16)]
        scored_cands: list[tuple[float, int, bool]] = []
        for l_idx in top_cands:
            sc, conflict = _score_live_candidate(
                norm, len(toks), ep_spk, live_cues, l_idx, cast_names=resolved_cast
            )
            if conflict is not None:
                if sc >= min_cue_score:
                    conflicts.append((ep_start, live_cues[l_idx].wall_dt, conflict))
                continue
            if sc >= min_cue_score:
                is_bb_hit = ep_is_bb or _is_big_brother_live_cue(live_cues[l_idx])
                scored_cands.append((sc, l_idx, is_bb_hit))

        scored_cands.sort(reverse=True)
        for sc, l_idx, is_bb_hit in scored_cands[:3]:
            hits.append((ep_start, l_idx, sc, ep_idx_tuple, is_bb_hit))

    if len(hits) < 2:
        return None

    # Also detect short cast-name conflicts on adjacent cues inside the scene
    # (e.g., "[Big Brother] Austin and Anita." vs "[Big Brother] Talia and Matthew.")
    if resolved_cast:
        short_name_ep = []
        for ec in scene_cues:
            if ec.get("is_sdh_only") or ec.get("is_narrator"):
                continue
            en = strip_boilerplate_prefix(normalize_text(ec.get("text") or ""))
            e_names = extract_mentioned_cast(en, resolved_cast)
            if e_names and len(en.split()) <= 6:
                short_name_ep.append((float(ec["start"]), en, e_names))
    else:
        short_name_ep = []

    # Cluster hits by livestream wall-clock time (sliding window of max_live_cluster_sec)
    hits_by_live = sorted(hits, key=lambda h: live_cues[h[1]].wall_dt)
    best_cluster: list[tuple[float, int, float, tuple[int, ...], bool]] = []
    best_cluster_weight = 0.0

    for i in range(len(hits_by_live)):
        t0 = live_cues[hits_by_live[i][1]].wall_dt
        raw_window: list[tuple[float, int, float, tuple[int, ...], bool]] = []
        for j in range(i, len(hits_by_live)):
            if (live_cues[hits_by_live[j][1]].wall_dt - t0).total_seconds() > max_live_cluster_sec:
                break
            raw_window.append(hits_by_live[j])

        # Enforce strictly distinct episode cues and livestream cues inside the cluster
        # (prefer highest score, then tighter 1-cue units over 2-cue merged units)
        ranked_window = sorted(
            raw_window,
            key=lambda h: (round(h[2], 2), -len(h[3])),
            reverse=True,
        )
        cluster: list[tuple[float, int, float, tuple[int, ...], bool]] = []
        used_ep_cues: set[int] = set()
        used_live_cues: set[int] = set()
        for h in ranked_window:
            if h[1] in used_live_cues or any(ei in used_ep_cues for ei in h[3]):
                continue
            used_live_cues.add(h[1])
            used_ep_cues.update(h[3])
            cluster.append(h)

        uniq_live = len(cluster)
        if uniq_live < min_match_cues:
            if not (uniq_live == 2 and min_match_cues == 3):
                continue
            by_ep_pair = sorted(cluster, key=lambda h: h[0])
            pair_live_dt = (
                live_cues[by_ep_pair[1][1]].wall_dt - live_cues[by_ep_pair[0][1]].wall_dt
            ).total_seconds()
            pair_ep_dt = by_ep_pair[1][0] - by_ep_pair[0][0]
            pair_content: set[str] = set()
            pair_has_entity = False
            for h in by_ep_pair:
                t_norm = strip_boilerplate_prefix(
                    normalize_text(" ".join(ep_cues_by_idx[ci]["text"] for ci in h[3]))
                )
                pair_content.update(w for w in tokenize(t_norm) if w not in STOP_CONTENT_WORDS)
                if extract_numbers(t_norm) or (
                    resolved_cast and extract_mentioned_cast(t_norm, resolved_cast)
                ):
                    pair_has_entity = True
            if not (
                min(h[2] for h in by_ep_pair) >= 92.0
                and -5.0 <= pair_live_dt <= 45.0
                and 0.0 <= pair_ep_dt <= 45.0
                and (len(pair_content) >= 6 if pair_has_entity else len(pair_content) >= 8)
            ):
                continue
                
        by_ep = sorted(cluster, key=lambda h: h[0])
        mono_pairs = sum(
            1 for a, b in zip(by_ep, by_ep[1:])
            if live_cues[b[1]].wall_dt >= live_cues[a[1]].wall_dt - timedelta(seconds=15)
        )
        mono_ratio = (mono_pairs + 1) / float(max(1, len(by_ep)))
        if mono_ratio < min_mono_ratio:
            continue

        # Reject extreme episode-expansion catchphrase collisions (e.g. 4 min ep matching 10s live)
        ep_span_w = max(h[0] for h in cluster) - min(h[0] for h in cluster)
        live_span_w = (
            max(live_cues[h[1]].end_dt for h in cluster)
            - min(live_cues[h[1]].wall_dt for h in cluster)
        ).total_seconds()
        if ep_span_w > 180.0 and live_span_w < 20.0:
            continue

        weight = sum(h[2] for h in cluster) * (0.5 + 0.5 * mono_ratio)
        if weight > best_cluster_weight:
            best_cluster_weight = weight
            best_cluster = cluster

    if not best_cluster:
        return None

    # Trim stray head/tail hits:
    #   1) Extreme outlier gap > 480s
    #   2) Separated from the next cue by a number/cast-name contradicted template cue
    #   3) Isolated Big Brother PA cue separated by > 45s from the adjacent matched cue
    def _has_conflict_between(
        a_hit: tuple[float, int, float, tuple[int, ...], bool],
        b_hit: tuple[float, int, float, tuple[int, ...], bool],
    ) -> bool:
        live_lo = min(live_cues[a_hit[1]].wall_dt, live_cues[b_hit[1]].wall_dt)
        live_hi = max(live_cues[a_hit[1]].end_dt, live_cues[b_hit[1]].end_dt)
        ep_lo = min(a_hit[0], b_hit[0]) - 2.0
        ep_hi = max(a_hit[0], b_hit[0]) + 2.0
        for c_ep, c_live, _ in conflicts:
            if live_lo <= c_live <= live_hi and ep_lo <= c_ep <= ep_hi:
                return True
        return False

    best_cluster.sort(key=lambda h: live_cues[h[1]].wall_dt)
    pa_trimmed = 0
    while len(best_cluster) > min_match_cues:
        head_gap = (
            live_cues[best_cluster[1][1]].wall_dt - live_cues[best_cluster[0][1]].wall_dt
        ).total_seconds()
        tail_gap = (
            live_cues[best_cluster[-1][1]].wall_dt - live_cues[best_cluster[-2][1]].wall_dt
        ).total_seconds()

        trim_head = (
            head_gap > 480.0
            or _has_conflict_between(best_cluster[0], best_cluster[1])
            or (best_cluster[0][4] and head_gap > 45.0)
        )
        trim_tail = (
            tail_gap > 480.0
            or _has_conflict_between(best_cluster[-2], best_cluster[-1])
            or (best_cluster[-1][4] and tail_gap > 45.0)
        )
        if trim_head and (not trim_tail or head_gap >= tail_gap):
            if best_cluster[0][4]:
                pa_trimmed += 1
            best_cluster.pop(0)
        elif trim_tail:
            if best_cluster[-1][4]:
                pa_trimmed += 1
            best_cluster.pop()
        else:
            break
    
    # Trim weak 1-2 hit outer islands (max score < 84) separated by > 240s from a stronger core
    while len(best_cluster) > min_match_cues:
        trimmed_island = False
        for k in (1, 2):
            if len(best_cluster) - k < min_match_cues:
                continue
            head_island = best_cluster[:k]
            head_gap = (
                live_cues[best_cluster[k][1]].wall_dt
                - live_cues[head_island[-1][1]].end_dt
            ).total_seconds()
            if head_gap > 240.0 and max(h[2] for h in head_island) < 84.0:
                best_cluster = best_cluster[k:]
                trimmed_island = True
                break
            tail_island = best_cluster[-k:]
            tail_gap = (
                live_cues[tail_island[0][1]].wall_dt
                - live_cues[best_cluster[-k - 1][1]].end_dt
            ).total_seconds()
            if tail_gap > 240.0 and max(h[2] for h in tail_island) < 84.0:
                best_cluster = best_cluster[:-k]
                trimmed_island = True
                break
        if not trimmed_island:
            break

    # PA-template-only cluster guard: if ALL matched hits are Big Brother PA lines,
    # reject when a number or cast-name conflict sits right next to the cluster (±20s)
    if all(h[4] for h in best_cluster):
        cl_live_s = live_cues[best_cluster[0][1]].wall_dt - timedelta(seconds=20)
        cl_live_e = live_cues[best_cluster[-1][1]].end_dt + timedelta(seconds=20)
        cl_ep_s = min(h[0] for h in best_cluster) - 20.0
        cl_ep_e = max(h[0] for h in best_cluster) + 20.0
        if any(
            cl_live_s <= c_live <= cl_live_e and cl_ep_s <= c_ep <= cl_ep_e
            for c_ep, c_live, _ in conflicts
        ):
            return None
        if short_name_ep:
            nearby_live_names: set[str] = set()
            for lc in live_cues:
                if cl_live_s <= lc.wall_dt <= cl_live_e and len(lc.tokens) <= 6:
                    nearby_live_names.update(extract_mentioned_cast(lc.norm_text, resolved_cast))
            if nearby_live_names:
                nearby_ep_names: set[str] = set()
                for s_ep, _, e_names in short_name_ep:
                    if cl_ep_s <= s_ep <= cl_ep_e:
                        nearby_ep_names.update(e_names)
                if nearby_ep_names and not any(
                    names_equivalent(a, b) for a in nearby_ep_names for b in nearby_live_names
                ):
                    return None

    live_dts = [live_cues[h[1]].wall_dt for h in best_cluster]
    live_ends = [live_cues[h[1]].end_dt for h in best_cluster]
    live_start_dt = min(live_dts)
    live_end_dt = max(live_ends)

    max_internal_gap = max(
        (
            (live_cues[b[1]].wall_dt - live_cues[a[1]].end_dt).total_seconds()
            for a, b in zip(best_cluster, best_cluster[1:])
        ),
        default=0.0,
    )

    max_hit_score = max(h[2] for h in best_cluster)
    matched_live_sec = sum(
        max(0.0, (live_cues[h[1]].end_dt - live_cues[h[1]].wall_dt).total_seconds())
        for h in best_cluster
    )
    if max_hit_score < 84.0 and max_internal_gap > 180.0:
        return None
    if matched_live_sec < 3.0 and (live_end_dt - live_start_dt).total_seconds() > 120.0:
        return None

    # Calculate livestream speech duration inside [live_start_dt, live_end_dt] for --keep-extended
    live_speech_sec = sum(
        max(0.0, (lc.end_dt - lc.wall_dt).total_seconds())
        for lc in live_cues
        if lc.end_dt >= live_start_dt and lc.wall_dt <= live_end_dt
    )
    ep_speech_sec = float(scene.get("speech_sec") or 0.0)
    coverage_ratio = round(ep_speech_sec / max(1.0, live_speech_sec), 3)
    avg_conf = round(sum(h[2] for h in best_cluster) / float(len(best_cluster)), 1)
    has_wide_gap = bool(max_internal_gap > 240.0 and coverage_ratio < 0.35)

    matched_cue_spans = [
        {
            "chunk": live_cues[h[1]].chunk_name,
            "start_sec": live_cues[h[1]].chunk_start,
            "end_sec": live_cues[h[1]].chunk_end,
            "wall_iso": live_cues[h[1]].wall_dt.isoformat(timespec="milliseconds"),
            "end_iso": live_cues[h[1]].end_dt.isoformat(timespec="milliseconds"),
            "ep_start_sec": round(float(ep_cues_by_idx[h[3][0]]["start"]), 3),
            "ep_end_sec": round(float(ep_cues_by_idx[h[3][-1]]["end"]), 3),
            "score": round(h[2], 1),
        }
        for h in best_cluster
    ]

    return {
        "live_start_iso": live_start_dt.isoformat(timespec="milliseconds"),
        "live_end_iso": live_end_dt.isoformat(timespec="milliseconds"),
        "live_span_sec": round((live_end_dt - live_start_dt).total_seconds(), 1),
        "live_speech_sec": round(live_speech_sec, 1),
        "live_coverage_ratio": coverage_ratio,
        "matched_cue_count": len(best_cluster),
        "confidence": avg_conf,
        "max_internal_live_gap_sec": round(max(0.0, max_internal_gap), 1),
        "has_wide_live_gap": has_wide_gap,
        "pa_boundary_trimmed": pa_trimmed,
        "matched_cue_spans": matched_cue_spans,
    }

def _starts_with_boundary_cue(
    cue_indices: list[int],
    ep_cues_by_idx: dict[int, dict[str, Any]],
) -> bool:
    checked = 0
    for idx in cue_indices:
        c = ep_cues_by_idx.get(idx)
        if not c or c.get("is_sdh_only") or not (c.get("text") or "").strip():
            continue
        if (
            c.get("is_narrator")
            or c.get("is_day_marker")
            or WELCOME_BACK_RE.search(c.get("text") or "")
        ):
            return True
        checked += 1
        if checked >= 2:
            break
    return False


def _consolidate_aligned_scenes(
    plan: list[dict[str, Any]],
    scene_cue_indices: dict[int, list[int]],
    ep_cues_by_idx: dict[int, dict[str, Any]],
    black_breaks: list[tuple[float, float]],
    max_bridge_gap_sec: float = 18.0,
) -> tuple[list[dict[str, Any]], dict[int, list[int]]]:
    """
    Runs AFTER Pass 1 livestream matching and BEFORE Pass 2 slotting:
    - Chains consecutive EPISODE_ONLY montage fragments (no black break, no narrator start)
      when the lead-in is <= 12s, trailing beat is <= 8s, or both fragments are <= 25s.
    - Absorbs tiny <= 6s EPISODE_ONLY tail micro-fragments (e.g. 'No-one will know.') into
      the preceding MATCHED_LIVE scene when no closer EPISODE_ONLY scene follows.
    """
    if not plan:
        return plan, scene_cue_indices

    def _has_black(t0: float, t1: float) -> bool:
        return any(bs <= t1 and be >= t0 for bs, be in black_breaks)

    merged: list[dict[str, Any]] = []
    merged_cues: list[list[int]] = []

    for idx, cur in enumerate(plan):
        cur_cues = list(scene_cue_indices.get(cur["scene_id"], []))
        if not merged or cur["status"] == "SKIP_WRAPPER":
            merged.append(cur)
            merged_cues.append(cur_cues)
            continue

        prev = merged[-1]
        if prev["status"] == "SKIP_WRAPPER":
            merged.append(cur)
            merged_cues.append(cur_cues)
            continue

        ep_gap = float(cur["ep_start_sec"]) - float(prev["ep_end_sec"])
        can_bridge = (
            ep_gap <= max_bridge_gap_sec
            and not _has_black(float(prev["ep_end_sec"]) - 0.5, float(cur["ep_start_sec"]) + 0.5)
            and not _starts_with_boundary_cue(cur_cues, ep_cues_by_idx)
        )

        should_merge = False
        if can_bridge and prev["status"] == "EPISODE_ONLY" and cur["status"] == "EPISODE_ONLY":
            p_dur = float(prev["ep_duration_sec"])
            c_dur = float(cur["ep_duration_sec"])
            if p_dur <= 12.0 or c_dur <= 8.0 or (p_dur <= 25.0 and c_dur <= 25.0 and ep_gap <= 15.5):
                should_merge = True
        elif can_bridge and prev["status"] == "MATCHED_LIVE" and cur["status"] == "EPISODE_ONLY":
            if float(cur["ep_duration_sec"]) <= 6.0:
                nxt = plan[idx + 1] if idx + 1 < len(plan) else None
                nxt_cues = scene_cue_indices.get(nxt["scene_id"], []) if nxt else []
                nxt_prefers_cur = (
                    nxt is not None
                    and nxt["status"] == "EPISODE_ONLY"
                    and (float(nxt["ep_start_sec"]) - float(cur["ep_end_sec"])) < ep_gap
                    and not _starts_with_boundary_cue(nxt_cues, ep_cues_by_idx)
                )
                if not nxt_prefers_cur:
                    should_merge = True

        if should_merge:
            prev["ep_end_sec"] = float(cur["ep_end_sec"])
            prev["ep_duration_sec"] = round(prev["ep_end_sec"] - float(prev["ep_start_sec"]), 2)
            prev["speakers"] = sorted(set(prev.get("speakers") or []) | set(cur.get("speakers") or []))
            prev["flags"] = sorted(set(prev.get("flags") or []) | set(cur.get("flags") or []))
            merged_cues[-1].extend(cur_cues)
        else:
            merged.append(cur)
            merged_cues.append(cur_cues)

    new_cue_map: dict[int, list[int]] = {}
    for new_id, (item, cues) in enumerate(zip(merged, merged_cues), start=1):
        item["scene_id"] = new_id
        new_cue_map[new_id] = cues
    return merged, new_cue_map


def _extract_affinity_tokens(
    cue_indices: list[int],
    ep_cues_by_idx: dict[int, dict[str, Any]],
) -> set[str]:
    toks: set[str] = set()
    for idx in cue_indices:
        c = ep_cues_by_idx.get(idx)
        if not c or c.get("is_sdh_only"):
            continue
        for w in tokenize(c.get("text") or ""):
            if len(w) >= 4 and w not in STOP_AFFINITY_WORDS:
                toks.add(w)
    return toks


def _find_weak_live_hint(
    cue_indices: list[int],
    ep_cues_by_idx: dict[int, dict[str, Any]],
    live_cues: list[LiveCue],
    shingle_index: dict[str, list[int]],
    t_before: datetime,
    t_after: datetime,
    min_score: float = 86.0,
    fallback_index: dict[str, list[int]] | None = None,
    cast_names: set[str] | None = None,
) -> datetime | None:
    """
    Looks for 1-2 high-confidence livestream cue matches strictly inside [t_before, t_after]
    to anchor an EPISODE_ONLY scene's wall-clock placement without promoting it to MATCHED_LIVE.
    """
    if not live_cues or t_after <= t_before:
        return None
    hits: list[tuple[float, int, datetime]] = []
    for idx in cue_indices:
        ec = ep_cues_by_idx.get(idx)
        if not ec or ec.get("is_sdh_only") or ec.get("is_narrator") or ec.get("is_recap") or ec.get("is_ad_replay"):
            continue
        norm = strip_boilerplate_prefix(normalize_text(ec.get("text") or ""))
        toks = tokenize(norm)
        if len(toks) < 4 or BOILERPLATE_ANCHOR_RE.fullmatch(norm) or WEAK_HINT_BOILERPLATE_RE.search(norm):
            continue
        content_words = {w for w in toks if w not in STOP_CONTENT_WORDS and len(w) >= 3}
        if len(content_words) < 2:
            continue

        cand_counts: Counter[int] = Counter()
        for sh in make_shingles(toks, n=3):
            for l_idx in shingle_index.get(sh, ()):
                lc = live_cues[l_idx]
                if t_before <= lc.wall_dt <= t_after:
                    cand_counts[l_idx] += 2
        if not cand_counts and fallback_index is not None:
            for sh in make_fallback_shingles(toks):
                for l_idx in fallback_index.get(sh, ()):
                    lc = live_cues[l_idx]
                    if t_before <= lc.wall_dt <= t_after:
                        cand_counts[l_idx] += 1
        if not cand_counts:
            continue

        ep_spk = (ec.get("speaker") or "").lower()
        best_sc = 0.0
        best_dt: datetime | None = None
        for l_idx, _ in cand_counts.most_common(8):
            lc = live_cues[l_idx]
            sc, conflict = _score_live_candidate(
                norm, len(toks), ep_spk, live_cues, l_idx, cast_names=cast_names
            )
            if conflict is not None:
                continue
            if sc > best_sc:
                best_sc = sc
                best_dt = lc.wall_dt
        if best_dt is not None and best_sc >= min_score:
            hits.append((min(100.0, best_sc), len(content_words), best_dt))

    if not hits:
        return None
    if len(hits) == 1:
        sc, n_cw, dt = hits[0]
        return dt if (sc >= max(min_score, 90.0) and n_cw >= 3) else None
    return max(hits, key=lambda x: (x[0], x[1]))[2]

def align_episode_to_livestream(
    sidecar: dict[str, Any],
    live_chunks: list[LiveChunkInfo],
    mute_gaps: list[MuteGap],
    min_cue_score: float = 72.0,
    min_match_cues: int = 3,
    ep_start_override: datetime | None = None,
) -> dict[str, Any]:
    live_cues, shingle_index = load_livestream_cues(live_chunks)
    fallback_index = build_fallback_shingle_index(live_cues)
    ep_cues_by_idx = {int(c["idx"]): c for c in sidecar["cues"]}
    cast_names = collect_known_cast_names(live_cues, ep_cues_by_idx)
    print(
        f"[Align] Indexed {len(live_cues)} livestream cue(s) across "
        f"{len(live_chunks)} chunk(s) and {len(mute_gaps)} mute/gap window(s)."
    )

    plan: list[dict[str, Any]] = []

    scene_cue_indices: dict[int, list[int]] = {
        int(sc["scene_id"]): list(sc.get("cue_indices") or [])
        for sc in sidecar["scenes"]
    }
    black_breaks = [
        (float(b[0]), float(b[1])) for b in (sidecar.get("black_breaks") or [])
    ]

    # Pass 1: Match each non-wrapper scene to livestream
    for sc in sidecar["scenes"]:
        entry: dict[str, Any] = {
            "scene_id": int(sc["scene_id"]),
            "ep_start_sec": float(sc["start_sec"]),
            "ep_end_sec": float(sc["end_sec"]),
            "ep_duration_sec": round(float(sc["end_sec"]) - float(sc["start_sec"]), 2),
            "kind": sc["kind"],
            "day_hint": sc.get("day_hint"),
            "flags": list(sc.get("flags") or []),
            "speakers": list(sc.get("speakers") or []),
            "preview": sc.get("preview") or "",
            "status": "SKIP_WRAPPER" if sc["kind"] == "WRAPPER" else "EPISODE_ONLY",
            "match": None,
            "insert_dt_iso": None,
            "placement_reason": None,
            "out_of_order": False,
        }
        if sc["kind"] != "WRAPPER":
            m = match_scene_to_livestream(
                sc,
                ep_cues_by_idx,
                live_cues,
                shingle_index,
                min_cue_score=min_cue_score,
                min_match_cues=min_match_cues,
                fallback_index=fallback_index,
                cast_names=cast_names,
            )
            if m is not None:
                entry["status"] = "MATCHED_LIVE"
                entry["match"] = m
                entry["insert_dt_iso"] = m["live_start_iso"]
                entry["placement_reason"] = "matched_live"
        plan.append(entry)
    
    plan, scene_cue_indices = _consolidate_aligned_scenes(
        plan, scene_cue_indices, ep_cues_by_idx, black_breaks
    )

    # Flag out-of-order flashback matches (e.g., episode replays an earlier moment)
    last_anchor_dt: datetime | None = None
    for item in plan:
        if item["status"] == "MATCHED_LIVE" and item["match"]:
            cur_dt = datetime.fromisoformat(item["match"]["live_start_iso"])
            if last_anchor_dt is not None and cur_dt < last_anchor_dt - timedelta(minutes=15):
                item["out_of_order"] = True
            else:
                last_anchor_dt = max(last_anchor_dt, cur_dt) if last_anchor_dt else cur_dt

    # Pass 2: Chronologically slot EPISODE_ONLY scenes between matched anchors
    anchor_indices = [
        i for i, it in enumerate(plan)
        if it["status"] == "MATCHED_LIVE" and not it["out_of_order"]
    ]

    def _slot_run(
        run_indices: list[int],
        t_before: datetime | None,
        t_after: datetime | None,
        anchor_a_idx: int | None = None,
        anchor_b_idx: int | None = None,
    ) -> None:
        if not run_indices:
            return
        # Case A: Opening unmatched scenes (e.g., Ep 1 live launch stage before first house match)
        if t_before is None and t_after is not None:
            cursor = ep_start_override
            if cursor is None:
                total_dur = sum(plan[i]["ep_duration_sec"] for i in run_indices)
                cursor = t_after - timedelta(seconds=total_dur + len(run_indices) + 2)
            for i in run_indices:
                plan[i]["insert_dt_iso"] = cursor.isoformat(timespec="milliseconds")
                plan[i]["placement_reason"] = "before_first_anchor"
                cursor = cursor + timedelta(seconds=max(1.0, plan[i]["ep_duration_sec"] + 1.0))
            return

        # Case B: Trailing unmatched scenes after last anchor
        if t_before is not None and t_after is None:
            cursor = t_before + timedelta(seconds=2)
            for i in run_indices:
                # Prefer an unclaimed mute gap shortly after t_before
                cand_gap = next(
                    (
                        g for g in mute_gaps
                        if not g.claimed
                        and g.start_dt >= cursor - timedelta(seconds=30)
                        and (g.start_dt - cursor).total_seconds() <= (7200 if g.source == "mute_dir" else 3600)
                    ),
                    None,
                )
                if cand_gap is not None:
                    cand_gap.claimed = True
                    plan[i]["insert_dt_iso"] = cand_gap.start_dt.isoformat(timespec="milliseconds")
                    plan[i]["placement_reason"] = f"mute_gap({cand_gap.source})"
                    cursor = cand_gap.end_dt + timedelta(seconds=1)
                else:
                    plan[i]["insert_dt_iso"] = cursor.isoformat(timespec="milliseconds")
                    plan[i]["placement_reason"] = "after_last_anchor"
                    cursor = cursor + timedelta(seconds=2)
            return

        # Case C: Sandwiched between Anchor A (t_before) and Anchor B (t_after)
        if t_before is not None and t_after is not None:
            window_gaps = [
                g for g in mute_gaps
                if not g.claimed and g.end_dt > t_before and g.start_dt < t_after
            ]
            span_sec = max(1.0, (t_after - t_before).total_seconds())
            min_dt = t_before + timedelta(seconds=1)
            max_dt = max(min_dt, t_after - timedelta(seconds=1))
            prev_slot_dt = min_dt

            toks_a = (
                _extract_affinity_tokens(scene_cue_indices.get(plan[anchor_a_idx]["scene_id"], []), ep_cues_by_idx)
                if anchor_a_idx is not None else set()
            )
            toks_b = (
                _extract_affinity_tokens(scene_cue_indices.get(plan[anchor_b_idx]["scene_id"], []), ep_cues_by_idx)
                if anchor_b_idx is not None else set()
            )
            only_a = toks_a - toks_b
            only_b = toks_b - toks_a
            ep_a_end = float(plan[anchor_a_idx]["ep_end_sec"]) if anchor_a_idx is not None else None
            ep_b_start = float(plan[anchor_b_idx]["ep_start_sec"]) if anchor_b_idx is not None else None
            ep_span = (ep_b_start - ep_a_end) if (ep_a_end is not None and ep_b_start is not None) else 0.0

            for pos, i in enumerate(run_indices):
                sc_id = plan[i]["scene_id"]
                sc_cues = scene_cue_indices.get(sc_id, [])
                scene_dur = max(10.0, float(plan[i]["ep_duration_sec"]))

                hint_dt = _find_weak_live_hint(
                    sc_cues,
                    ep_cues_by_idx,
                    live_cues,
                    shingle_index,
                    prev_slot_dt,
                    max_dt,
                    fallback_index=fallback_index,
                    cast_names=cast_names,
                )
                reason_tag = ""
                if hint_dt is not None:
                    target_dt = hint_dt
                    reason_tag = "+hint"
                else:
                    if ep_span > 1.0:
                        frac = max(0.05, min(0.95, (float(plan[i]["ep_start_sec"]) - ep_a_end) / ep_span))
                    else:
                        frac = (pos + 1) / float(len(run_indices) + 1)
                    toks_s = _extract_affinity_tokens(sc_cues, ep_cues_by_idx)
                    ov_a = len(toks_s & only_a)
                    ov_b = len(toks_s & only_b)
                    if ov_b >= ov_a + 2:
                        frac = max(frac, 0.85)
                        reason_tag = "+affB"
                    elif ov_a >= ov_b + 2:
                        frac = min(frac, 0.15)
                        reason_tag = "+affA"
                    target_dt = t_before + timedelta(seconds=span_sec * frac)

                best_choice: tuple[float, datetime, MuteGap] | None = None
                for g in window_gaps:
                    if g.claimed:
                        continue
                    avail_dt = max(prev_slot_dt, g.cursor_dt or g.start_dt)
                    rem_sec = (g.end_dt - avail_dt).total_seconds()
                    if avail_dt >= max_dt or rem_sec < 10.0:
                        continue
                    usable_end = max(avail_dt, g.end_dt - timedelta(seconds=min(scene_dur, rem_sec)))
                    cand_dt = min(max_dt, max(avail_dt, min(target_dt, usable_end)))
                    dist_sec = abs((cand_dt - target_dt).total_seconds())
                    if g.source == "mute_dir" and g.duration_sec >= 300.0:
                        dist_sec *= 0.35
                    source_pen = 0.0 if g.source == "mute_dir" else 300.0
                    short_gap_pen = (
                        900.0
                        if (hint_dt is None and g.duration_sec < 180.0)
                        else 0.0
                    )
                    fit_pen = 0.0 if rem_sec >= scene_dur else 600.0
                    cost = dist_sec + source_pen + short_gap_pen + fit_pen
                    if best_choice is None or (cost, cand_dt) < (best_choice[0], best_choice[1]):
                        best_choice = (cost, cand_dt, g)

                if best_choice is not None:
                    _, slot_dt, g = best_choice
                    next_cur = slot_dt + timedelta(seconds=max(2.0, scene_dur + 2.0))
                    if (g.end_dt - next_cur).total_seconds() < 30.0:
                        g.claimed = True
                    else:
                        g.cursor_dt = next_cur
                    plan[i]["insert_dt_iso"] = slot_dt.isoformat(timespec="milliseconds")
                    plan[i]["placement_reason"] = f"mute_gap({g.source}{reason_tag})"
                else:
                    slot_dt = min(max_dt, max(prev_slot_dt, target_dt))
                    plan[i]["insert_dt_iso"] = slot_dt.isoformat(timespec="milliseconds")
                    plan[i]["placement_reason"] = f"between_anchors{reason_tag}"

                prev_slot_dt = min(max_dt, slot_dt + timedelta(seconds=1))
            return

        # Case D: Zero livestream matches in whole episode (fallback to ep_start_override or first live chunk)
        base = ep_start_override or (live_chunks[0].start_dt if live_chunks else datetime.now())
        cursor = base
        for i in run_indices:
            plan[i]["insert_dt_iso"] = cursor.isoformat(timespec="milliseconds")
            plan[i]["placement_reason"] = "unanchored_fallback"
            cursor = cursor + timedelta(seconds=max(1.0, plan[i]["ep_duration_sec"] + 1.0))

    if not anchor_indices:
        _slot_run([i for i, it in enumerate(plan) if it["status"] == "EPISODE_ONLY"], None, None)
    else:
        # Before first anchor
        _slot_run(
            [i for i in range(0, anchor_indices[0]) if plan[i]["status"] == "EPISODE_ONLY"],
            None,
            datetime.fromisoformat(plan[anchor_indices[0]]["match"]["live_start_iso"]),
        )
        # Between consecutive anchors
        for a_idx, b_idx in zip(anchor_indices, anchor_indices[1:]):
            _slot_run(
                [i for i in range(a_idx + 1, b_idx) if plan[i]["status"] == "EPISODE_ONLY"],
                datetime.fromisoformat(plan[a_idx]["match"]["live_end_iso"]),
                datetime.fromisoformat(plan[b_idx]["match"]["live_start_iso"]),
                anchor_a_idx=a_idx,
                anchor_b_idx=b_idx,
            )
        # After last anchor
        last_a = anchor_indices[-1]
        _slot_run(
            [i for i in range(last_a + 1, len(plan)) if plan[i]["status"] == "EPISODE_ONLY"],
            datetime.fromisoformat(plan[last_a]["match"]["live_end_iso"]),
            None,
        )

    # Ensure strictly unique chunk timestamps for every kept episode scene
    used_stamps: set[str] = set()
    for item in plan:
        if item["status"] == "SKIP_WRAPPER" or not item["insert_dt_iso"]:
            continue
        dt = datetime.fromisoformat(item["insert_dt_iso"])
        while dt.strftime("%Y%m%d_%H%M%S") in used_stamps:
            dt += timedelta(seconds=1)
        used_stamps.add(dt.strftime("%Y%m%d_%H%M%S"))
        item["insert_dt_iso"] = dt.isoformat(timespec="milliseconds")
        item["target_chunk_name"] = (
            f"chunk_{dt.strftime('%Y%m%d_%H%M%S')}_{sidecar['episode_id']}_{item['scene_id']:02d}.mp4"
        )

    aired_spans = [
        {
            "scene_id": it["scene_id"],
            "live_start_iso": it["match"]["live_start_iso"],
            "live_end_iso": it["match"]["live_end_iso"],
            "live_coverage_ratio": it["match"]["live_coverage_ratio"],
            "confidence": it["match"]["confidence"],
            "matched_cue_spans": it["match"]["matched_cue_spans"],
        }
        for it in plan
        if it["status"] == "MATCHED_LIVE" and it["match"]
    ]

    return {
        "schema_version": 1,
        "episode_id": sidecar["episode_id"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video_path": sidecar.get("video_path"),
        "srt_path": sidecar.get("srt_path"),
        "sidecar_path": None,
        "summary": {
            "total_scenes": len(plan),
            "matched_live": sum(1 for x in plan if x["status"] == "MATCHED_LIVE"),
            "episode_only": sum(1 for x in plan if x["status"] == "EPISODE_ONLY"),
            "skipped_wrappers": sum(1 for x in plan if x["status"] == "SKIP_WRAPPER"),
        },
        "aired_live_spans": aired_spans,
        "scenes": plan,
    }


def print_alignment_table(alignment: dict[str, Any]) -> None:
    s = alignment["summary"]
    print(
        f"\n=== Alignment Plan: {alignment['episode_id']} "
        f"(matched={s['matched_live']}, ep_only={s['episode_only']}, wrappers={s['skipped_wrappers']}) ==="
    )
    print(f"{'ID':>3} | {'Ep Range':<17} | {'Status':<13} | {'Target / Placement':<42} | Preview")
    print("-" * 125)
    for sc in alignment["scenes"]:
        ep_rng = f"{fmt_hms(sc['ep_start_sec'])}-{fmt_hms(sc['ep_end_sec'])}"
        st = sc["status"]
        if sc["status"] == "SKIP_WRAPPER":
            target = f"SKIP ({','.join(sc['flags']) or 'wrapper'})"
        elif sc["status"] == "MATCHED_LIVE" and sc["match"]:
            m = sc["match"]
            t_s = datetime.fromisoformat(m["live_start_iso"]).strftime("%m/%d %H:%M:%S")
            t_e = datetime.fromisoformat(m["live_end_iso"]).strftime("%H:%M:%S")
            tags = ""
            if sc.get("out_of_order"):
                tags += " [OOO]"
            if m.get("has_wide_live_gap"):
                tags += " [WIDE_GAP]"
            target = f"LIVE {t_s}-{t_e} (c={m['confidence']:.0f},n={m['matched_cue_count']},cov={m['live_coverage_ratio']:.2f}){tags}"
        else:
            ins = datetime.fromisoformat(sc["insert_dt_iso"]).strftime("%m/%d %H:%M:%S") if sc["insert_dt_iso"] else "N/A"
            target = f"INS {ins} [{sc['kind']}:{sc['placement_reason']}]"
        prev = sc["preview"][:45]
        print(f"{sc['scene_id']:>3} | {ep_rng:<17} | {st:<13} | {target:<42} | {prev}")
    print()


# ---------------------------------------------------------------------------
# Stage 3: Reversible Merge (`--apply-merge`) & Revert (`--revert`)
# ---------------------------------------------------------------------------

def _encode_slice(
    src_video: Path,
    start_sec: float,
    duration_sec: float,
    out_mp4: Path,
    codec: str = "h264_nvenc",
    cq: int = 21,
    target_height: int | None = None,
    target_fps: int | None = None,
) -> bool:
    vf_parts: list[str] = []
    if target_height:
        vf_parts.append(f"scale=-2:{int(target_height)}:flags=lanczos")
    if target_fps:
        vf_parts.append(f"fps={int(target_fps)}")
    # Normalize Full-range (livestream) vs Limited-range (broadcast) to standard TV-range BT.709
    vf_parts.append("scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p")
    vf_arg = ",".join(vf_parts)

    def _build_cmd(enc: str) -> list[str]:
        ffmpeg_exe = FFMPEG_BIN if enc == "h264_nvenc" else FFMPEG_INGEST_BIN
        if enc == "h264_nvenc":
            v_args = [
                "-c:v", "h264_nvenc",
                "-profile:v", NVENC_PROFILE,
                "-level", NVENC_LEVEL,
                "-coder", "cabac",
                "-preset", "p1",
                *(["-tune", NVENC_TUNE] if NVENC_TUNE else []),
                "-rc", "vbr",
                "-cq", str(cq),
                "-b:v", "0",
                "-maxrate", "8M",
                "-bufsize", "16M",
                "-g", "30",
                "-forced-idr", "1",
                "-strict_gop", "1",
                "-rc-lookahead", "0",
                "-surfaces", NVENC_SURFACES,
                "-spatial-aq", "0",
                "-temporal-aq", "0",
            ]
        else:
            v_args = [
                "-c:v", "libx264", "-preset", "veryfast", "-profile:v", "high",
                "-level", "4.1", "-coder", "1", "-crf", str(cq),
                "-g", "30", "-keyint_min", "30", "-sc_threshold", "0",
            ]
        return [
            ffmpeg_exe,
            "-y", "-nostdin", "-loglevel", "error",
            "-ss", f"{max(0.0, start_sec):.3f}",
            "-i", str(src_video),
            "-t", f"{max(0.5, duration_sec):.3f}",
            "-vf", vf_arg,
            *v_args,
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k",
            "-movflags", "+faststart",
            str(out_mp4),
        ]

    res = subprocess.run(_build_cmd(codec), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 and codec == "h264_nvenc":
        nv_lines = res.stderr.decode("utf-8", errors="ignore").strip().splitlines()
        reason = nv_lines[-1] if nv_lines else f"exit {res.returncode}"
        print(f"[Encode Notice] h264_nvenc failed on {out_mp4.name} ({reason}); retrying with libx264...")
        res = subprocess.run(_build_cmd("libx264"), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        print(f"[Encode Error] Failed {out_mp4.name}: {err}", file=sys.stderr)
        out_mp4.unlink(missing_ok=True)
        return False
    return True


def _slice_srt_for_window(
    cues: list[tuple[float, float, str]],
    win_start: float,
    win_end: float,
    out_srt: Path,
) -> int:
    shifted: list[tuple[float, float, str]] = []
    for s, e, txt in cues:
        if e <= win_start or s >= win_end:
            continue
        ns = max(0.0, s - win_start)
        ne = min(win_end - win_start, e - win_start)
        if ne > ns + 0.05:
            shifted.append((ns, ne, txt))
    return write_srt_cues(shifted, out_srt)


def _write_trimmer_sidecar_json(
    mp4_path: Path,
    srt_path: Path,
    chunk_start_dt: datetime,
    is_episode: bool = False,
    episode_status: str | None = None,
) -> Path:
    cues = parse_srt_file(srt_path) if srt_path.exists() else []
    transcripts = [
        {
            "time": (chunk_start_dt + timedelta(seconds=s)).strftime("%H:%M:%S"),
            "start": round(s, 2),
            "end": round(e, 2),
            "chunk": mp4_path.name,
            "text": " ".join(txt.split()),
            "type": "transcript",
        }
        for s, e, txt in cues
    ]
    payload: dict[str, Any] = {
        "chunk": mp4_path.name,
        "is_episode": is_episode,
        "stats": {},
        "transcripts": transcripts,
    }
    if episode_status:
        payload["episode_status"] = episode_status
    json_path = mp4_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return json_path


def _merge_intervals(spans: list[tuple[float, float]], gap_tol: float = 0.5) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: x[0])
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + gap_tol:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


def _plan_cue_mode_scene(
    sc: dict[str, Any],
    ep_id: str,
    cue_gap_sec: float = 60.0,
    cue_pad_sec: float = 3.0,
) -> tuple[list[tuple[datetime, datetime]], list[tuple[float, float, datetime, str]]] | None:
    """
    Splits a MATCHED_LIVE scene into dense live sub-clusters separated by gaps > `cue_gap_sec`,
    replacing only those live sub-clusters and partitioning [ep_start_sec, ep_end_sec] cleanly
    at the matching episode cue midpoints so long un-aired livestream gaps remain untouched.
    Returns `(live_replace_spans, [(ep_s, ep_e, insert_dt, chunk_name), ...])`, or None to
    fall back to whole-scene replacement.
    """
    match = sc.get("match") or {}
    raw_spans = match.get("matched_cue_spans") or []
    if not raw_spans or any("ep_start_sec" not in s or "ep_end_sec" not in s for s in raw_spans):
        return None

    ordered = sorted(raw_spans, key=lambda s: datetime.fromisoformat(s["wall_iso"]))
    clusters: list[list[dict[str, Any]]] = [[ordered[0]]]
    for sp in ordered[1:]:
        prev_end = datetime.fromisoformat(clusters[-1][-1]["end_iso"])
        cur_start = datetime.fromisoformat(sp["wall_iso"])
        if (cur_start - prev_end).total_seconds() <= cue_gap_sec:
            clusters[-1].append(sp)
        else:
            clusters.append([sp])

    # Drop isolated 1-cue strays when multi-cue clusters exist so they don't punch random holes
    multi = [c for c in clusters if len(c) >= 2]
    if multi:
        clusters = multi

    scene_id = int(sc["scene_id"])
    if len(clusters) <= 1:
        c = clusters[0]
        ls = datetime.fromisoformat(c[0]["wall_iso"]) - timedelta(seconds=cue_pad_sec)
        le = datetime.fromisoformat(c[-1]["end_iso"]) + timedelta(seconds=cue_pad_sec)
        ins_dt = datetime.fromisoformat(c[0]["wall_iso"])
        target = f"chunk_{ins_dt.strftime('%Y%m%d_%H%M%S')}_{ep_id}_{scene_id:02d}.mp4"
        return (
            [(ls, le)],
            [(float(sc["ep_start_sec"]), float(sc["ep_end_sec"]), ins_dt, target)],
        )

    # Group clusters monotonically in episode time; if a later live cluster overlaps
    # the previous cluster's episode time (broadcast intercutting), attach its live span
    # to the previous cluster so its livestream audio is still replaced without duplicating.
    mono_clusters: list[dict[str, Any]] = []
    for c in clusters:
        ep_lo = min(float(x["ep_start_sec"]) for x in c)
        ep_hi = max(float(x["ep_end_sec"]) for x in c)
        live_s = datetime.fromisoformat(c[0]["wall_iso"])
        live_e = datetime.fromisoformat(c[-1]["end_iso"])
        if mono_clusters and ep_lo < mono_clusters[-1]["ep_hi"] - 2.0:
            mono_clusters[-1]["live_spans"].append((live_s, live_e))
            mono_clusters[-1]["ep_hi"] = max(mono_clusters[-1]["ep_hi"], ep_hi)
            continue
        mono_clusters.append(
            {
                "ins_dt": live_s,
                "live_spans": [(live_s, live_e)],
                "ep_lo": ep_lo,
                "ep_hi": ep_hi,
            }
        )

    ep_start_all = float(sc["ep_start_sec"])
    ep_end_all = float(sc["ep_end_sec"])

    if len(mono_clusters) <= 1 or (ep_end_all - ep_start_all) < float(len(mono_clusters)) + 0.05:
        all_live_spans = [
            (s - timedelta(seconds=cue_pad_sec), e + timedelta(seconds=cue_pad_sec))
            for mc in mono_clusters
            for s, e in mc["live_spans"]
        ]
        ins_dt = mono_clusters[0]["ins_dt"]
        target = f"chunk_{ins_dt.strftime('%Y%m%d_%H%M%S')}_{ep_id}_{scene_id:02d}.mp4"
        return (all_live_spans, [(ep_start_all, ep_end_all, ins_dt, target)])

    n_clusters = len(mono_clusters)
    cuts = [ep_start_all]
    for cut_idx, (a, b) in enumerate(zip(mono_clusters, mono_clusters[1:]), start=1):
        mid = round((a["ep_hi"] + b["ep_lo"]) / 2.0, 3)
        lo = cuts[-1] + 1.0
        hi = ep_end_all - float(n_clusters - cut_idx)
        mid = round(max(lo, min(hi, mid)), 3)
        cuts.append(mid)
    cuts.append(ep_end_all)

    live_spans: list[tuple[datetime, datetime]] = []
    ep_slices: list[tuple[float, float, datetime, str]] = []
    for idx, (mc, ep_s, ep_e) in enumerate(zip(mono_clusters, cuts[:-1], cuts[1:]), start=1):
        if (ep_e - ep_s) < 0.5:
            continue
        for ls, le in mc["live_spans"]:
            live_spans.append(
                (ls - timedelta(seconds=cue_pad_sec), le + timedelta(seconds=cue_pad_sec))
            )
        part_name = (
            f"chunk_{mc['ins_dt'].strftime('%Y%m%d_%H%M%S')}_{ep_id}_{scene_id:02d}{idx:02d}.mp4"
        )
        ep_slices.append((round(ep_s, 3), round(ep_e, 3), mc["ins_dt"], part_name))

    return (live_spans, ep_slices) if ep_slices else None


def apply_merge(
    alignment_path: Path,
    segments_dir: Path,
    replaced_root: Path,
    codec: str = "h264_nvenc",
    cq: int = 21,
    include_wrappers: bool = False,
    min_remainder_sec: float = 2.0,
    merge_mode: str = "scene",
    merge_cue_gap: float = 60.0,
    merge_cue_pad: float = 3.0,
    keep_extended_ratio: float = 0.0,
) -> int:
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    ep_id = alignment["episode_id"]
    video_path = Path(alignment["video_path"]) if alignment.get("video_path") else None
    if video_path is None or not video_path.exists():
        print(f"[Error] Episode video not found: {video_path}", file=sys.stderr)
        return 1

    sidecar_path = Path(alignment["sidecar_path"]) if alignment.get("sidecar_path") else alignment_path.with_name(f"{ep_id}_sidecar.json")
    if not sidecar_path.exists():
        print(f"[Error] Sidecar JSON not found: {sidecar_path}", file=sys.stderr)
        return 1
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    ep_srt_cues = [
        (
            float(c["start"]),
            float(c["end"]),
            f"[{c['speaker']}] {c['text']}" if c.get("speaker") else c["text"],
        )
        for c in sidecar["cues"]
        if not c.get("is_sdh_only") and (c.get("text") or "").strip()
    ]

    backup_dir = replaced_root / ep_id
    manifest_path = backup_dir / "manifest.json"
    if manifest_path.exists() or any(backup_dir.glob("chunk_*")):
        print(
            f"[Error] {ep_id} already has merge data in {backup_dir}. "
            f"Run `--revert {ep_id}` before re-applying.",
            file=sys.stderr,
        )
        return 1

    backup_dir.mkdir(parents=True, exist_ok=True)
    segments_dir.mkdir(parents=True, exist_ok=True)

    # 1. Plan per-scene livestream replacements and episode slice exports
    live_chunks = collect_livestream_chunks(segments_dir, include_episode_chunks=False)
    replaced_by_chunk: dict[str, list[tuple[float, float]]] = defaultdict(list)
    chunk_lookup = {c.name: c for c in live_chunks}
    planned_ep_exports: list[tuple[int, float, float, datetime, str, str]] = []

    for sc in alignment["scenes"]:
        if sc["status"] == "SKIP_WRAPPER" and not include_wrappers:
            continue
        sc_id = int(sc["scene_id"])
        sc_status = str(sc["status"])

        if sc_status == "MATCHED_LIVE" and sc.get("match"):
            cov = float(sc["match"].get("live_coverage_ratio") or 1.0)
            use_cue_split = (merge_mode == "cue") or (
                keep_extended_ratio > 0.0 and cov < keep_extended_ratio
            )
            cue_plan = (
                _plan_cue_mode_scene(
                    sc,
                    ep_id=ep_id,
                    cue_gap_sec=merge_cue_gap,
                    cue_pad_sec=merge_cue_pad,
                )
                if use_cue_split
                else None
            )
            if use_cue_split and cue_plan is None:
                print(
                    f"[Merge Notice] Scene {sc_id:02d} fell back to scene mode "
                    f"(re-run --episode if alignment JSON predates per-cue ep timestamps)."
                )

            if cue_plan is not None:
                live_spans, ep_parts = cue_plan
                if len(ep_parts) > 1:
                    print(
                        f"[Merge Cue-Mode] Scene {sc_id:02d}: split into {len(ep_parts)} sub-cluster(s), "
                        f"preserving un-aired livestream gaps > {merge_cue_gap:.0f}s."
                    )
                for ls, le in live_spans:
                    for ch in live_chunks:
                        ov_s = max(ls, ch.start_dt)
                        ov_e = min(le, ch.end_dt)
                        if (ov_e - ov_s).total_seconds() >= 0.5:
                            rel_s = max(0.0, (ov_s - ch.start_dt).total_seconds())
                            rel_e = min(ch.duration_sec, (ov_e - ch.start_dt).total_seconds())
                            replaced_by_chunk[ch.name].append((rel_s, rel_e))
                for ep_s, ep_e, ins_dt, target_name in ep_parts:
                    planned_ep_exports.append((sc_id, ep_s, ep_e, ins_dt, target_name, sc_status))
                continue

            ls = datetime.fromisoformat(sc["match"]["live_start_iso"])
            le = datetime.fromisoformat(sc["match"]["live_end_iso"])
            for ch in live_chunks:
                ov_s = max(ls, ch.start_dt)
                ov_e = min(le, ch.end_dt)
                if (ov_e - ov_s).total_seconds() >= 0.5:
                    rel_s = max(0.0, (ov_s - ch.start_dt).total_seconds())
                    rel_e = min(ch.duration_sec, (ov_e - ch.start_dt).total_seconds())
                    replaced_by_chunk[ch.name].append((rel_s, rel_e))

        target_name = sc.get("target_chunk_name")
        if target_name:
            ins_dt = (
                datetime.fromisoformat(sc["insert_dt_iso"])
                if sc.get("insert_dt_iso")
                else datetime.now()
            )
            planned_ep_exports.append(
                (sc_id, float(sc["ep_start_sec"]), float(sc["ep_end_sec"]), ins_dt, target_name, sc_status)
            )

    moved_files: list[dict[str, str]] = []
    created_files: list[str] = []

    def _save_manifest() -> None:
        if not moved_files and not created_files:
            return
        manifest = {
            "episode_id": ep_id,
            "applied_at": datetime.now().isoformat(timespec="seconds"),
            "alignment_path": str(alignment_path.resolve()),
            "moved_files": moved_files,
            "created_files": created_files,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    encoded_scenes = 0
    try:
        # 2. Move replaced livestream chunks to backup & preserve non-overlapping head/tail slices
        for cname, raw_spans in sorted(replaced_by_chunk.items()):
            ch = chunk_lookup[cname]
            merged_rep = _merge_intervals(raw_spans, gap_tol=1.0)

            # Compute surviving non-replaced gaps inside this chunk
            keep_spans: list[tuple[float, float]] = []
            cursor = 0.0
            for rs, re_t in merged_rep:
                if (rs - cursor) >= min_remainder_sec:
                    keep_spans.append((cursor, rs))
                cursor = max(cursor, re_t)
            if (ch.duration_sec - cursor) >= min_remainder_sec:
                keep_spans.append((cursor, ch.duration_sec))

            orig_srt = ch.path.with_suffix(".srt")
            orig_json = ch.path.with_suffix(".json")
            orig_cues = parse_srt_file(orig_srt) if orig_srt.exists() else []

            # Move original .mp4, .srt, and .json to backup_dir
            bak_mp4 = backup_dir / ch.path.name
            shutil.move(str(ch.path), str(bak_mp4))
            moved_files.append({"original": str(ch.path), "backup": str(bak_mp4)})

            if orig_srt.exists():
                bak_srt = backup_dir / orig_srt.name
                shutil.move(str(orig_srt), str(bak_srt))
                moved_files.append({"original": str(orig_srt), "backup": str(bak_srt)})

            if orig_json.exists():
                bak_json = backup_dir / orig_json.name
                shutil.move(str(orig_json), str(bak_json))
                moved_files.append({"original": str(orig_json), "backup": str(bak_json)})

            # Export any kept head/tail/middle slices from the backed-up original
            for k_idx, (ks, ke) in enumerate(keep_spans):
                adj_dt = ch.start_dt + timedelta(seconds=ks)
                tag = "head" if ks <= 0.1 else ("tail" if ke >= ch.duration_sec - 0.1 else f"keep{k_idx}")
                part_mp4 = segments_dir / f"chunk_{adj_dt.strftime('%Y%m%d_%H%M%S')}_{ep_id}_{tag}.mp4"
                part_srt = part_mp4.with_suffix(".srt")
                if _encode_slice(bak_mp4, ks, ke - ks, part_mp4, codec=codec, cq=cq):
                    created_files.append(str(part_mp4))
                    # Always write .srt and .json so trimmer.load_existing_index() marks the chunk ready
                    _slice_srt_for_window(orig_cues, ks, ke, part_srt)
                    created_files.append(str(part_srt))
                    part_json = _write_trimmer_sidecar_json(
                        part_mp4, part_srt, adj_dt, is_episode=False
                    )
                    created_files.append(str(part_json))

        # 3. Encode kept episode scenes (or cue-mode sub-slices) into segments/
        used_targets: set[str] = set()
        for sc_id, ep_s, ep_e, ep_dt, target_name, ep_status in planned_ep_exports:
            while target_name in used_targets or (segments_dir / target_name).exists():
                ep_dt = ep_dt + timedelta(seconds=1)
                suffix = target_name.split(f"_{ep_id}_", 1)[-1]
                target_name = f"chunk_{ep_dt.strftime('%Y%m%d_%H%M%S')}_{ep_id}_{suffix}"
            used_targets.add(target_name)

            out_mp4 = segments_dir / target_name
            out_srt = out_mp4.with_suffix(".srt")
            print(f"[Merge] Encoding scene {sc_id:02d} ({fmt_hms(ep_s)}-{fmt_hms(ep_e)}) -> {out_mp4.name}")
            if _encode_slice(video_path, ep_s, ep_e - ep_s, out_mp4, codec=codec, cq=cq):
                created_files.append(str(out_mp4))
                _slice_srt_for_window(ep_srt_cues, ep_s, ep_e, out_srt)
                created_files.append(str(out_srt))
                out_json = _write_trimmer_sidecar_json(
                    out_mp4, out_srt, ep_dt, is_episode=True, episode_status=ep_status
                )
                created_files.append(str(out_json))
                encoded_scenes += 1

    finally:
        _save_manifest()

    print(
        f"[Done] Merged {ep_id}: encoded {encoded_scenes} episode scene(s), "
        f"archived {len(moved_files)} replaced file(s) -> {backup_dir}"
    )
    return 0


def revert_merge(ep_id_raw: str, replaced_root: Path) -> int:
    ep_id = normalize_ep_id(ep_id_raw)
    backup_dir = replaced_root / ep_id
    manifest_path = backup_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"[Error] No merge manifest found at {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    removed = 0
    for fp_str in manifest.get("created_files") or []:
        p = Path(fp_str)
        if p.exists():
            p.unlink()
            removed += 1

    restored = 0
    for rec in manifest.get("moved_files") or []:
        bak = Path(rec["backup"])
        orig = Path(rec["original"])
        if bak.exists():
            orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(bak), str(orig))
            restored += 1

    manifest_path.unlink(missing_ok=True)
    try:
        backup_dir.rmdir()
    except OSError:
        pass

    print(f"[Revert] {ep_id}: removed {removed} merged file(s), restored {restored} livestream file(s).")
    return 0


# ---------------------------------------------------------------------------
# Stage 4: Unseen-Only Livestream Export (`--exclude-episodes`)
# ---------------------------------------------------------------------------

def _collect_exclusion_windows(
    align_paths: list[Path],
    exclude_mode: str = "scene",
    keep_extended_ratio: float = 0.0,
    merge_gap_sec: float = 60.0,
    cue_pad_sec: float = 5.0,
) -> tuple[list[tuple[datetime, datetime, str]], list[dict[str, Any]]]:
    raw_windows: list[tuple[datetime, datetime, str]] = []
    kept_extended: list[dict[str, Any]] = []

    for ap in align_paths:
        data = json.loads(ap.read_text(encoding="utf-8"))
        ep_id = data.get("episode_id", ap.stem)
        for sp in data.get("aired_live_spans") or []:
            cov = float(sp.get("live_coverage_ratio") or 1.0)
            if keep_extended_ratio > 0.0 and cov < keep_extended_ratio:
                kept_extended.append(
                    {
                        "episode_id": ep_id,
                        "scene_id": sp["scene_id"],
                        "live_start_iso": sp["live_start_iso"],
                        "live_end_iso": sp["live_end_iso"],
                        "coverage_ratio": cov,
                    }
                )
                continue

            if exclude_mode == "cue":
                for cs in sp.get("matched_cue_spans") or []:
                    s_dt = datetime.fromisoformat(cs["wall_iso"]) - timedelta(seconds=cue_pad_sec)
                    e_dt = datetime.fromisoformat(cs["end_iso"]) + timedelta(seconds=cue_pad_sec)
                    raw_windows.append((s_dt, e_dt, ep_id))
            else:
                s_dt = datetime.fromisoformat(sp["live_start_iso"]) - timedelta(seconds=cue_pad_sec)
                e_dt = datetime.fromisoformat(sp["live_end_iso"]) + timedelta(seconds=cue_pad_sec)
                raw_windows.append((s_dt, e_dt, ep_id))

    if not raw_windows:
        return [], kept_extended

    raw_windows.sort(key=lambda x: x[0])
    merged: list[list[Any]] = [[raw_windows[0][0], raw_windows[0][1], {raw_windows[0][2]}]]
    for s_dt, e_dt, ep_id in raw_windows[1:]:
        if (s_dt - merged[-1][1]).total_seconds() <= merge_gap_sec:
            merged[-1][1] = max(merged[-1][1], e_dt)
            merged[-1][2].add(ep_id)
        else:
            merged.append([s_dt, e_dt, {ep_id}])

    return [(a, b, ",".join(sorted(eps))) for a, b, eps in merged], kept_extended


def export_unseen_only(
    align_paths: list[Path],
    segments_dir: Path,
    out_spec: Path,
    out_exclude_json: Path | None,
    days_spec: str | None = None,
    exclude_mode: str = "scene",
    keep_extended_ratio: float = 0.0,
    merge_gap_sec: float = 60.0,
    cue_pad_sec: float = 5.0,
    filter_moments: Path | None = None,
    min_slice_sec: float = 2.0,
) -> int:
    ex_windows, kept_ext = _collect_exclusion_windows(
        align_paths,
        exclude_mode=exclude_mode,
        keep_extended_ratio=keep_extended_ratio,
        merge_gap_sec=merge_gap_sec,
        cue_pad_sec=cue_pad_sec,
    )
    print(
        f"[Unseen] Loaded {len(ex_windows)} exclusion window(s) from {len(align_paths)} episode(s) "
        f"(kept_extended={len(kept_ext)})."
    )

    if out_exclude_json is not None:
        out_exclude_json.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "exclude_mode": exclude_mode,
                    "keep_extended_ratio": keep_extended_ratio,
                    "excluded_windows": [
                        {
                            "start_iso": a.isoformat(timespec="seconds"),
                            "end_iso": b.isoformat(timespec="seconds"),
                            "episodes": eps,
                        }
                        for a, b, eps in ex_windows
                    ],
                    "kept_extended_scenes": kept_ext,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Mode A: Filter an existing highlights.py / map_studio_moments.py moments file
    if filter_moments is not None:
        if not filter_moments.exists():
            print(f"[Error] --filter-moments file not found: {filter_moments}", file=sys.stderr)
            return 1
        chunk_map = {c.name: c for c in collect_livestream_chunks(segments_dir, include_episode_chunks=True)}
        out_lines: list[str] = [
            f"# Unseen-only filtered from {filter_moments.name} on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"# Excluded episodes: {', '.join(p.name for p in align_paths)}",
            "",
        ]
        cur_header: str | None = None
        kept_slices: list[str] = []
        total_kept = 0
        total_dropped = 0

        def _flush_chapter() -> None:
            nonlocal cur_header, kept_slices
            if kept_slices:
                if cur_header:
                    out_lines.append(f"# {cur_header}")
                out_lines.extend(kept_slices)
                out_lines.append("")
            kept_slices = []

        for raw in filter_moments.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                hdr = line.lstrip("#").strip()
                if hdr and not hdr.startswith(("Generated by", "Usage:")):
                    _flush_chapter()
                    cur_header = hdr
                continue
            code = line.split("#", 1)[0].strip()
            if not code.startswith("chunk_"):
                kept_slices.append(line)
                continue
            parts = code.split(":", 1)
            cname = parts[0].strip()
            if EPISODE_SCENE_CHUNK_RE.search(cname):
                total_dropped += 1
                continue
            ch = chunk_map.get(cname)
            if ch is None:
                kept_slices.append(line)
                continue
            if len(parts) > 1 and "-" in parts[1]:
                s_val, e_val = (float(v) for v in parts[1].split("-", 1))
            else:
                s_val, e_val = 0.0, ch.duration_sec

            # Subtract overlapping exclusion windows from [s_val, e_val]
            sub_spans: list[tuple[float, float]] = []
            for ex_s, ex_e, _ in ex_windows:
                ov_s = max(ch.start_dt + timedelta(seconds=s_val), ex_s)
                ov_e = min(ch.start_dt + timedelta(seconds=e_val), ex_e)
                if ov_e > ov_s:
                    sub_spans.append(
                        (
                            (ov_s - ch.start_dt).total_seconds(),
                            (ov_e - ch.start_dt).total_seconds(),
                        )
                    )
            if not sub_spans:
                kept_slices.append(f"{cname}:{fmt_sec_compact(s_val)}-{fmt_sec_compact(e_val)}")
                total_kept += 1
                continue

            cur = s_val
            survived = False
            for rs, re_t in _merge_intervals(sub_spans):
                if (rs - cur) >= min_slice_sec:
                    kept_slices.append(f"{cname}:{fmt_sec_compact(cur)}-{fmt_sec_compact(rs)}")
                    total_kept += 1
                    survived = True
                cur = max(cur, re_t)
            if (e_val - cur) >= min_slice_sec:
                kept_slices.append(f"{cname}:{fmt_sec_compact(cur)}-{fmt_sec_compact(e_val)}")
                total_kept += 1
                survived = True
            if not survived:
                total_dropped += 1

        _flush_chapter()
        out_spec.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
        print(f"[Unseen] Filtered {filter_moments.name}: kept {total_kept} slice(s), dropped {total_dropped} -> {out_spec}")
        return 0

    # Mode B: Export all non-aired livestream chunks/slices in the day window
    s_dt, e_dt = parse_days_range(days_spec)
    if s_dt is None and ex_windows:
        s_dt = ex_windows[0][0].replace(hour=5, minute=0, second=0) - timedelta(days=1)
        e_dt = ex_windows[-1][1] + timedelta(hours=12)

    live_chunks = collect_livestream_chunks(
        segments_dir, start_dt=s_dt, end_dt=e_dt, include_episode_chunks=False
    )
    out_lines = [
        f"# Unseen livestream moments (excluding {', '.join(p.name for p in align_paths)})",
        f"# Usage: python highlights.py --file {out_spec.name} --dry-run",
        "",
    ]
    unseen_sec = 0.0
    aired_sec = 0.0
    slice_count = 0
    block_idx = 0
    prev_end: datetime | None = None

    for ch in live_chunks:
        sub_spans: list[tuple[float, float]] = []
        for ex_s, ex_e, _ in ex_windows:
            ov_s = max(ch.start_dt, ex_s)
            ov_e = min(ch.end_dt, ex_e)
            if ov_e > ov_s:
                sub_spans.append(
                    ((ov_s - ch.start_dt).total_seconds(), (ov_e - ch.start_dt).total_seconds())
                )
        merged_ex = _merge_intervals(sub_spans)
        aired_sec += sum(b - a for a, b in merged_ex)

        cursor = 0.0
        kept_here: list[tuple[float, float]] = []
        for rs, re_t in merged_ex:
            if (rs - cursor) >= min_slice_sec:
                kept_here.append((cursor, rs))
            cursor = max(cursor, re_t)
        if (ch.duration_sec - cursor) >= min_slice_sec:
            kept_here.append((cursor, ch.duration_sec))

        for ks, ke in kept_here:
            sl_start_dt = ch.start_dt + timedelta(seconds=ks)
            if prev_end is None or (sl_start_dt - prev_end).total_seconds() > 90.0:
                block_idx += 1
                out_lines.append(f"# Unseen Block {block_idx:02d} ({sl_start_dt.strftime('%Y-%m-%d %H:%M:%S')})")
            out_lines.append(f"{ch.name}:{fmt_sec_compact(ks)}-{fmt_sec_compact(ke)}")
            unseen_sec += (ke - ks)
            slice_count += 1
            prev_end = ch.start_dt + timedelta(seconds=ke)

    out_spec.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
    print(
        f"[Unseen] Exported {slice_count} slice(s) across {block_idx} unseen block(s) "
        f"(unseen={fmt_hms(unseen_sec)}, excluded={fmt_hms(aired_sec)}) -> {out_spec}"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Align broadcast BBAU episodes against livestream segments/, "
            "reversibly merge them chronologically, or export unseen-only livestream scenes."
        )
    )
    ap.add_argument("--segments-dir", type=Path, default=CHUNK_DIR, help="Livestream segments folder (default: segments).")
    ap.add_argument("--mute-dir", type=Path, default=MUTE_DIR, help="Relocated mute/FISH_CAM chunks folder (default: mute).")
    ap.add_argument("--replaced-dir", type=Path, default=DEFAULT_REPLACED_ROOT, help="Backup folder for replaced livestream chunks.")
    ap.add_argument("--speakers-dir", type=Path, default=Path("voice"), help="Folder containing enrolled WeSpeaker .npy profiles.")

    # Action modes
    ap.add_argument("--episode", default=None, help="Episode ID (e.g. ep01, ep07) for sidecar + dry-run alignment.")
    ap.add_argument("--video", type=Path, default=None, help="Broadcast episode video file (.mp4/.mkv).")
    ap.add_argument("--srt", type=Path, default=None, help="10 Play Red Bee subtitle file (.srt).")
    ap.add_argument("--days", default=None, help="Livestream day window: YYYYMMDD or YYYYMMDD..YYYYMMDD.")
    ap.add_argument("--ep-start-iso", default=None, help="Optional ISO start time for unanchored opening scenes (e.g. Ep 1 launch).")

    # Sidecar options
    ap.add_argument("--sidecar", type=Path, default=None, help="Path to read/write sidecar JSON (default: <ep>_sidecar.json).")
    ap.add_argument("--out-align", type=Path, default=None, help="Path to write alignment plan JSON (default: <ep>_alignment.json).")
    ap.add_argument("--srt-only", action="store_true", help="Fast dry-run using Red Bee SRT only (skips Whisper/WeSpeaker/blackdetect).")
    ap.add_argument("--whisper-model", default="large-v3-turbo", help="Faster-Whisper model size (default: large-v3-turbo).")
    ap.add_argument("--whisper-device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--whisper-compute", default="int8", help="CTranslate2 compute type (default: int8).")
    ap.add_argument("--beam-size", type=int, default=DEFAULT_WHISPER_BEAM_SIZE, help=f"Faster-Whisper beam size (default: {DEFAULT_WHISPER_BEAM_SIZE}).")
    ap.add_argument("--skip-speaker", action="store_true", help="Skip WeSpeaker CPU speaker tagging.")
    ap.add_argument("--skip-blackdetect", action="store_true", help="Skip FFmpeg blackdetect break scan.")
    ap.add_argument("--force-sidecar", action="store_true", help="Rebuild cached sidecar JSON from scratch.")

    # Matching thresholds
    ap.add_argument("--min-cue-score", type=float, default=72.0, help="Minimum fuzzy score (0-100) for a cue match (default: 72).")
    ap.add_argument("--min-match-cues", type=int, default=3, help="Minimum matched cues to confirm a livestream scene (default: 3).")

    # Merge / Revert
    ap.add_argument("--apply-merge", type=Path, default=None, metavar="ALIGN_JSON", help="Apply an alignment JSON into segments/.")
    ap.add_argument("--revert", default=None, metavar="EP_ID", help="Revert a previously merged episode (e.g. ep07).")
    ap.add_argument("--codec", choices=("h264_nvenc", "libx264"), default="h264_nvenc", help="Encoder for merged slices (default: h264_nvenc).")
    ap.add_argument("--cq", type=int, default=21, help="NVENC CQ / x264 CRF quality target (default: 21).")
    ap.add_argument("--include-wrappers", action="store_true", help="Also export recap/teaser WRAPPER scenes during --apply-merge.")
    ap.add_argument(
        "--merge-mode",
        choices=("scene", "cue"),
        default="scene",
        help="Replace full matched livestream scenes ('scene') or only bridged cue clusters ('cue') to keep un-aired livestream depth.",
    )
    ap.add_argument(
        "--merge-cue-gap",
        type=float,
        default=60.0,
        help="In --merge-mode cue (or --keep-extended), preserve un-aired livestream gaps longer than this many seconds (default: 60).",
    )
    ap.add_argument(
        "--merge-cue-pad",
        type=float,
        default=3.0,
        help="Padding (sec) around each replaced cue cluster in --merge-mode cue (default: 3.0).",
    )

    # Unseen-only export
    ap.add_argument("--exclude-episodes", nargs="+", type=Path, default=None, help="Alignment JSON(s) to subtract for unseen-only export.")
    ap.add_argument("--exclude-mode", choices=("scene", "cue"), default="scene", help="Exclude whole matched livestream scenes or cue spans.")
    ap.add_argument("--keep-extended", type=float, default=0.0, help="Keep livestream scene if episode aired < ratio of its speech (e.g. 0.35).")
    ap.add_argument("--exclude-merge-gap", type=float, default=60.0, help="Merge adjacent excluded windows within this many seconds.")
    ap.add_argument("--exclude-pad", type=float, default=5.0, help="Padding (sec) around excluded spans.")
    ap.add_argument("--filter-moments", type=Path, default=None, help="Subtract aired episode spans from an existing moments.txt.")
    ap.add_argument("-o", "--out", type=Path, default=Path("unseen_moments.txt"), help="Output spec path for --exclude-episodes.")
    ap.add_argument("--out-exclude-json", type=Path, default=Path("unseen_exclude_spans.json"), help="Output JSON of merged exclusion windows.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.revert:
        return revert_merge(args.revert, replaced_root=args.replaced_dir)

    if args.apply_merge:
        return apply_merge(
            alignment_path=args.apply_merge,
            segments_dir=args.segments_dir,
            replaced_root=args.replaced_dir,
            codec=args.codec,
            cq=args.cq,
            include_wrappers=args.include_wrappers,
            merge_mode=args.merge_mode,
            merge_cue_gap=args.merge_cue_gap,
            merge_cue_pad=args.merge_cue_pad,
            keep_extended_ratio=args.keep_extended,
        )

    if args.exclude_episodes:
        return export_unseen_only(
            align_paths=args.exclude_episodes,
            segments_dir=args.segments_dir,
            out_spec=args.out,
            out_exclude_json=args.out_exclude_json,
            days_spec=args.days,
            exclude_mode=args.exclude_mode,
            keep_extended_ratio=args.keep_extended,
            merge_gap_sec=args.exclude_merge_gap,
            cue_pad_sec=args.exclude_pad,
            filter_moments=args.filter_moments,
        )

    if not args.episode:
        ap.error("Specify --episode <epNN> (for analyze/align), --apply-merge, --revert, or --exclude-episodes.")

    ep_id = normalize_ep_id(args.episode)
    sidecar_path = args.sidecar or Path(f"{ep_id}_sidecar.json")
    align_path = args.out_align or Path(f"{ep_id}_alignment.json")

    sidecar = build_or_load_sidecar(
        ep_id=ep_id,
        video_path=args.video,
        srt_path=args.srt,
        sidecar_path=sidecar_path,
        speakers_dir=args.speakers_dir,
        whisper_model=args.whisper_model,
        whisper_device=args.whisper_device,
        whisper_compute=args.whisper_compute,
        whisper_beam_size=max(1, int(args.beam_size)),
        srt_only=args.srt_only,
        skip_speaker=args.skip_speaker,
        skip_blackdetect=args.skip_blackdetect,
        force_rebuild=args.force_sidecar,
    )

    s_dt, e_dt = parse_days_range(args.days)
    live_chunks = collect_livestream_chunks(
        args.segments_dir,
        burned_dir=BURNED_DIR if HAS_MEDIA_UTILS else None,
        start_dt=s_dt,
        end_dt=e_dt,
        include_episode_chunks=False,
    )
    mute_gaps = collect_mute_gaps(live_chunks, args.mute_dir, start_dt=s_dt, end_dt=e_dt)
    ep_start_override = datetime.fromisoformat(args.ep_start_iso) if args.ep_start_iso else None

    alignment = align_episode_to_livestream(
        sidecar=sidecar,
        live_chunks=live_chunks,
        mute_gaps=mute_gaps,
        min_cue_score=args.min_cue_score,
        min_match_cues=args.min_match_cues,
        ep_start_override=ep_start_override,
    )
    alignment["sidecar_path"] = str(sidecar_path.resolve())
    align_path.write_text(json.dumps(alignment, indent=2, ensure_ascii=False), encoding="utf-8")

    print_alignment_table(alignment)
    print(f"[Saved] Alignment plan -> {align_path}")
    print(f"[Next]  Review/edit {align_path}, then run: python episode_align.py --apply-merge {align_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())