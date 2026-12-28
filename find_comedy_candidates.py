from __future__ import annotations

import os
import re
import gc
import sys
import time
import wave
import json
import math
import shutil
import argparse
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Any, Literal

# Mirror stream_parser.py: ensure Windows locates cuBLAS/cuDNN/torch DLLs when using CUDA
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
    import soundfile as sf
except ImportError:
    sf = None

try:
    from media_utils import (
        FFMPEG_INGEST_BIN,
        CHUNK_DIR,
        BURNED_DIR,
        CHUNK_NAME_REGEX,
        collect_chunks,
        infer_default_date,
        parse_cutoff_dt,
        filter_after_last_chunk,
        parse_chunk_start_dt,
        probe_media_duration_cached,
        find_srt_for_clip,
        parse_srt_cues,
    )
    HAS_MEDIA_UTILS = True
except ModuleNotFoundError:
    HAS_MEDIA_UTILS = False
    FFMPEG_INGEST_BIN = shutil.which("ffmpeg") or "ffmpeg"
    CHUNK_DIR = Path("segments")
    BURNED_DIR = Path("burned")
    CHUNK_NAME_REGEX = re.compile(r"^chunk_(\d{8}_\d{6})\.mp4$")

# Numeric suffix only: broadcast episode scenes/sub-slices (non-numeric _head/_tail/_keepN are livestream remainders)
EPISODE_SCENE_CHUNK_RE = re.compile(r"_(ep\d+)_\d+\.mp4$", re.IGNORECASE)


def _read_episode_chunk_status(chunk_path: Path) -> str | None:
    """Reads `episode_status` ('EPISODE_ONLY' / 'MATCHED_LIVE') from a merged episode chunk's .json sidecar."""
    if not EPISODE_SCENE_CHUNK_RE.search(chunk_path.name):
        return None
    json_p = chunk_path.with_suffix(".json")
    if not json_p.exists():
        return None
    try:
        data = json.loads(json_p.read_text(encoding="utf-8"))
        st = data.get("episode_status")
        return str(st) if st else None
    except Exception:
        return None


SAMPLE_RATE = 32000

# Lexical cues adapted from content.js + stream_parser.py
# (SDH parentheticals like "(laughs)" are dropped because PANNs detects audio laughter directly)
COMEDY_LEXICAL_RE = re.compile(
    r"\b(kidding|joke|joking|hilarious|ridiculous|no way|seriously|stop it|cracking up|funny|laughing)\b",
    re.IGNORECASE,
)
DRAMA_CUE_RE = re.compile(
    r"\b(shut up|idiot|stupid|moron|worst|hate you|you always|you never|calm down|"
    r"nominate|nomination|eviction|fight|liar|fake|snake)\b|!{2,}",
    re.IGNORECASE,
)
HEARTFELT_CUE_RE = re.compile(
    r"\b(crying|start crying|tears|tear up|miss (?:my|them|home)|family photo\w*|"
    r"growing up|childhood|diagnos\w*|blind(?:ness)?|representation|"
    r"feel(?:s|ing)? (?:terrible|guilty|alone|betrayed|hurt)|"
    r"(?:didn'?t )?have (?:his|her|my|your) back|"
    r"(?:got|have) a crush|open(?:ed|ing)? up|vulnerable|heartbreak|proud of)\b",
    re.IGNORECASE,
)
STORY_CUE_RE = re.compile(
    r"\b(friday night games?|head of house|save power|double eviction|"
    r"alliance|blindside|set[- ]?up|gaslight\w*|manipulat\w*|hypocri\w*|"
    r"double standard|would have (?:saved|dropped)|punishment|trophy|"
    r"final round|clinched?)\b",
    re.IGNORECASE,
)
SWEAR_CUE_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bullshit|asshole|bloody)\b",
    re.IGNORECASE,
)

PANNS_LAUGHTER_LABELS = {
    "Laughter",
    "Giggle",
    "Snicker",
    "Chuckle, chortle",
    "Belly laugh",
}

SIGNAL_BASE_WEIGHTS = {
    "laughter": 3.0,
    "banter": 2.5,
    "heartfelt_cue": 1.75,
    "rms_spike": 1.5,
    "comedy_cue": 1.25,
    "drama_cue": 1.25,
    "story_cue": 1.25,
    "swear_cue": 0.75,
    "comedic_beat": 0.5,
}
WEAK_ONLY_SIGNALS = {"comedic_beat", "swear_cue", "rms_spike"}

GEMINI_VALID_CATEGORIES = (
    "Comedy",
    "Heartfelt",
    "StoryBeat",
    "MaskSlip",
    "Confrontation",
    "Shocking",
)

GEMINI_SYSTEM_PROMPT = """You are an expert reality-TV story editor reviewing a Big Brother Australia transcript window.
Each line has a unique integer line ID marker like [L0142] and optional inline audio tags ([LAUGH 0.82], [BANTER], [RMS +12.4dB]).

TASK:
Find EVERY episode-worthy scene in this window—comedy, drama, heartfelt character moments, and storyline glue. Do NOT bias exclusively toward fights or gossip, and do NOT limit yourself to only the top 1-2 moments; high recall across all six categories matters, while still cutting mundane small talk, routine chores, repetitive filler, and dead air.

CATEGORIES:
- Comedy: jokes, witty banter, deadpan sarcasm, vivid funny personal anecdotes/stories, absurd verbal slips or misunderstandings, ironic callbacks/contrasts, pranks, physical mishaps, or playful game/celebration moments.
- Heartfelt: genuine vulnerability, tears or emotional breakthroughs, moving family/childhood/immigrant/health stories, Big Brother lore, comforting a housemate, sincere guilt/regret, or genuine romantic crushes and confessions.
- StoryBeat: key narrative glue that bridges arcs—private admissions of loyalty or hurt, nickname/feud origins, surprising backstory or past-career reveals, alliance shifts, or decisive game/challenge rounds and trophy celebrations.
- MaskSlip: sudden tone shifts, passive-aggression, hypocrisy, shameless double standards, oblivious ego/privilege slips, gossip/backstabbing, plotting, or someone losing composure.
- Confrontation: heated arguments, personal insults, raised voices, direct call-outs, eviction/nomination clashes.
- Shocking: blunt, taboo, wildly out-of-pocket, or unexpectedly honest remarks/actions causing awkwardness or backlash.

CRITICAL BOUNDARY & COMPLETENESS RULES:
1. NEVER output timestamps or chunk filenames. Return ONLY exact integer line IDs (start_line, end_line) from the [L####] markers present in the input.
2. SETUP RULE: Set start_line to the FIRST line where the topic, anecdote, crush setup, joke, or tension begins (even if 5-15 lines before the punchline or outburst). Never start mid-sentence or mid-argument.
3. FALLOUT RULE: Set end_line to the LAST line of the reaction, laughter, emotional takeaway, awkward silence, or topic shift. Never cut off immediately on the punchline or mid-sentence.
4. TONAL-PIVOT RULE: When a conversation pivots tone (e.g., comedy rant -> heartfelt personal dream, playful teasing -> genuine romantic confession, drama debrief -> quiet vulnerability), NEVER drop the quieter half. Either extend [start_line, end_line] to cover the full arc or emit a second immediately adjacent scene with its own category.
5. MERGE RULE: If two beats belong to the same ongoing scene separated by less than ~30 seconds of filler, merge them into one continuous [start_line, end_line] scene.
6. SPARSE-DIALOGUE & SHORT GEMS: Keep decisive challenge/game rounds, physical comedy, trophy celebrations, ironic callbacks, and sharp 5-15 line deadpan contrasts even when dialogue is brief or untagged.
7. ACOUSTIC CLUES: Treat [LAUGH], [BANTER], and [RMS] tags as strong hints to inspect surrounding lines, but still reject boring false positives (doors, singing, mic bumps, coughing) and still keep quiet heartfelt, deadpan, or passive-aggressive scenes that have no tags.
8. RATING: Rate each kept scene 1 to 5 (3 = solid clip or useful story glue, 4 = strong highlight or moving character moment, 5 = must-include centerpiece). Return an empty scenes list if nothing in the window is worth keeping.
9. TITLE: Write a short, punchy 4-10 word chapter title without category prefixes or hashtags.
10. BROADCAST INSERT TAGS: Lines tagged [EP##] or [EP##-ONLY] come from the broadcast episode (Diary Rooms, voiceovers, or un-aired scenes slotted into nearby mute gaps). Never swallow an unrelated [EP##-ONLY] insert into the middle of an ongoing livestream conversation—emit it as its own separate scene if it is worth keeping.
"""


@dataclass
class ChunkSegment:
    """Represents a single source media file placed onto a block's audio timeline."""

    src_path: Path
    start_dt: datetime | None
    timeline_start: float
    timeline_end: float
    srt_path: Path | None = None
    cues: list[tuple[float, float, str]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.timeline_end - self.timeline_start)


@dataclass
class AudioBlock:
    """Contiguous audio block stitched into one 32 kHz mono WAV for boundary-safe analysis."""

    block_index: int
    wav_path: Path
    duration_sec: float
    segments: list[ChunkSegment]
    is_chunk_mode: bool = True


@dataclass
class RawTrigger:
    """A single unmerged detection event within an AudioBlock."""

    start_sec: float
    end_sec: float
    raw_start_sec: float
    raw_end_sec: float
    signal_type: str
    tag: str
    strength: float = 1.0


@dataclass
class TaggedLine:
    """A numbered transcript line (or virtual non-speech burst) with inline acoustic tags."""

    line_id: int
    block_index: int
    block_start: float
    block_end: float
    chunk: str
    chunk_start: float
    chunk_end: float
    wall_time: str
    text: str
    wall_iso: str | None = None
    end_iso: str | None = None
    audio_tags: list[str] = field(default_factory=list)
    is_virtual: bool = False

    def format_for_prompt(self) -> str:
        tags_prefix = (" ".join(self.audio_tags) + " ") if self.audio_tags else ""
        return f"[L{self.line_id:04d}] {self.wall_time} {tags_prefix}{self.text}".strip()


@dataclass
class GeminiWindow:
    """One prompt payload containing numbered + audio-tagged lines for Gemini refinement."""

    window_index: int
    label: str
    block_indices: list[int]
    line_ids: set[int]
    prompt_text: str


def fmt_hms(sec: float) -> str:
    sec_int = max(0, int(round(sec)))
    h, rem = divmod(sec_int, 3600)
    m, s_int = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s_int:02d}"


def resolve_device(requested: str) -> str:
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        if req == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            print("[Device Warning] CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def release_vram() -> None:
    """Runs garbage collection and clears CUDA VRAM cache after caller drops model refs."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def read_mono_wav_float32(wav_path: Path | str) -> tuple[np.ndarray, int]:
    """Reads a WAV file into a mono float32 array in [-1.0, 1.0], using soundfile or stdlib wave."""
    if sf is not None:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, int(sr)

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise RuntimeError(f"Unsupported WAV sample width ({sampwidth} bytes) without soundfile installed.")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, int(sr)


def wav_duration_sec(wav_path: Path | str) -> float:
    """Returns exact WAV duration in seconds."""
    if sf is not None:
        info = sf.info(str(wav_path))
        return float(info.frames) / float(info.samplerate)
    with wave.open(str(wav_path), "rb") as wf:
        return float(wf.getnframes()) / float(wf.getframerate())


def _extract_pcm_s16le(media_path: Path, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Decodes any video/audio file to mono s16le PCM bytes at `sample_rate` via FFmpeg."""
    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-loglevel", "error",
        "-threads", "2",
        "-i", str(media_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "s16le",
        "pipe:1",
    ]
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )

    proc = subprocess.run(cmd, **popen_kwargs, timeout=300)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg audio decode failed for {media_path.name}: {err}")
    pcm = proc.stdout
    usable = len(pcm) - (len(pcm) % 2)
    return pcm[:usable]


def extract_mono_wav(media_path: str | Path, out_wav: str | Path, sample_rate: int = SAMPLE_RATE) -> float:
    """Extracts mono 16-bit WAV audio from a single media file and returns exact duration in seconds."""
    cmd = [
        FFMPEG_INGEST_BIN,
        "-y",
        "-nostdin",
        "-loglevel", "error",
        "-i", str(media_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
    return wav_duration_sec(out_wav)


def group_chunks_into_blocks(
    chunks: list[Path],
    max_gap_sec: float = 90.0,
    max_block_minutes: float = 30.0,
) -> list[list[Path]]:
    """
    Splits chronologically sorted chunks into contiguous blocks:
    - Starts a new block whenever a real wall-clock gap exceeds `max_gap_sec`.
    - Isolates standalone EPISODE_ONLY inserts (and episode/livestream switches across
      >20s gaps) so AI Studio never merges an unrelated broadcast clip into a livestream chat.
    - Caps block length at `max_block_minutes` to keep WAV RAM & 3GB VRAM usage bounded.
    """
    if not chunks:
        return []

    max_block_sec = max(60.0, max_block_minutes * 60.0)
    blocks: list[list[Path]] = []
    cur_block: list[Path] = []
    cur_block_dur = 0.0
    prev_end_dt: datetime | None = None
    prev_is_ep = False
    prev_is_ep_only = False

    for chunk in chunks:
        c_start = parse_chunk_start_dt(chunk)
        c_dur = probe_media_duration_cached(chunk, default=60.0)
        if c_dur <= 0.0:
            continue

        cur_is_ep = bool(EPISODE_SCENE_CHUNK_RE.search(chunk.name))
        cur_is_ep_only = cur_is_ep and (_read_episode_chunk_status(chunk) == "EPISODE_ONLY")
        wall_gap = (c_start - prev_end_dt).total_seconds() if prev_end_dt is not None else 0.0

        gap_exceeded = prev_end_dt is not None and wall_gap > max_gap_sec
        ep_only_boundary = bool(cur_block) and (cur_is_ep_only or prev_is_ep_only)
        ep_gap_boundary = bool(cur_block) and (cur_is_ep != prev_is_ep) and wall_gap > 20.0
        dur_exceeded = bool(cur_block) and (cur_block_dur + c_dur) > max_block_sec

        if cur_block and (gap_exceeded or ep_only_boundary or ep_gap_boundary or dur_exceeded):
            blocks.append(cur_block)
            cur_block = []
            cur_block_dur = 0.0

        cur_block.append(chunk)
        cur_block_dur += c_dur
        prev_end_dt = c_start + timedelta(seconds=c_dur)
        prev_is_ep = cur_is_ep
        prev_is_ep_only = cur_is_ep_only

    if cur_block:
        blocks.append(cur_block)
    return blocks


def build_chunk_audio_block(
    block_index: int,
    chunk_paths: list[Path],
    tmpdir: Path,
    sample_rate: int = SAMPLE_RATE,
    decode_audio: bool = True,
) -> AudioBlock | None:
    """
    Stitches a contiguous list of chunks into one 32 kHz mono WAV with sample-exact
    timeline offsets and loads each chunk's matching .srt sidecar.
    If `decode_audio=False` (SRT-only mode), skips FFmpeg audio decoding and uses probed durations.
    """
    wav_path = tmpdir / f"block_{block_index:03d}.wav"
    segments: list[ChunkSegment] = []

    if not decode_audio:
        cursor_sec = 0.0
        for chunk_path in chunk_paths:
            dur = probe_media_duration_cached(chunk_path, default=60.0) if HAS_MEDIA_UTILS else 60.0
            if dur <= 0.0:
                continue
            srt_path = find_srt_for_clip(chunk_path) if HAS_MEDIA_UTILS else None
            cues = parse_srt_cues(srt_path) if (srt_path and HAS_MEDIA_UTILS) else []
            start_dt = parse_chunk_start_dt(chunk_path) if HAS_MEDIA_UTILS else None
            segments.append(
                ChunkSegment(
                    src_path=chunk_path,
                    start_dt=start_dt,
                    timeline_start=cursor_sec,
                    timeline_end=cursor_sec + dur,
                    srt_path=srt_path,
                    cues=cues,
                )
            )
            cursor_sec += dur
        if not segments:
            return None
        return AudioBlock(
            block_index=block_index,
            wav_path=wav_path,
            duration_sec=cursor_sec,
            segments=segments,
            is_chunk_mode=True,
        )

    cursor_samples = 0
    bytes_per_sample = 2

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(bytes_per_sample)
        wf.setframerate(sample_rate)

        for chunk_path in chunk_paths:
            try:
                pcm = _extract_pcm_s16le(chunk_path, sample_rate=sample_rate)
            except Exception as e:
                print(f"[Audio Warning] Skipping {chunk_path.name}: {e}")
                continue
            if not pcm:
                continue

            wf.writeframes(pcm)
            n_samples = len(pcm) // bytes_per_sample
            t_start = cursor_samples / float(sample_rate)
            cursor_samples += n_samples
            t_end = cursor_samples / float(sample_rate)

            srt_path = find_srt_for_clip(chunk_path) if HAS_MEDIA_UTILS else None
            cues = parse_srt_cues(srt_path) if (srt_path and HAS_MEDIA_UTILS) else []
            start_dt = parse_chunk_start_dt(chunk_path) if HAS_MEDIA_UTILS else None

            segments.append(
                ChunkSegment(
                    src_path=chunk_path,
                    start_dt=start_dt,
                    timeline_start=t_start,
                    timeline_end=t_end,
                    srt_path=srt_path,
                    cues=cues,
                )
            )

    if not segments or cursor_samples == 0:
        wav_path.unlink(missing_ok=True)
        return None

    return AudioBlock(
        block_index=block_index,
        wav_path=wav_path,
        duration_sec=cursor_samples / float(sample_rate),
        segments=segments,
        is_chunk_mode=True,
    )


def build_single_file_block(
    media_path: Path,
    srt_path: Path | None,
    tmpdir: Path,
    sample_rate: int = SAMPLE_RATE,
    decode_audio: bool = True,
) -> AudioBlock:
    """Wraps a standalone MP4/MKV/WAV file (plus optional SRT) into a single AudioBlock."""
    wav_path = tmpdir / "block_000.wav"
    if decode_audio:
        dur = extract_mono_wav(media_path, wav_path, sample_rate=sample_rate)
    elif HAS_MEDIA_UTILS:
        dur = probe_media_duration_cached(media_path, default=0.0)
    else:
        dur = 0.0

    resolved_srt = srt_path
    if resolved_srt is None:
        auto_srt = media_path.with_suffix(".srt")
        if auto_srt.exists() and auto_srt.stat().st_size > 0:
            resolved_srt = auto_srt

    cues: list[tuple[float, float, str]] = []
    if resolved_srt and resolved_srt.exists():
        if HAS_MEDIA_UTILS:
            cues = parse_srt_cues(resolved_srt)
        else:
            cues = _parse_srt_fallback(resolved_srt)

    if dur <= 0.0 and cues:
        dur = max(e for _, e, _ in cues) + 5.0

    seg = ChunkSegment(
        src_path=media_path,
        start_dt=None,
        timeline_start=0.0,
        timeline_end=dur,
        srt_path=resolved_srt,
        cues=cues,
    )
    return AudioBlock(
        block_index=0,
        wav_path=wav_path,
        duration_sec=dur,
        segments=[seg],
        is_chunk_mode=False,
    )


def _parse_srt_fallback(srt_path: Path) -> list[tuple[float, float, str]]:
    """Minimal fallback SRT parser when running standalone without media_utils.py."""
    time_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
    )
    raw = srt_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        return []
    cues: list[tuple[float, float, str]] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw):
        lines = [ln.rstrip("\r") for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        t_idx = 1 if time_re.search(lines[1]) else 0
        m = time_re.search(lines[t_idx])
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
        e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
        text = "\n".join(lines[t_idx + 1 :]).strip()
        if text and e > s:
            cues.append((s, e, text))
    return cues


def detect_rms_spikes(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_sec: float = 0.5,
    baseline_steps: int = 10,
    min_jump_db: float = 11.0,
    min_peak_db: float = -20.0,
    cooldown_sec: float = 10.0,
    pad_before: float = 6.0,
    pad_after: float = 6.0,
) -> list[RawTrigger]:
    """
    Rolling-median loudness spike detector anchored to block-level dialogue loudness
    so normal speech resuming after a quiet pause doesn't fire false spikes.
    """
    hop_samples = max(1, int(round(hop_sec * sr)))
    n_hops = len(audio) // hop_samples
    if n_hops <= baseline_steps:
        return []

    frames = audio[: n_hops * hop_samples].reshape(n_hops, hop_samples)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-5))

    active_db = db[db > -45.0]
    block_floor_db = float(np.percentile(active_db, 75)) + 3.0 if len(active_db) >= 20 else min_peak_db
    eff_min_peak = max(min_peak_db, block_floor_db)

    hits: list[RawTrigger] = []
    cooldown_steps = max(1, int(round(cooldown_sec / hop_sec)))
    i = baseline_steps
    while i < n_hops:
        baseline_db = float(np.median(db[i - baseline_steps : i]))
        curr_db = float(db[i])
        jump = curr_db - baseline_db
        if jump >= min_jump_db and curr_db > eff_min_peak:
            t = i * hop_sec
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, t - pad_before),
                    end_sec=t + pad_after,
                    raw_start_sec=max(0.0, t - 0.5),
                    raw_end_sec=t + 1.5,
                    signal_type="rms_spike",
                    tag=f"rms_spike(+{jump:.1f}dB,peak={curr_db:.1f}dB)",
                    strength=round(jump, 2),
                )
            )
            i += cooldown_steps
        else:
            i += 1
    return hits


def load_episode_exclusion_windows(
    align_paths: list[Path],
    exclude_mode: str = "scene",
    keep_extended_ratio: float = 0.0,
    merge_gap_sec: float = 60.0,
    cue_pad_sec: float = 5.0,
) -> tuple[list[tuple[datetime, datetime]], int]:
    """
    Loads aired livestream exclusion windows from episode_align.py alignment JSON(s)
    (or pre-merged unseen_exclude_spans.json files).
    Returns `(merged_windows, kept_extended_count)`.
    """
    raw_windows: list[tuple[datetime, datetime]] = []
    kept_extended = 0

    for ap in align_paths:
        if not ap.exists():
            raise FileNotFoundError(f"Alignment/exclusion JSON not found: {ap}")
        data = json.loads(ap.read_text(encoding="utf-8"))
        ep_id = data.get("episode_id")

        if keep_extended_ratio > 0.0 and ep_id:
            merged_manifest = Path("replaced_by_ep") / str(ep_id) / "manifest.json"
            if merged_manifest.exists():
                print(
                    f"[Exclude Notice] {ep_id} is currently merged into segments/ "
                    f"({merged_manifest}); extended livestream scenes archived in replaced_by_ep/{ep_id}/ "
                    f"won't appear unless you run `python episode_align.py --revert {ep_id}` first."
                )

        if "aired_live_spans" in data:
            for sp in data.get("aired_live_spans") or []:
                cov = float(sp.get("live_coverage_ratio") or 1.0)
                if keep_extended_ratio > 0.0 and cov < keep_extended_ratio:
                    kept_extended += 1
                    continue
                if exclude_mode == "cue":
                    for cs in sp.get("matched_cue_spans") or []:
                        s_dt = datetime.fromisoformat(cs["wall_iso"]) - timedelta(seconds=cue_pad_sec)
                        e_dt = datetime.fromisoformat(cs["end_iso"]) + timedelta(seconds=cue_pad_sec)
                        raw_windows.append((s_dt, e_dt))
                else:
                    s_dt = datetime.fromisoformat(sp["live_start_iso"]) - timedelta(seconds=cue_pad_sec)
                    e_dt = datetime.fromisoformat(sp["live_end_iso"]) + timedelta(seconds=cue_pad_sec)
                    raw_windows.append((s_dt, e_dt))
        elif "excluded_windows" in data:
            for win in data.get("excluded_windows") or []:
                s_dt = datetime.fromisoformat(win["start_iso"])
                e_dt = datetime.fromisoformat(win["end_iso"])
                raw_windows.append((s_dt, e_dt))
            kept_extended += len(data.get("kept_extended_scenes") or [])

    if not raw_windows:
        return [], kept_extended

    raw_windows.sort(key=lambda x: x[0])
    merged: list[list[datetime]] = [[raw_windows[0][0], raw_windows[0][1]]]
    for s_dt, e_dt in raw_windows[1:]:
        if (s_dt - merged[-1][1]).total_seconds() <= merge_gap_sec:
            merged[-1][1] = max(merged[-1][1], e_dt)
        else:
            merged.append([s_dt, e_dt])

    return [(a, b) for a, b in merged], kept_extended


def _is_chunk_fully_excluded(
    chunk_path: Path,
    exclude_windows: list[tuple[datetime, datetime]],
) -> bool:
    if not exclude_windows or not HAS_MEDIA_UTILS:
        return False
    c_start = parse_chunk_start_dt(chunk_path)
    c_dur = probe_media_duration_cached(chunk_path, default=60.0)
    c_end = c_start + timedelta(seconds=max(0.0, c_dur))
    return any(ex_s <= c_start and ex_e >= c_end for ex_s, ex_e in exclude_windows)


def _dt_overlaps_windows(
    s_dt: datetime,
    e_dt: datetime,
    exclude_windows: list[tuple[datetime, datetime]],
) -> bool:
    return any(s_dt < ex_e and e_dt > ex_s for ex_s, ex_e in exclude_windows)


def _filter_triggers_by_exclusions(
    block: AudioBlock,
    triggers: list[RawTrigger],
    exclude_windows: list[tuple[datetime, datetime]],
) -> list[RawTrigger]:
    if not exclude_windows or not triggers:
        return triggers
    kept: list[RawTrigger] = []
    for tr in triggers:
        _, _, _, s_dt = _locate_timestamp_in_block(block, tr.raw_start_sec)
        _, _, _, e_dt = _locate_timestamp_in_block(block, tr.raw_end_sec)
        if s_dt is not None and e_dt is not None and _dt_overlaps_windows(s_dt, e_dt, exclude_windows):
            continue
        kept.append(tr)
    return kept


def collect_block_cues(
    block: AudioBlock,
    exclude_windows: list[tuple[datetime, datetime]] | None = None,
) -> list[dict[str, Any]]:
    """Maps all chunk-relative SRT cues in an AudioBlock onto the block's continuous timeline."""
    flat: list[dict[str, Any]] = []
    for seg in block.segments:
        seg_dur = seg.duration
        for c_start, c_end, text in seg.cues:
            if c_start >= seg_dur or c_end <= 0.0:
                continue
            clipped_s = max(0.0, c_start)
            clipped_e = min(seg_dur, c_end)
            if clipped_e <= clipped_s:
                continue
            b_start = seg.timeline_start + clipped_s
            b_end = seg.timeline_start + clipped_e
            wall_dt = (seg.start_dt + timedelta(seconds=clipped_s)) if seg.start_dt is not None else None
            end_dt = (seg.start_dt + timedelta(seconds=clipped_e)) if seg.start_dt is not None else None
            if (
                exclude_windows
                and wall_dt is not None
                and end_dt is not None
                and _dt_overlaps_windows(wall_dt, end_dt, exclude_windows)
            ):
                continue
            wall_time = wall_dt.strftime("%H:%M:%S") if wall_dt is not None else fmt_hms(b_start)
            flat.append(
                {
                    "block_start": round(b_start, 3),
                    "block_end": round(b_end, 3),
                    "chunk": seg.src_path.name,
                    "chunk_start": round(clipped_s, 2),
                    "chunk_end": round(clipped_e, 2),
                    "time": wall_time,
                    "wall_iso": wall_dt.isoformat(timespec="milliseconds") if wall_dt is not None else None,
                    "end_iso": end_dt.isoformat(timespec="milliseconds") if end_dt is not None else None,
                    "text": " ".join(text.split()),
                }
            )
    flat.sort(key=lambda x: x["block_start"])
    return flat


def detect_transcript_cues(
    block_cues: list[dict[str, Any]],
    pad_before: float = 10.0,
    pad_after: float = 10.0,
) -> list[RawTrigger]:
    """
    Port of content.js suggestComedyCandidates() + suggestSceneCandidates()
    combined with stream_parser.py SWEAR/DRAMA patterns.
    """
    hits: list[RawTrigger] = []
    for idx, cue in enumerate(block_cues):
        s = float(cue["block_start"])
        e = float(cue["block_end"])
        clean = cue["text"]
        if not clean:
            continue

        next_s = float(block_cues[idx + 1]["block_start"]) if idx + 1 < len(block_cues) else None
        gap_after = (next_s - e) if next_s is not None else 0.0

        matched_primary = False
        if COMEDY_LEXICAL_RE.search(clean):
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, s - pad_before),
                    end_sec=e + pad_after,
                    raw_start_sec=s,
                    raw_end_sec=e,
                    signal_type="comedy_cue",
                    tag=f'comedy_cue("{clean[:28]}")',
                    strength=1.0,
                )
            )
            matched_primary = True

        if DRAMA_CUE_RE.search(clean):
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, s - pad_before),
                    end_sec=e + pad_after,
                    raw_start_sec=s,
                    raw_end_sec=e,
                    signal_type="drama_cue",
                    tag=f'drama_cue("{clean[:28]}")',
                    strength=1.0,
                )
            )
            matched_primary = True

        if HEARTFELT_CUE_RE.search(clean):
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, s - max(pad_before, 15.0)),
                    end_sec=e + max(pad_after, 15.0),
                    raw_start_sec=s,
                    raw_end_sec=e,
                    signal_type="heartfelt_cue",
                    tag=f'heartfelt_cue("{clean[:28]}")',
                    strength=1.0,
                )
            )
            matched_primary = True

        if STORY_CUE_RE.search(clean):
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, s - pad_before),
                    end_sec=e + pad_after,
                    raw_start_sec=s,
                    raw_end_sec=e,
                    signal_type="story_cue",
                    tag=f'story_cue("{clean[:28]}")',
                    strength=1.0,
                )
            )
            matched_primary = True

        if SWEAR_CUE_RE.search(clean):
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, s - max(5.0, pad_before * 0.6)),
                    end_sec=e + max(5.0, pad_after * 0.6),
                    raw_start_sec=s,
                    raw_end_sec=e,
                    signal_type="swear_cue",
                    tag="swear_cue",
                    strength=1.0,
                )
            )

        is_punchy_beat = (len(clean) <= 45 and ("!" in clean or "?!" in clean)) or (
            1.5 <= gap_after <= 4.5
        )
        if not matched_primary and is_punchy_beat:
            reason = "punchy_exclaim" if ("!" in clean) else f"beat_gap({gap_after:.1f}s)"
            hits.append(
                RawTrigger(
                    start_sec=max(0.0, s - 6.0),
                    end_sec=e + 6.0,
                    raw_start_sec=s,
                    raw_end_sec=e,
                    signal_type="comedic_beat",
                    tag=f"comedic_beat({reason})",
                    strength=1.0,
                )
            )

    return hits


def _install_use_auth_token_shim() -> None:
    """Translates legacy `use_auth_token` kwargs to `token` for newer huggingface_hub."""
    try:
        import huggingface_hub
        from huggingface_hub import file_download as hf_file_download
    except ImportError:
        return

    def _wrap_download(fn):
        if getattr(fn, "_use_auth_token_shimmed", False):
            return fn

        def _wrapped(*args, **kwargs):
            if "use_auth_token" in kwargs:
                legacy_token = kwargs.pop("use_auth_token")
                if "token" not in kwargs or kwargs["token"] is None:
                    kwargs["token"] = legacy_token
            return fn(*args, **kwargs)

        _wrapped._use_auth_token_shimmed = True
        return _wrapped

    if hasattr(huggingface_hub, "hf_hub_download"):
        huggingface_hub.hf_hub_download = _wrap_download(huggingface_hub.hf_hub_download)
    if hasattr(hf_file_download, "hf_hub_download"):
        hf_file_download.hf_hub_download = _wrap_download(hf_file_download.hf_hub_download)


def run_panns_across_blocks(
    blocks: list[AudioBlock],
    device: str = "cuda",
    prob_threshold: float = 0.20,
    chunk_sec: float = 30.0,
    pad_before: float = 8.0,
    pad_after: float = 8.0,
) -> dict[int, list[RawTrigger]]:
    """
    Loads PANNs SoundEventDetection ONCE, scans all blocks, and immediately frees VRAM.
    """
    import torch
    from panns_inference import SoundEventDetection, labels

    target_indices = [i for i, lbl in enumerate(labels) if lbl in PANNS_LAUGHTER_LABELS]
    if not target_indices:
        raise RuntimeError("Could not match laughter labels in panns_inference.labels")

    print(f"[PANNs] Loading SoundEventDetection on {device}...")
    results: dict[int, list[RawTrigger]] = {b.block_index: [] for b in blocks}
    sed = None

    try:
        sed = SoundEventDetection(checkpoint_path=None, device=device)
        frame_hop_sec = 0.01  # 100 frames/sec
        for block in blocks:
            audio, sr = read_mono_wav_float32(block.wav_path)
            chunk_samples = int(chunk_sec * sr)
            block_hits: list[RawTrigger] = []

            for start_sample in range(0, len(audio), chunk_samples):
                chunk = audio[start_sample : start_sample + chunk_samples]
                if len(chunk) < sr:
                    continue
                with torch.no_grad():
                    framewise_output = sed.inference(chunk[None, :])[0]  # (frames, 527)
                laugh_scores = framewise_output[:, target_indices].max(axis=1)

                offset_sec = start_sample / float(sr)
                active = laugh_scores >= prob_threshold

                in_seg = False
                seg_start = 0.0
                peak_score = 0.0
                for idx, is_laugh in enumerate(active):
                    t = offset_sec + idx * frame_hop_sec
                    score = float(laugh_scores[idx])
                    if is_laugh and not in_seg:
                        in_seg = True
                        seg_start = t
                        peak_score = score
                    elif is_laugh and in_seg:
                        peak_score = max(peak_score, score)
                    elif not is_laugh and in_seg:
                        in_seg = False
                        if t - seg_start >= 0.25:
                            block_hits.append(
                                RawTrigger(
                                    start_sec=max(0.0, seg_start - pad_before),
                                    end_sec=min(block.duration_sec, t + pad_after),
                                    raw_start_sec=seg_start,
                                    raw_end_sec=t,
                                    signal_type="laughter",
                                    tag=f"laughter({peak_score:.2f})",
                                    strength=round(peak_score, 3),
                                )
                            )
                if in_seg:
                    end_t = offset_sec + len(active) * frame_hop_sec
                    if end_t - seg_start >= 0.25:
                        block_hits.append(
                            RawTrigger(
                                start_sec=max(0.0, seg_start - pad_before),
                                end_sec=min(block.duration_sec, end_t + pad_after),
                                raw_start_sec=seg_start,
                                raw_end_sec=end_t,
                                signal_type="laughter",
                                tag=f"laughter({peak_score:.2f})",
                                strength=round(peak_score, 3),
                            )
                        )

            results[block.block_index] = block_hits
            print(f"[PANNs] Block {block.block_index}: {len(block_hits)} laughter burst(s)")
    finally:
        sed = None
        release_vram()
        print("[PANNs] Released model & cleared VRAM.")

    return results


def _load_pyannote_pipeline(hf_token: str, device: str):
    _install_use_auth_token_shim()
    import torch
    from pyannote.audio import Pipeline

    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )
    return pipeline.to(torch.device(device))


def _extract_diarization_turns(diarization: Any) -> list[tuple[float, float, str]]:
    annotation = getattr(diarization, "speaker_diarization", diarization)
    return [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
        if (turn.end - turn.start) >= 0.2
    ]


def run_pyannote_across_blocks(
    blocks: list[AudioBlock],
    hf_token: str,
    device: str = "cuda",
    window_sec: float = 20.0,
    step_sec: float = 10.0,
    min_turns_per_window: int = 12,
    min_overlap_sec: float = 4.0,
    pad_before: float = 8.0,
    pad_after: float = 8.0,
    active_block_indices: set[int] | None = None,
) -> dict[int, list[RawTrigger]]:
    """
    Loads pyannote/speaker-diarization-3.1 ONCE (after PANNs VRAM is freed),
    scans active blocks for rapid speaker switches/overlaps, and frees VRAM.
    """
    print(f"[Pyannote] Loading speaker-diarization-3.1 on {device}...")
    results: dict[int, list[RawTrigger]] = {b.block_index: [] for b in blocks}
    pipeline = None

    try:
        pipeline = _load_pyannote_pipeline(hf_token, device=device)
        for block in blocks:
            if active_block_indices is not None and block.block_index not in active_block_indices:
                print(f"[Pyannote] Block {block.block_index}: skipped by pre-filter (no prior triggers)")
                continue

            diarization = pipeline(str(block.wav_path))
            turns = _extract_diarization_turns(diarization)
            if not turns:
                continue

            total_duration = min(block.duration_sec, turns[-1][1])
            block_hits: list[RawTrigger] = []

            t = 0.0
            while t < total_duration:
                w_end = t + window_sec
                w_turns = [trn for trn in turns if trn[1] > t and trn[0] < w_end]

                switches = sum(
                    1 for i in range(1, len(w_turns)) if w_turns[i][2] != w_turns[i - 1][2]
                )

                overlap_sec = 0.0
                for i in range(len(w_turns)):
                    for j in range(i + 1, len(w_turns)):
                        if w_turns[j][0] >= w_turns[i][1]:
                            break
                        if w_turns[i][2] != w_turns[j][2]:
                            ov_start = max(w_turns[i][0], w_turns[j][0], t)
                            ov_end = min(w_turns[i][1], w_turns[j][1], w_end)
                            if ov_end > ov_start:
                                overlap_sec += ov_end - ov_start

                if switches >= min_turns_per_window or overlap_sec >= min_overlap_sec:
                    w_clamped_end = min(w_end, total_duration)
                    strength = round(switches / float(max(1, min_turns_per_window)) + overlap_sec / 3.0, 2)
                    block_hits.append(
                        RawTrigger(
                            start_sec=max(0.0, t - pad_before),
                            end_sec=min(block.duration_sec, w_clamped_end + pad_after),
                            raw_start_sec=t,
                            raw_end_sec=w_clamped_end,
                            signal_type="banter",
                            tag=f"banter(switches={switches},overlap={overlap_sec:.2f}s)",
                            strength=strength,
                        )
                    )
                t += step_sec

            results[block.block_index] = block_hits
            print(f"[Pyannote] Block {block.block_index}: {len(block_hits)} banter window(s)")
    finally:
        pipeline = None
        release_vram()
        print("[Pyannote] Released model & cleared VRAM.")

    return results


def _score_and_classify_triggers(events: list[RawTrigger]) -> tuple[float, str, list[str]]:
    """
    Computes a multi-signal confidence score and classifies candidate into:
    - 'comedy'
    - 'drama'
    - 'comedy_drama' (chaotic arguments with laughter)
    """
    by_type: dict[str, list[RawTrigger]] = {}
    for ev in events:
        by_type.setdefault(ev.signal_type, []).append(ev)

    score = 0.0
    for sig_type, group in by_type.items():
        base = SIGNAL_BASE_WEIGHTS.get(sig_type, 1.0)
        count_bonus = min(1.5, 0.35 * (len(group) - 1))
        strength_bonus = 0.0
        if sig_type == "laughter":
            max_p = max(g.strength for g in group)
            strength_bonus = min(1.5, max(0.0, (max_p - 0.20) * 3.0))
        elif sig_type == "rms_spike":
            max_jump = max(g.strength for g in group)
            strength_bonus = 0.6 if max_jump >= 14.0 else 0.0
        elif sig_type == "banter":
            max_str = max(g.strength for g in group)
            strength_bonus = min(1.0, max(0.0, (max_str - 1.0) * 0.5))
        score += base + count_bonus + strength_bonus

    unique_types = sorted(by_type.keys())
    if len(unique_types) > 1:
        score += 1.0 * (len(unique_types) - 1)

    has_laughter = "laughter" in by_type
    has_comedy_text = "comedy_cue" in by_type
    has_drama_text = "drama_cue" in by_type
    has_heartfelt = "heartfelt_cue" in by_type
    has_story = "story_cue" in by_type

    if (has_laughter or has_comedy_text) and has_drama_text:
        category = "comedy_drama"
    elif has_heartfelt and not has_drama_text and not has_laughter:
        category = "heartfelt"
    elif has_drama_text:
        category = "drama"
    elif has_story and not has_laughter and not has_comedy_text:
        category = "story"
    else:
        category = "comedy"

    return round(score, 2), category, unique_types


def _map_interval_to_chunks(
    block: AudioBlock,
    start_sec: float,
    end_sec: float,
) -> tuple[list[dict[str, Any]], str | None, datetime | None, datetime | None]:
    """
    Maps a [start_sec, end_sec] interval inside `block` back to overlapping source chunk slices
    and a highlights.py-compatible wallclock spec (`YYYYMMDD:HH:MM:SS-HH:MM:SS`).
    """
    overlaps: list[dict[str, Any]] = []
    first_wall_dt: datetime | None = None
    last_wall_dt: datetime | None = None

    for seg in block.segments:
        ov_s = max(start_sec, seg.timeline_start)
        ov_e = min(end_sec, seg.timeline_end)
        if ov_e - ov_s < 0.25:
            continue
        rel_s = round(ov_s - seg.timeline_start, 2)
        rel_e = round(ov_e - seg.timeline_start, 2)
        overlaps.append(
            {
                "chunk": seg.src_path.name,
                "start_sec": rel_s,
                "end_sec": rel_e,
                "spec": f"{seg.src_path.name}:{rel_s:.2f}-{rel_e:.2f}",
            }
        )
        if seg.start_dt is not None:
            w_s = seg.start_dt + timedelta(seconds=rel_s)
            w_e = seg.start_dt + timedelta(seconds=rel_e)
            if first_wall_dt is None or w_s < first_wall_dt:
                first_wall_dt = w_s
            if last_wall_dt is None or w_e > last_wall_dt:
                last_wall_dt = w_e

    wallclock_spec: str | None = None
    if first_wall_dt is not None and last_wall_dt is not None:
        if last_wall_dt <= first_wall_dt:
            last_wall_dt = first_wall_dt + timedelta(seconds=2)
        wallclock_spec = (
            f"{first_wall_dt.strftime('%Y%m%d')}:"
            f"{first_wall_dt.strftime('%H:%M:%S')}-{last_wall_dt.strftime('%H:%M:%S')}"
        )

    return overlaps, wallclock_spec, first_wall_dt, last_wall_dt


def merge_block_triggers(
    block: AudioBlock,
    triggers: list[RawTrigger],
    block_cues: list[dict[str, Any]],
    merge_gap: float = 5.0,
    min_score: float = 2.0,
    keep_weak: bool = False,
) -> list[dict[str, Any]]:
    """
    Merges nearby/overlapping triggers within an AudioBlock, scores multi-signal agreement,
    attaches overlapping SRT lines (`lines_affected`), and resolves chunk/wall-clock specs.
    """
    if not triggers:
        return []

    ordered = sorted(triggers, key=lambda x: x.start_sec)
    groups: list[list[Any]] = [
        [ordered[0].start_sec, ordered[0].end_sec, [ordered[0]]]
    ]
    for tr in ordered[1:]:
        prev = groups[-1]
        if tr.start_sec <= prev[1] + merge_gap:
            prev[1] = max(prev[1], tr.end_sec)
            prev[2].append(tr)
        else:
            groups.append([tr.start_sec, tr.end_sec, [tr]])

    candidates: list[dict[str, Any]] = []
    for g_start, g_end, g_events in groups:
        g_start = max(0.0, min(block.duration_sec, g_start))
        g_end = max(g_start, min(block.duration_sec, g_end))
        if g_end - g_start < 2.0:
            continue

        score, category, unique_types = _score_and_classify_triggers(g_events)
        if not keep_weak and set(unique_types).issubset(WEAK_ONLY_SIGNALS):
            continue
        if score < min_score:
            continue

        lines_affected = [
            {
                "time": c["time"],
                "chunk": c["chunk"],
                "start": c["chunk_start"],
                "end": c["chunk_end"],
                "text": c["text"],
            }
            for c in block_cues
            if c["block_end"] >= g_start and c["block_start"] <= g_end
        ]

        chunk_slices, wall_spec, start_dt, end_dt = _map_interval_to_chunks(block, g_start, g_end)
        preview = " / ".join(line["text"] for line in lines_affected[:2])
        if len(preview) > 110:
            preview = preview[:107].rstrip() + "..."

        trigger_tags = sorted({ev.tag for ev in g_events})
        candidates.append(
            {
                "block_index": block.block_index,
                "is_candidate": True,
                "review_status": "pending",
                "category": category,
                "score": score,
                "signal_types": unique_types,
                "start_sec": round(g_start, 2),
                "end_sec": round(g_end, 2),
                "start_hms": fmt_hms(g_start),
                "end_hms": fmt_hms(g_end),
                "duration_sec": round(g_end - g_start, 1),
                "wallclock_start": start_dt.isoformat(timespec="seconds") if start_dt else None,
                "wallclock_end": end_dt.isoformat(timespec="seconds") if end_dt else None,
                "wallclock_spec": wall_spec,
                "chunk_specs": [sl["spec"] for sl in chunk_slices],
                "chunks": chunk_slices,
                "triggers": trigger_tags,
                "preview": preview,
                "lines_affected": lines_affected,
            }
        )

    return candidates


# ---------------------------------------------------------------------------
# Gemini Developer API Refinement (`--gemini-refine`)
# ---------------------------------------------------------------------------

def _locate_timestamp_in_block(block: AudioBlock, t_sec: float) -> tuple[str, float, str, datetime | None]:
    """Maps a block-relative timestamp to (chunk_name, chunk_rel_sec, wall_time_str, wall_dt)."""
    for seg in block.segments:
        if seg.timeline_start <= t_sec <= seg.timeline_end:
            rel_s = max(0.0, t_sec - seg.timeline_start)
            w_dt = (seg.start_dt + timedelta(seconds=rel_s)) if seg.start_dt is not None else None
            wall = w_dt.strftime("%H:%M:%S") if w_dt is not None else fmt_hms(t_sec)
            return seg.src_path.name, round(rel_s, 2), wall, w_dt
    if block.segments:
        last = block.segments[-1]
        rel_s = max(0.0, min(last.duration, t_sec - last.timeline_start))
        w_dt = (last.start_dt + timedelta(seconds=rel_s)) if last.start_dt is not None else None
        wall = w_dt.strftime("%H:%M:%S") if w_dt is not None else fmt_hms(t_sec)
        return last.src_path.name, round(rel_s, 2), wall, w_dt
    return "unknown", round(t_sec, 2), fmt_hms(t_sec), None


def _format_inline_audio_tags(triggers: list[RawTrigger]) -> list[str]:
    """Formats compact inline audio hint tags for a single line."""
    tags: list[str] = []
    laugh_hits = [tr for tr in triggers if tr.signal_type == "laughter"]
    if laugh_hits:
        best_laugh = max(tr.strength for tr in laugh_hits)
        tags.append(f"[LAUGH {best_laugh:.2f}]")

    rms_hits = [tr for tr in triggers if tr.signal_type == "rms_spike"]
    if rms_hits:
        best_jump = max(tr.strength for tr in rms_hits)
        tags.append(f"[RMS +{best_jump:.1f}dB]")

    if any(tr.signal_type == "banter" for tr in triggers):
        tags.append("[BANTER]")

    return tags


def build_tagged_transcript_index(
    blocks: list[AudioBlock],
    block_cues_map: dict[int, list[dict[str, Any]]],
    triggers_by_block: dict[int, list[RawTrigger]],
    audio_attach_pad_sec: float = 1.5,
) -> tuple[dict[int, list[TaggedLine]], dict[int, TaggedLine]]:
    """
    Assigns sequential global integer line IDs ([L0001], [L0002], ...) to every SRT cue across
    all blocks, attaches inline [LAUGH]/[RMS]/[BANTER] hints from raw audio triggers, and inserts
    virtual non-speech burst markers when strong laughter/RMS events happen during silent speech gaps.
    """
    lines_by_block: dict[int, list[TaggedLine]] = {}
    line_lookup: dict[int, TaggedLine] = {}
    next_id = 1

    for blk in blocks:
        raw_cues = block_cues_map.get(blk.block_index, [])
        audio_triggers = [
            tr for tr in triggers_by_block.get(blk.block_index, [])
            if tr.signal_type in ("laughter", "rms_spike", "banter")
        ]

        seg_ep_status = {
            seg.src_path.name: _read_episode_chunk_status(seg.src_path)
            for seg in blk.segments
        }

        # Build draft entries (real SRT cues + virtual non-speech audio bursts)
        entries: list[dict[str, Any]] = []
        for c in raw_cues:
            b_s = float(c["block_start"])
            b_e = float(c["block_end"])
            overlapping = [
                tr for tr in audio_triggers
                if tr.raw_end_sec >= (b_s - (audio_attach_pad_sec if tr.signal_type == "laughter" else 0.5))
                and tr.raw_start_sec <= (b_e + (audio_attach_pad_sec if tr.signal_type == "laughter" else 0.5))
            ]
            ep_tags: list[str] = []
            m_ep = EPISODE_SCENE_CHUNK_RE.search(c["chunk"])
            if m_ep:
                ep_label = m_ep.group(1).upper()
                ep_tags.append(
                    f"[{ep_label}-ONLY]" if seg_ep_status.get(c["chunk"]) == "EPISODE_ONLY" else f"[{ep_label}]"
                )
            entries.append(
                {
                    "block_start": b_s,
                    "block_end": b_e,
                    "chunk": c["chunk"],
                    "chunk_start": float(c["chunk_start"]),
                    "chunk_end": float(c["chunk_end"]),
                    "wall_time": c["time"],
                    "wall_iso": c.get("wall_iso"),
                    "end_iso": c.get("end_iso"),
                    "text": c["text"],
                    "audio_tags": ep_tags + _format_inline_audio_tags(overlapping),
                    "is_virtual": False,
                }
            )

        # Insert virtual markers for strong laughter/RMS bursts with no nearby SRT cue
        orphan_audio = [
            tr for tr in audio_triggers
            if tr.signal_type in ("laughter", "rms_spike")
            and not any(
                e["block_end"] >= (tr.raw_start_sec - 2.5)
                and e["block_start"] <= (tr.raw_end_sec + 2.5)
                for e in entries
            )
        ]
        orphan_audio.sort(key=lambda x: x.raw_start_sec)
        merged_orphans: list[list[Any]] = []
        for tr in orphan_audio:
            if merged_orphans and tr.raw_start_sec <= merged_orphans[-1][1] + 3.0:
                merged_orphans[-1][1] = max(merged_orphans[-1][1], tr.raw_end_sec)
                merged_orphans[-1][2].append(tr)
            else:
                merged_orphans.append([tr.raw_start_sec, tr.raw_end_sec, [tr]])

        for o_s, o_e, o_trs in merged_orphans:
            chunk_name, rel_s, wall_time, w_dt = _locate_timestamp_in_block(blk, o_s)
            dur_o = max(1.0, o_e - o_s)
            end_dt = (w_dt + timedelta(seconds=dur_o)) if w_dt is not None else None
            entries.append(
                {
                    "block_start": round(o_s, 3),
                    "block_end": round(o_s + dur_o, 3),
                    "chunk": chunk_name,
                    "chunk_start": rel_s,
                    "chunk_end": round(rel_s + dur_o, 2),
                    "wall_time": wall_time,
                    "wall_iso": w_dt.isoformat(timespec="milliseconds") if w_dt is not None else None,
                    "end_iso": end_dt.isoformat(timespec="milliseconds") if end_dt is not None else None,
                    "text": "(non-speech audio reaction)",
                    "audio_tags": _format_inline_audio_tags(o_trs),
                    "is_virtual": True,
                }
            )

        entries.sort(key=lambda x: (x["block_start"], 1 if x["is_virtual"] else 0))

        blk_lines: list[TaggedLine] = []
        for ent in entries:
            tl = TaggedLine(
                line_id=next_id,
                block_index=blk.block_index,
                block_start=ent["block_start"],
                block_end=ent["block_end"],
                chunk=ent["chunk"],
                chunk_start=ent["chunk_start"],
                chunk_end=ent["chunk_end"],
                wall_time=ent["wall_time"],
                wall_iso=ent.get("wall_iso"),
                end_iso=ent.get("end_iso"),
                text=ent["text"],
                audio_tags=ent["audio_tags"],
                is_virtual=ent["is_virtual"],
            )
            blk_lines.append(tl)
            line_lookup[next_id] = tl
            next_id += 1

        lines_by_block[blk.block_index] = blk_lines

    return lines_by_block, line_lookup


def write_line_index_json(
    dump_dir: Path,
    line_lookup: dict[int, TaggedLine],
    blocks: list[AudioBlock],
) -> Path:
    """
    Saves an exact line_id -> (chunk, chunk_start, chunk_end, wall_iso, end_iso) index
    alongside dumped prompt files so map_studio_moments.py can resolve [L####]-[L####]
    instantly without re-parsing SRTs or guessing midnight date rollovers.
    """
    dump_dir.mkdir(parents=True, exist_ok=True)
    out_path = dump_dir / "line_index.json"

    chunk_records: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()
    for blk in blocks:
        for seg in blk.segments:
            cname = seg.src_path.name
            if cname in seen_chunks:
                continue
            seen_chunks.add(cname)
            s_iso = seg.start_dt.isoformat(timespec="milliseconds") if seg.start_dt is not None else None
            e_iso = (
                (seg.start_dt + timedelta(seconds=seg.duration)).isoformat(timespec="milliseconds")
                if seg.start_dt is not None
                else None
            )
            chunk_records.append(
                {
                    "chunk": cname,
                    "start_iso": s_iso,
                    "end_iso": e_iso,
                    "duration_sec": round(seg.duration, 3),
                }
            )

    lines_map: dict[str, dict[str, Any]] = {}
    for lid in sorted(line_lookup.keys()):
        ln = line_lookup[lid]
        lines_map[str(lid)] = {
            "line_id": ln.line_id,
            "block_index": ln.block_index,
            "chunk": ln.chunk,
            "chunk_start": ln.chunk_start,
            "chunk_end": ln.chunk_end,
            "wall_time": ln.wall_time,
            "wall_iso": ln.wall_iso,
            "end_iso": ln.end_iso,
            "text": ln.text,
            "is_virtual": ln.is_virtual,
        }

    payload = {
        "schema_version": 1,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "line_count": len(lines_map),
        "chunk_count": len(chunk_records),
        "chunks": chunk_records,
        "lines": lines_map,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Index] Saved {len(lines_map)} line mapping(s) across {len(chunk_records)} chunk(s) -> {out_path}")
    return out_path


def build_gemini_windows_from_candidates(
    blocks: list[AudioBlock],
    candidates: list[dict[str, Any]],
    lines_by_block: dict[int, list[TaggedLine]],
    context_sec: float = 90.0,
    max_batch_chars: int = 45000,
) -> list[GeminiWindow]:
    """
    Packs expanded candidate excerpts (±`context_sec` around each local candidate)
    into compact batches so hours of footage fit into just 1-3 Gemini API calls.
    """
    block_map = {b.block_index: b for b in blocks}
    spans_by_block: dict[int, list[list[float]]] = {}
    for cand in candidates:
        b_idx = int(cand["block_index"])
        blk = block_map.get(b_idx)
        if blk is None:
            continue
        s = max(0.0, float(cand["start_sec"]) - context_sec)
        e = min(blk.duration_sec, float(cand["end_sec"]) + context_sec)
        spans_by_block.setdefault(b_idx, []).append([s, e])

    excerpts: list[tuple[int, str, set[int]]] = []
    for b_idx in sorted(spans_by_block.keys()):
        raw_spans = sorted(spans_by_block[b_idx], key=lambda x: x[0])
        merged_spans: list[list[float]] = [raw_spans[0]]
        for s, e in raw_spans[1:]:
            if s <= merged_spans[-1][1] + 15.0:
                merged_spans[-1][1] = max(merged_spans[-1][1], e)
            else:
                merged_spans.append([s, e])

        blk_lines = lines_by_block.get(b_idx, [])
        if not blk_lines:
            continue

        for ex_idx, (s, e) in enumerate(merged_spans, start=1):
            sel = [ln for ln in blk_lines if ln.block_end >= s and ln.block_start <= e]
            if not sel:
                continue
            header = (
                f"=== EXCERPT Block {b_idx}.{ex_idx} "
                f"({sel[0].wall_time} - {sel[-1].wall_time}, "
                f"lines L{sel[0].line_id:04d}..L{sel[-1].line_id:04d}) ==="
            )
            body = "\n".join(ln.format_for_prompt() for ln in sel)
            excerpts.append((b_idx, f"{header}\n{body}", {ln.line_id for ln in sel}))

    windows: list[GeminiWindow] = []
    cur_parts: list[str] = []
    cur_ids: set[int] = set()
    cur_blocks: set[int] = set()
    cur_chars = 0

    def _flush() -> None:
        nonlocal cur_parts, cur_ids, cur_blocks, cur_chars
        if not cur_parts:
            return
        w_idx = len(windows) + 1
        prompt = (
            "Review the following numbered & audio-tagged candidate transcript excerpts.\n"
            "Keep every episode-worthy Comedy, Heartfelt, StoryBeat, MaskSlip, Confrontation, or Shocking scene, "
            "trim off boring preamble/postamble using exact [L####] line IDs, preserve tonal pivots, "
            "and reject boring false positives.\n\n"
            + "\n\n".join(cur_parts)
        )
        windows.append(
            GeminiWindow(
                window_index=w_idx,
                label=f"candidate_batch_{w_idx:02d}",
                block_indices=sorted(cur_blocks),
                line_ids=set(cur_ids),
                prompt_text=prompt,
            )
        )
        cur_parts = []
        cur_ids = set()
        cur_blocks = set()
        cur_chars = 0

    for b_idx, text_part, ids in excerpts:
        if cur_parts and (cur_chars + len(text_part) + 2) > max_batch_chars:
            _flush()
        cur_parts.append(text_part)
        cur_ids.update(ids)
        cur_blocks.add(b_idx)
        cur_chars += len(text_part) + 2

    _flush()
    return windows


def build_gemini_sliding_windows(
    blocks: list[AudioBlock],
    lines_by_block: dict[int, list[TaggedLine]],
    window_min: float = 30.0,
    overlap_min: float = 5.0,
    max_batch_chars: int = 55000,
    pack_blocks: bool = True,
) -> list[GeminiWindow]:
    """
    Packs full numbered + audio-tagged transcripts into compact windows:
    - When `pack_blocks=True` (default), packs contiguous blocks cleanly up to `max_batch_chars`
      with `=== BLOCK ... ===` section dividers and a small line overlap whenever a single block
      spans a batch boundary (turning an 18h day into ~5-8 clean batches instead of 35+ tiny ones).
    - When `pack_blocks=False`, emits per-block sliding time windows (`window_min`, `overlap_min`).
    """
    if pack_blocks:
        windows: list[GeminiWindow] = []
        cur_parts: list[str] = []
        cur_ids: set[int] = set()
        cur_blocks: set[int] = set()
        cur_chars = 0
        overlap_lines = max(15, min(60, int(round(overlap_min * 8))))

        def _flush_packed() -> None:
            nonlocal cur_parts, cur_ids, cur_blocks, cur_chars
            if not cur_parts:
                return
            w_idx = len(windows) + 1
            prompt = (
                "Review this full numbered & audio-tagged transcript batch and extract EVERY "
                "episode-worthy scene (Comedy, Heartfelt, StoryBeat, MaskSlip, Confrontation, Shocking) "
                "using exact [L####] line IDs—including quiet character/lore stories, arc-bridging debriefs, "
                "tonal pivots, callbacks, and decisive game rounds.\n\n"
                + "\n\n".join(cur_parts)
            )
            windows.append(
                GeminiWindow(
                    window_index=w_idx,
                    label=f"window_batch_{w_idx:02d}",
                    block_indices=sorted(cur_blocks),
                    line_ids=set(cur_ids),
                    prompt_text=prompt,
                )
            )
            cur_parts = []
            cur_ids = set()
            cur_blocks = set()
            cur_chars = 0

        for blk in blocks:
            blk_lines = lines_by_block.get(blk.block_index, [])
            if not blk_lines:
                continue

            cursor = 0
            part_num = 0
            while cursor < len(blk_lines):
                part_num += 1
                avail_chars = max_batch_chars - cur_chars - (2 if cur_parts else 0)
                if cur_parts and avail_chars < 2000:
                    _flush_packed()
                    avail_chars = max_batch_chars

                sub: list[TaggedLine] = []
                sub_formatted: list[str] = []
                est_header_len = 96
                used = est_header_len
                idx = cursor
                while idx < len(blk_lines):
                    fmt_ln = blk_lines[idx].format_for_prompt()
                    if sub and (used + len(fmt_ln) + 1) > avail_chars:
                        break
                    sub.append(blk_lines[idx])
                    sub_formatted.append(fmt_ln)
                    used += len(fmt_ln) + 1
                    idx += 1

                if not sub:
                    if cur_parts:
                        _flush_packed()
                        continue
                    sub.append(blk_lines[cursor])
                    sub_formatted.append(blk_lines[cursor].format_for_prompt())
                    idx = cursor + 1

                part_tag = f".{part_num}" if (part_num > 1 or idx < len(blk_lines)) else ""
                header = (
                    f"=== BLOCK {blk.block_index}{part_tag} "
                    f"({sub[0].wall_time} - {sub[-1].wall_time}, "
                    f"lines L{sub[0].line_id:04d}..L{sub[-1].line_id:04d}) ==="
                )
                section_text = header + "\n" + "\n".join(sub_formatted)
                cur_parts.append(section_text)
                cur_ids.update(ln.line_id for ln in sub)
                cur_blocks.add(blk.block_index)
                cur_chars += len(section_text) + 2

                if idx >= len(blk_lines):
                    break
                _flush_packed()
                cursor = max(cursor + 1, idx - overlap_lines)

        _flush_packed()
        return windows

    win_sec = max(120.0, window_min * 60.0)
    ov_sec = max(0.0, min(win_sec * 0.5, overlap_min * 60.0))
    step_sec = max(60.0, win_sec - ov_sec)

    windows = []
    for blk in blocks:
        blk_lines = lines_by_block.get(blk.block_index, [])
        if not blk_lines:
            continue

        t = 0.0
        sub_idx = 0
        while t < blk.duration_sec:
            w_end = min(blk.duration_sec, t + win_sec)
            sel = [ln for ln in blk_lines if ln.block_end >= t and ln.block_start <= w_end]
            if sel:
                chunk_start = 0
                while chunk_start < len(sel):
                    sub_lines: list[TaggedLine] = []
                    chars = 0
                    idx = chunk_start
                    while idx < len(sel):
                        formatted = sel[idx].format_for_prompt()
                        if sub_lines and (chars + len(formatted) + 1) > max_batch_chars:
                            break
                        sub_lines.append(sel[idx])
                        chars += len(formatted) + 1
                        idx += 1

                    sub_idx += 1
                    w_idx = len(windows) + 1
                    header = (
                        f"=== WINDOW Block {blk.block_index}.{sub_idx} "
                        f"({sub_lines[0].wall_time} - {sub_lines[-1].wall_time}, "
                        f"lines L{sub_lines[0].line_id:04d}..L{sub_lines[-1].line_id:04d}) ==="
                    )
                    prompt = (
                        "Review this full numbered & audio-tagged transcript window and extract "
                        "every scene worth keeping using exact [L####] line IDs.\n\n"
                        f"{header}\n"
                        + "\n".join(ln.format_for_prompt() for ln in sub_lines)
                    )
                    windows.append(
                        GeminiWindow(
                            window_index=w_idx,
                            label=f"block{blk.block_index:02d}_win{sub_idx:02d}",
                            block_indices=[blk.block_index],
                            line_ids={ln.line_id for ln in sub_lines},
                            prompt_text=prompt,
                        )
                    )
                    if idx >= len(sel):
                        break
                    chunk_start = max(chunk_start + 1, idx - 12)

            if w_end >= blk.duration_sec:
                break
            t += step_sec

    return windows


def _extract_gemini_scenes_payload(response: Any) -> list[dict[str, Any]]:
    """Extracts a list of scene dicts from `response.parsed` or raw JSON `response.text`."""
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        if hasattr(parsed, "model_dump"):
            dumped = parsed.model_dump()
            if isinstance(dumped, dict) and isinstance(dumped.get("scenes"), list):
                return dumped["scenes"]
        elif isinstance(parsed, dict) and isinstance(parsed.get("scenes"), list):
            return parsed["scenes"]
        elif isinstance(parsed, list):
            out = []
            for item in parsed:
                out.append(item.model_dump() if hasattr(item, "model_dump") else dict(item))
            return out

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        return []

    # Strip accidental markdown code fences if fallback parsing is needed
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)

    data = json.loads(raw_text)
    if isinstance(data, dict) and isinstance(data.get("scenes"), list):
        return data["scenes"]
    if isinstance(data, list):
        return data
    return []


def _is_daily_quota_error(err_text: str) -> bool:
    low = err_text.lower()
    return ("perday" in low or "per_day" in low or "daily" in low) and (
        "quota" in low or "resource_exhausted" in low or "429" in low
    )


def _is_retryable_api_error(err_text: str) -> bool:
    low = err_text.lower()
    return any(
        tok in low
        for tok in ("429", "resource_exhausted", "rate", "503", "500", "unavailable", "deadline", "timeout")
    )


def call_gemini_refine_windows(
    windows: list[GeminiWindow],
    api_key: str | None,
    model_id: str = "gemini-4-hydrogen",
    thinking_level: str = "MEDIUM",
    temperature: float = 0.2,
    rpm: float = 4.0,
    max_requests: int = 18,
    max_retries: int = 3,
    dump_prompts_dir: Path | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """
    Calls the Gemini Developer API (`google-genai` SDK) with structured Pydantic JSON output
    on each numbered + audio-tagged window, enforcing RPM pacing and daily-quota safeguards.
    """
    if dump_prompts_dir is not None:
        dump_prompts_dir.mkdir(parents=True, exist_ok=True)
        (dump_prompts_dir / "00_system_prompt.txt").write_text(GEMINI_SYSTEM_PROMPT, encoding="utf-8")
        for w in windows:
            (dump_prompts_dir / f"{w.window_index:02d}_{w.label}.txt").write_text(
                w.prompt_text,
                encoding="utf-8",
            )
        print(f"[Gemini] Dumped {len(windows)} prompt window(s) -> {dump_prompts_dir}")

    if dry_run:
        print("[Gemini] Dry-run enabled; skipping live API calls.")
        return []

    if not windows:
        return []

    resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "Missing Gemini API key: pass --gemini-api-key or set GEMINI_API_KEY / GOOGLE_API_KEY."
        )

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel
    except ImportError as e:
        raise RuntimeError(
            "Missing required packages for --gemini-refine. Install with:\n"
            '  pip install --upgrade "google-genai>=2.34.0" pydantic'
        ) from e

    class GeminiScene(BaseModel):
        category: Literal["Comedy", "Heartfelt", "StoryBeat", "MaskSlip", "Confrontation", "Shocking"]
        title: str
        start_line: int
        end_line: int
        rating: int
        reason: str

    class GeminiSceneResponse(BaseModel):
        scenes: list[GeminiScene]

    capped_windows = windows[:max_requests] if max_requests > 0 else windows
    if len(capped_windows) < len(windows):
        print(
            f"[Gemini Warning] Capping API calls to {len(capped_windows)}/{len(windows)} "
            f"(--gemini-max-requests={max_requests}) to protect free-tier RPD quota."
        )

    min_interval_sec = (60.0 / rpm) if rpm > 0 else 0.0
    last_call_ts = 0.0
    raw_scenes: list[dict[str, Any]] = []

    client = genai.Client(api_key=resolved_key)
    try:
        for idx, win in enumerate(capped_windows, start=1):
            if last_call_ts > 0.0 and min_interval_sec > 0.0:
                wait_s = min_interval_sec - (time.monotonic() - last_call_ts)
                if wait_s > 0.0:
                    time.sleep(wait_s)

            cfg_kwargs: dict[str, Any] = {
                "system_instruction": GEMINI_SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "response_schema": GeminiSceneResponse,
                "temperature": temperature,
            }
            tl = (thinking_level or "").strip().upper()
            if tl and tl != "NONE" and hasattr(types, "ThinkingConfig"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=tl)

            print(
                f"[Gemini {idx}/{len(capped_windows)}] Calling {model_id} on {win.label} "
                f"({len(win.line_ids)} lines, {len(win.prompt_text)} chars)..."
            )

            attempt = 0
            while True:
                attempt += 1
                last_call_ts = time.monotonic()
                try:
                    config = types.GenerateContentConfig(**cfg_kwargs)
                    response = client.models.generate_content(
                        model=model_id,
                        contents=win.prompt_text,
                        config=config,
                    )
                    scenes = _extract_gemini_scenes_payload(response)
                    valid_in_window = 0
                    for sc in scenes:
                        if not isinstance(sc, dict):
                            continue
                        sc_copy = dict(sc)
                        sc_copy["_window_label"] = win.label
                        sc_copy["_valid_line_ids"] = win.line_ids
                        raw_scenes.append(sc_copy)
                        valid_in_window += 1
                    print(f"  -> Returned {valid_in_window} scene(s)")
                    break
                except Exception as e:
                    err_str = str(e)
                    # Fallback once if an older SDK/model rejects thinking_level
                    if "thinking_config" in cfg_kwargs and "thinking" in err_str.lower() and attempt == 1:
                        print(f"  [Gemini Notice] Retrying without thinking_config ({err_str[:120]})")
                        cfg_kwargs.pop("thinking_config", None)
                        continue
                    if _is_daily_quota_error(err_str):
                        print(f"[Gemini Quota] Daily RPD limit reached ({err_str[:160]}). Keeping results collected so far.")
                        return raw_scenes
                    if attempt <= max_retries and _is_retryable_api_error(err_str):
                        backoff = min(60.0, 8.0 * (2 ** (attempt - 1)))
                        print(f"  [Gemini Retry {attempt}/{max_retries}] {err_str[:140]} (sleeping {backoff:.0f}s)")
                        time.sleep(backoff)
                        continue
                    print(f"  [Gemini Error] Window {win.label} failed: {err_str}")
                    break
    finally:
        if hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    return raw_scenes


def resolve_gemini_scenes(
    raw_scenes: list[dict[str, Any]],
    blocks: list[AudioBlock],
    line_lookup: dict[int, TaggedLine],
    lines_by_block: dict[int, list[TaggedLine]],
    pad_before: float = 5.0,
    pad_after: float = 6.0,
    min_rating: int = 3,
    min_slice_sec: float = 3.0,
    cross_window_merge_gap_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """
    Converts Gemini's integer [start_line, end_line] picks into deterministic padded
    chunk/wallclock intervals:
    - Deduplicates scenes that overlap across sliding windows (higher rating wins metadata).
    - Preserves distinct scenes returned in the same window (clamping padded edges cleanly
      if two adjacent scenes' pads touch so footage isn't replayed twice between chapters).
    """
    block_map = {b.block_index: b for b in blocks}
    resolved_by_block: dict[int, list[dict[str, Any]]] = {}

    for sc in raw_scenes:
        try:
            s_id = int(sc["start_line"])
            e_id = int(sc["end_line"])
        except (KeyError, TypeError, ValueError):
            continue
        if e_id < s_id:
            s_id, e_id = e_id, s_id

        valid_ids = sc.get("_valid_line_ids")
        if isinstance(valid_ids, set) and valid_ids:
            if s_id not in valid_ids:
                nearest_s = min(valid_ids, key=lambda lid: abs(lid - s_id))
                if abs(nearest_s - s_id) <= 2:
                    s_id = nearest_s
                else:
                    continue
            if e_id not in valid_ids:
                nearest_e = min(valid_ids, key=lambda lid: abs(lid - e_id))
                if abs(nearest_e - e_id) <= 2:
                    e_id = nearest_e
                else:
                    continue

        start_ln = line_lookup.get(s_id)
        end_ln = line_lookup.get(e_id)
        if start_ln is None or end_ln is None:
            continue

        if start_ln.block_index != end_ln.block_index:
            blk_lines = lines_by_block.get(start_ln.block_index, [])
            if not blk_lines:
                continue
            end_ln = blk_lines[-1]
            e_id = end_ln.line_id

        blk = block_map.get(start_ln.block_index)
        if blk is None:
            continue

        try:
            rating = max(1, min(5, int(sc.get("rating", 3))))
        except (TypeError, ValueError):
            rating = 3
        if rating < min_rating:
            continue

        raw_cat = str(sc.get("category", "Comedy")).strip()
        cat = raw_cat if raw_cat in GEMINI_VALID_CATEGORIES else "Comedy"
        title = re.sub(r"^[\s#\-*:]+", "", str(sc.get("title", "")).strip())
        cat_prefix_re = re.compile(
            r"^(?:" + "|".join(re.escape(c) for c in GEMINI_VALID_CATEGORIES) + r")\s*:\s*",
            re.IGNORECASE,
        )
        title = cat_prefix_re.sub("", title)
        if not title:
            title = f"{cat} Moment at {start_ln.wall_time}"
        reason = " ".join(str(sc.get("reason", "")).split())

        raw_start = float(start_ln.block_start)
        raw_end = float(end_ln.block_end)
        padded_start = max(0.0, raw_start - pad_before)
        padded_end = min(blk.duration_sec, raw_end + pad_after)
        if (padded_end - padded_start) < min_slice_sec:
            padded_end = min(blk.duration_sec, padded_start + min_slice_sec)
        if (padded_end - padded_start) < 2.0:
            continue

        resolved_by_block.setdefault(blk.block_index, []).append(
            {
                "block_index": blk.block_index,
                "category": cat,
                "title": title,
                "rating": rating,
                "reason": reason,
                "start_line": s_id,
                "end_line": e_id,
                "raw_start_sec": round(raw_start, 2),
                "raw_end_sec": round(raw_end, 2),
                "start_sec": round(padded_start, 2),
                "end_sec": round(padded_end, 2),
                "source_window": sc.get("_window_label", ""),
            }
        )

    final_scenes: list[dict[str, Any]] = []
    for b_idx in sorted(resolved_by_block.keys()):
        blk = block_map[b_idx]
        blk_lines = lines_by_block.get(b_idx, [])
        items = sorted(resolved_by_block[b_idx], key=lambda x: (x["raw_start_sec"], -x["rating"]))

        merged: list[dict[str, Any]] = []
        for item in items:
            if merged:
                prev = merged[-1]
                same_window = bool(item["source_window"]) and item["source_window"] == prev["source_window"]
                raw_overlaps = item["raw_start_sec"] <= (prev["raw_end_sec"] + (0.0 if same_window else cross_window_merge_gap_sec))
                should_merge = raw_overlaps and (not same_window or item["category"] == prev["category"])
                if should_merge:
                    prev["raw_end_sec"] = max(prev["raw_end_sec"], item["raw_end_sec"])
                    prev["end_sec"] = max(prev["end_sec"], item["end_sec"])
                    prev["start_line"] = min(prev["start_line"], item["start_line"])
                    prev["end_line"] = max(prev["end_line"], item["end_line"])
                    if item["rating"] > prev["rating"]:
                        prev["rating"] = item["rating"]
                        prev["title"] = item["title"]
                        prev["category"] = item["category"]
                        prev["reason"] = item["reason"]
                    continue
                # Distinct adjacent scenes: prevent padded tails from overlapping and replaying footage
                if item["start_sec"] < prev["end_sec"]:
                    midpoint = round((prev["raw_end_sec"] + item["raw_start_sec"]) / 2.0, 2)
                    midpoint = max(prev["raw_end_sec"], min(item["raw_start_sec"], midpoint))
                    prev["end_sec"] = min(prev["end_sec"], midpoint)
                    item = dict(item)
                    item["start_sec"] = max(item["start_sec"], midpoint)
            merged.append(dict(item))

        for item in merged:
            s_sec = item["start_sec"]
            e_sec = item["end_sec"]
            if (e_sec - s_sec) < 2.0:
                continue
            chunk_slices, wall_spec, start_dt, end_dt = _map_interval_to_chunks(blk, s_sec, e_sec)
            covered_lines = [
                ln for ln in blk_lines
                if ln.block_end >= s_sec and ln.block_start <= e_sec and not ln.is_virtual
            ]
            audio_hints = sorted(
                {
                    tag
                    for ln in blk_lines
                    if ln.block_end >= s_sec and ln.block_start <= e_sec
                    for tag in ln.audio_tags
                }
            )
            preview = " / ".join(ln.text for ln in covered_lines[:2])
            if len(preview) > 110:
                preview = preview[:107].rstrip() + "..."

            final_scenes.append(
                {
                    "block_index": b_idx,
                    "is_candidate": False,
                    "review_status": "gemini_refined",
                    "category": item["category"],
                    "title": item["title"],
                    "chapter_header": f"{item['category']}: {item['title']}",
                    "rating": item["rating"],
                    "score": float(item["rating"]),
                    "reason": item["reason"],
                    "start_line": item["start_line"],
                    "end_line": item["end_line"],
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "start_hms": fmt_hms(s_sec),
                    "end_hms": fmt_hms(e_sec),
                    "duration_sec": round(e_sec - s_sec, 1),
                    "wallclock_start": start_dt.isoformat(timespec="seconds") if start_dt else None,
                    "wallclock_end": end_dt.isoformat(timespec="seconds") if end_dt else None,
                    "wallclock_spec": wall_spec,
                    "chunk_specs": [sl["spec"] for sl in chunk_slices],
                    "chunks": chunk_slices,
                    "audio_hints": audio_hints,
                    "preview": preview,
                    "lines_affected": [
                        {
                            "line_id": ln.line_id,
                            "time": ln.wall_time,
                            "chunk": ln.chunk,
                            "start": ln.chunk_start,
                            "end": ln.chunk_end,
                            "text": ln.text,
                        }
                        for ln in covered_lines
                    ],
                }
            )

    return final_scenes


def _candidate_bounds_key(cand: dict[str, Any]) -> tuple[str, float, float]:
    """Comparable (mode, start_epoch_or_sec, end_epoch_or_sec) key for deduplication."""
    ws = cand.get("wallclock_start")
    we = cand.get("wallclock_end")
    if ws and we:
        try:
            return (
                "wall",
                datetime.fromisoformat(ws).timestamp(),
                datetime.fromisoformat(we).timestamp(),
            )
        except ValueError:
            pass
    return ("rel", float(cand.get("start_sec", 0.0)), float(cand.get("end_sec", 0.0)))


def deduplicate_candidates(
    existing: list[dict[str, Any]],
    new_candidates: list[dict[str, Any]],
    tolerance_sec: float = 5.0,
) -> tuple[list[dict[str, Any]], int]:
    """
    Port of content.js mergeAndAddCandidates() deduplication:
    preserves existing (potentially reviewed) entries and skips near-duplicate boundaries.
    """
    merged = list(existing)
    existing_keys = [_candidate_bounds_key(c) for c in merged]
    added = 0

    for cand in new_candidates:
        mode, s, e = _candidate_bounds_key(cand)
        is_dup = any(
            em == mode and abs(es - s) <= tolerance_sec and abs(ee - e) <= tolerance_sec
            for em, es, ee in existing_keys
        )
        if not is_dup:
            merged.append(cand)
            existing_keys.append((mode, s, e))
            added += 1

    return merged, added


def _sanitize_comment(text: str) -> str:
    return re.sub(r"[\r\n#]+", " ", text).strip()


def write_highlights_spec(
    candidates: list[dict[str, Any]],
    out_spec: Path,
    spec_format: str = "wallclock",
    group_by_category: bool = True,
) -> int:
    """
    Writes a spec file directly consumable by `python highlights.py --file <out_spec>`.
    - For Gemini-refined scenes (which carry `chapter_header` / `title`), writes each scene
      under its own `# Category: Short Scene Title` chapter header.
    - For raw local candidates, groups under `# Comedy Candidates`, `# Comedy & Chaos`,
      and `# Drama / Arguments` (or chronological order).
    """
    lines: list[str] = [
        f"# Generated by find_comedy_candidates.py on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"# Usage: python highlights.py --file {out_spec.name} --dry-run",
        "",
    ]

    written = 0
    is_refined_list = bool(candidates) and all("chapter_header" in c for c in candidates)

    if is_refined_list:
        ordered = list(candidates)
        if group_by_category:
            cat_rank = {cat: idx for idx, cat in enumerate(GEMINI_VALID_CATEGORIES)}
            ordered.sort(
                key=lambda c: (
                    cat_rank.get(c.get("category", ""), 99),
                    c.get("wallclock_start") or c["start_hms"],
                )
            )
        for cand in ordered:
            header = _sanitize_comment(cand.get("chapter_header") or f"{cand['category']}: {cand['title']}")
            reason = _sanitize_comment(cand.get("reason", ""))
            rating = cand.get("rating", 3)
            comment = f"rating={rating}/5 [L{cand['start_line']:04d}-L{cand['end_line']:04d}]"
            if reason:
                comment += f" {reason}"

            lines.append(f"# {header}")
            wall_spec = cand.get("wallclock_spec")
            chunk_specs = cand.get("chunk_specs") or []
            if spec_format == "wallclock" and wall_spec:
                lines.append(f"{wall_spec}  # {comment}")
                written += 1
            elif chunk_specs:
                for idx, cs in enumerate(chunk_specs):
                    suffix = f"  # {comment}" if idx == 0 else ""
                    lines.append(f"{cs}{suffix}")
                    written += 1
            else:
                lines.append(f"{cand['start_hms']}-{cand['end_hms']}  # {comment}")
                written += 1
            lines.append("")

        out_spec.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return written

    section_order = [
        ("comedy", "Comedy Candidates"),
        ("comedy_drama", "Comedy & Chaos"),
        ("drama", "Drama / Arguments"),
        ("heartfelt", "Heartfelt & Character"),
        ("story", "Storyline & Game Beats"),
    ]

    def _emit_candidate(cand: dict[str, Any]) -> None:
        nonlocal written
        sig_str = ",".join(cand.get("signal_types", []))
        preview = _sanitize_comment(cand.get("preview", ""))
        comment = f"score={cand['score']:.2f} [{sig_str}]"
        if preview:
            comment += f' "{preview}"'

        wall_spec = cand.get("wallclock_spec")
        chunk_specs = cand.get("chunk_specs") or []

        if spec_format == "wallclock" and wall_spec:
            lines.append(f"{wall_spec}  # {comment}")
            written += 1
        elif chunk_specs:
            for idx, cs in enumerate(chunk_specs):
                suffix = f"  # {comment}" if idx == 0 else "  # (cont.)"
                lines.append(f"{cs}{suffix}")
                written += 1
        else:
            lines.append(f"{cand['start_hms']}-{cand['end_hms']}  # {comment}")
            written += 1

    if group_by_category:
        for cat_key, header in section_order:
            cat_items = [c for c in candidates if c.get("category") == cat_key]
            if not cat_items:
                continue
            lines.append(f"# {header}")
            for item in cat_items:
                _emit_candidate(item)
            lines.append("")
    else:
        lines.append("# Candidates (Chronological)")
        for item in candidates:
            _emit_candidate(item)
        lines.append("")

    out_spec.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return written


def select_chunks_from_args(args: argparse.Namespace) -> list[Path]:
    if not HAS_MEDIA_UTILS:
        raise RuntimeError(
            "media_utils.py was not found on sys.path; pass --input <media_file> or run inside the dashboard folder."
        )

    if args.chunks:
        resolved: list[Path] = []
        for raw in args.chunks:
            p = Path(raw)
            if not p.exists():
                for folder in ([BURNED_DIR, CHUNK_DIR] if args.burned else [CHUNK_DIR, BURNED_DIR]):
                    cand = folder / p.name
                    if cand.exists():
                        p = cand
                        break
            if p.exists() and p.stat().st_size > 0:
                resolved.append(p)
            else:
                print(f"[Warning] Chunk not found: {raw}")
        resolved.sort(key=lambda x: x.name)
        return resolved

    chunks = collect_chunks(include_burned=True, prefer_burned=args.burned)
    if not chunks:
        return []

    if args.after:
        filtered = filter_after_last_chunk(chunks, args.after)
        if filtered is None:
            raise ValueError(f"Could not resolve --after chunk '{args.after}'")
        chunks = filtered

    if getattr(args, "day", None):
        clean_day = re.sub(r"[^0-9]", "", str(args.day))
        if len(clean_day) != 8:
            raise ValueError(f"Invalid --day '{args.day}' (expected YYYYMMDD or YYYY-MM-DD)")
        day_start = datetime.strptime(clean_day, "%Y%m%d").replace(hour=5, minute=0, second=0)
        day_end = day_start + timedelta(days=1)
        chunks = [c for c in chunks if day_start <= parse_chunk_start_dt(c) < day_end]

    default_date = args.date or infer_default_date(chunks)
    if args.since:
        since_dt = parse_cutoff_dt(args.since, default_date)
        chunks = [c for c in chunks if parse_chunk_start_dt(c) >= since_dt]
    if args.until:
        until_dt = parse_cutoff_dt(args.until, default_date)
        chunks = [c for c in chunks if parse_chunk_start_dt(c) <= until_dt]
    if args.hours is not None and chunks:
        latest_dt = parse_chunk_start_dt(chunks[-1])
        cutoff = latest_dt - timedelta(hours=args.hours)
        chunks = [c for c in chunks if parse_chunk_start_dt(c) >= cutoff]
    if args.last is not None and args.last > 0:
        chunks = chunks[-args.last :]

    return chunks


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Chunk-aware comedy & drama candidate detector integrating media_utils.py, "
            "PANNs laughter SED, Pyannote banter diarization, rolling-median RMS spikes, "
            "Whisper SRT cue/beat scoring, and optional Gemini Developer API refinement."
        )
    )

    src = p.add_argument_group("Input selection")
    src.add_argument(
        "-i", "--input",
        type=Path,
        default=None,
        help="Analyze a single standalone MP4/MKV/WAV file instead of segments/ chunks.",
    )
    src.add_argument(
        "--srt",
        type=Path,
        default=None,
        help="Optional SRT subtitle file for --input mode (auto-detects matching .srt if omitted).",
    )
    src.add_argument(
        "--chunks",
        nargs="+",
        default=None,
        help="Explicit chunk filenames or paths to analyze.",
    )
    src.add_argument("--after", default=None, help="Only scan chunks strictly after this chunk name.")
    src.add_argument("--since", default=None, help="Start cutoff 'HH:MM[:SS]' or 'YYYYMMDD:HH:MM[:SS]'.")
    src.add_argument("--until", default=None, help="End cutoff 'HH:MM[:SS]' or 'YYYYMMDD:HH:MM[:SS]'.")
    src.add_argument(
        "--day",
        default=None,
        help="Select one broadcast day YYYYMMDD (05:00 on that date through 04:59 the next morning, handles midnight rollover).",
    )
    src.add_argument("--date", default=None, help="Default YYYYMMDD date for --since/--until.")
    src.add_argument("--hours", type=float, default=None, help="Scan the last H hours of chunks.")
    src.add_argument("--last", type=int, default=None, help="Scan only the most recent N chunks.")
    src.add_argument("--burned", action="store_true", help="Prefer burned/ chunks when available.")

    models = p.add_argument_group("Local detectors & GPU / VRAM")
    models.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Torch device for PANNs & Pyannote (default: auto).",
    )
    models.add_argument(
        "--hf-token",
        default=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN"),
        help="Hugging Face token for pyannote/speaker-diarization-3.1 (defaults to $HF_TOKEN).",
    )
    models.add_argument("--skip-panns", action="store_true", help="Disable PANNs laughter detection.")
    models.add_argument("--skip-pyannote", action="store_true", help="Disable Pyannote diarization.")
    models.add_argument("--skip-rms", action="store_true", help="Disable rolling-median RMS spike detection.")
    models.add_argument("--skip-srt", action="store_true", help="Disable SRT lexical/drama/beat cues.")
    models.add_argument(
        "--fast",
        action="store_true",
        help="CPU-only fast pass (RMS spikes + SRT cues only; skips PANNs & Pyannote).",
    )
    models.add_argument(
        "--srt-only",
        action="store_true",
        help="Instant transcript-only mode (skips FFmpeg audio decode, RMS, PANNs, and Pyannote).",
    )
    models.add_argument(
        "--prefilter-banter",
        action="store_true",
        help="Only run Pyannote on blocks that already had RMS, SRT, or PANNs triggers.",
    )
    models.add_argument(
        "--block-minutes",
        type=float,
        default=30.0,
        help="Max audio minutes per contiguous analysis block (default: 30.0 for 3GB VRAM / 16GB RAM).",
    )
    models.add_argument(
        "--max-chunk-gap",
        type=float,
        default=90.0,
        help="Split into a new block when wall-clock gap between chunks exceeds this many seconds.",
    )

    tuning = p.add_argument_group("Local thresholds & scoring")
    tuning.add_argument("--laugh-prob", type=float, default=0.20, help="PANNs laughter probability threshold.")
    tuning.add_argument("--rms-jump-db", type=float, default=11.0, help="Min dB jump above rolling median.")
    tuning.add_argument("--rms-min-db", type=float, default=-20.0, help="Min absolute RMS dBFS for spikes.")
    tuning.add_argument("--min-turns", type=int, default=12, help="Pyannote speaker switches per 20s window.")
    tuning.add_argument("--min-overlap", type=float, default=4.0, help="Pyannote overlapping speech sec/window.")
    tuning.add_argument("--pad-before", type=float, default=8.0, help="Lead-in pad (sec) for local audio triggers.")
    tuning.add_argument("--pad-after", type=float, default=8.0, help="Tail pad (sec) for local audio triggers.")
    tuning.add_argument("--merge-gap", type=float, default=5.0, help="Merge local triggers within this many seconds.")
    tuning.add_argument("--min-score", type=float, default=2.0, help="Minimum multi-signal score to keep locally.")
    tuning.add_argument(
        "--keep-weak",
        action="store_true",
        help="Keep local candidates triggered only by comedic_beat, swear_cue, or rms_spike.",
    )

    gem = p.add_argument_group("Gemini Developer API refinement (--gemini-refine)")
    gem.add_argument(
        "--gemini-refine",
        action="store_true",
        help="Run Gemini structured scene boundary refinement on numbered + audio-tagged windows.",
    )
    gem.add_argument(
        "--gemini-mode",
        choices=("candidates", "windows"),
        default="candidates",
        help=(
            "'candidates' packs ±context around local candidates into 1-3 API calls (best for 20 RPD free tier); "
            "'windows' sweeps all transcripts in overlapping sliding windows (catches quiet deadpan)."
        ),
    )
    gem.add_argument(
        "--gemini-model",
        default="gemini-4-hydrogen",
        help="Gemini Developer API model ID (default: gemini-4-hydrogen; e.g. gemini-3.8-flash, gemini-3.5-flash-lite).",
    )
    gem.add_argument(
        "--gemini-api-key",
        default=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        help="Gemini Developer API key (defaults to $GEMINI_API_KEY or $GOOGLE_API_KEY).",
    )
    gem.add_argument(
        "--gemini-thinking",
        choices=("NONE", "LOW", "MEDIUM", "HIGH", "XHIGH"),
        default="MEDIUM",
        help="Thinking level for Gemini 4 models (default: MEDIUM; NONE disables thinking_config).",
    )
    gem.add_argument(
        "--gemini-temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for Gemini structured extraction (default: 0.2).",
    )
    gem.add_argument(
        "--gemini-context-sec",
        type=float,
        default=90.0,
        help="Surrounding transcript context (sec) on each side of local candidates in 'candidates' mode.",
    )
    gem.add_argument(
        "--gemini-window-min",
        type=float,
        default=30.0,
        help="Sliding window length in minutes for --gemini-mode windows (default: 30.0).",
    )
    gem.add_argument(
        "--gemini-overlap-min",
        type=float,
        default=5.0,
        help="Sliding window overlap in minutes for --gemini-mode windows (default: 5.0).",
    )
    gem.add_argument(
        "--gemini-batch-chars",
        type=int,
        default=45000,
        help="Max characters packed into each Gemini request window (default: 45000).",
    )
    gem.add_argument(
        "--gemini-pad-before",
        type=float,
        default=5.0,
        help="Deterministic lead-in pad (sec) applied in Python before Gemini's start_line (default: 5.0).",
    )
    gem.add_argument(
        "--gemini-pad-after",
        type=float,
        default=6.0,
        help="Deterministic tail pad (sec) applied in Python after Gemini's end_line (default: 6.0).",
    )
    gem.add_argument(
        "--gemini-min-rating",
        type=int,
        default=3,
        help="Minimum Gemini scene rating (1-5) to keep in final moments.txt (default: 3).",
    )
    gem.add_argument(
        "--gemini-rpm",
        type=float,
        default=4.0,
        help="Max Gemini requests per minute (default: 4.0 to stay under 5 RPM free tier).",
    )
    gem.add_argument(
        "--gemini-max-requests",
        type=int,
        default=18,
        help="Safety cap on Gemini API requests per run (default: 18 for 20 RPD free tier; 0 = unlimited).",
    )
    gem.add_argument(
        "--gemini-dump-prompts",
        type=Path,
        default=None,
        help="Optional directory to save numbered + audio-tagged prompt windows (handy for AI Studio).",
    )
    gem.add_argument(
        "--gemini-dry-run",
        action="store_true",
        help="Build/dump Gemini prompt windows without calling the API.",
    )
    ex = p.add_argument_group("Episode exclusion (--exclude-episodes)")
    ex.add_argument(
        "--exclude-episodes",
        nargs="+",
        type=Path,
        default=None,
        metavar="ALIGN_JSON",
        help="Episode alignment JSON(s) from episode_align.py whose aired spans should be skipped.",
    )
    ex.add_argument(
        "--exclude-mode",
        choices=("scene", "cue"),
        default="scene",
        help="Exclude whole matched livestream scenes or only matched cue spans (default: scene).",
    )
    ex.add_argument(
        "--keep-extended",
        type=float,
        default=0.0,
        help="Keep a livestream scene if the episode aired < ratio of its speech (e.g. 0.15 or 0.35).",
    )
    ex.add_argument(
        "--exclude-merge-gap",
        type=float,
        default=60.0,
        help="Merge adjacent excluded windows separated by <= this many seconds (default: 60.0).",
    )
    ex.add_argument(
        "--exclude-pad",
        type=float,
        default=5.0,
        help="Padding (sec) added around each excluded span (default: 5.0).",
    )

    out = p.add_argument_group("Output & highlights.py export")
    out.add_argument(
        "-o", "--out-json",
        type=Path,
        default=Path("candidates.json"),
        help="Path for enriched candidate JSON (default: candidates.json).",
    )
    out.add_argument(
        "--out-spec",
        type=Path,
        default=None,
        help="Path for highlights.py spec file (default: moments.txt when --gemini-refine, else <stem>_moments.txt).",
    )
    out.add_argument(
        "--spec-format",
        choices=("wallclock", "chunk"),
        default="wallclock",
        help="Format for highlights.py spec lines (wallclock groups multi-chunk scenes into 1 chapter).",
    )
    out.add_argument(
        "--chronological-spec",
        action="store_true",
        help="Emit highlights.py spec in pure chronological order instead of grouping by category.",
    )
    out.add_argument(
        "--sort",
        choices=("time", "score"),
        default="time",
        help="Sort order for output items (default: time).",
    )
    out.add_argument(
        "--merge-existing",
        action="store_true",
        help="Append new non-duplicate entries into existing --out-json instead of overwriting.",
    )
    out.add_argument(
        "--dedup-tolerance",
        type=float,
        default=5.0,
        help="Boundary tolerance in seconds when deduplicating against --merge-existing.",
    )
    return p


def run_pipeline(args: argparse.Namespace) -> list[dict[str, Any]]:
    srt_only = bool(getattr(args, "srt_only", False))
    use_panns = not (args.skip_panns or args.fast or srt_only)
    use_pyannote = not (args.skip_pyannote or args.fast or srt_only)
    use_rms = not (args.skip_rms or srt_only)
    use_srt = not args.skip_srt
    needs_audio_decode = use_panns or use_pyannote or use_rms

    if use_pyannote and not args.hf_token:
        print("[Pyannote Warning] No --hf-token or $HF_TOKEN supplied; skipping Pyannote diarization.")
        use_pyannote = False
        needs_audio_decode = use_panns or use_rms

    device = resolve_device(args.device) if (use_panns or use_pyannote) else "cpu"
    if args.out_spec is not None:
        out_spec = args.out_spec
    elif args.gemini_refine:
        out_spec = args.out_json.with_name("moments.txt")
    else:
        out_spec = args.out_json.with_name(f"{args.out_json.stem}_moments.txt")

    wants_gemini_stage = bool(args.gemini_refine or args.gemini_dry_run or args.gemini_dump_prompts)
    effective_dry_run = bool(args.gemini_dry_run or (not args.gemini_refine))
    total_stages = 5 if wants_gemini_stage else 4
    
    exclude_windows: list[tuple[datetime, datetime]] = []
    kept_extended_count = 0
    if args.exclude_episodes:
        exclude_windows, kept_extended_count = load_episode_exclusion_windows(
            args.exclude_episodes,
            exclude_mode=args.exclude_mode,
            keep_extended_ratio=args.keep_extended,
            merge_gap_sec=args.exclude_merge_gap,
            cue_pad_sec=args.exclude_pad,
        )
        print(
            f"[Exclude] Loaded {len(exclude_windows)} exclusion window(s) from "
            f"{len(args.exclude_episodes)} episode file(s) (kept_extended={kept_extended_count})."
        )
    
    with tempfile.TemporaryDirectory(prefix="bbau_comedy_") as tmp:
        tmpdir = Path(tmp)
        blocks: list[AudioBlock] = []

        if args.input is not None:
            if not args.input.exists():
                raise FileNotFoundError(f"Input media not found: {args.input}")
            print(f"[1/{total_stages}] Preparing single file {args.input.name}...")
            blocks.append(
                build_single_file_block(args.input, args.srt, tmpdir, decode_audio=needs_audio_decode)
            )
        else:
            chunks = select_chunks_from_args(args)
            if not chunks:
                print("[Info] No matching chunks found to analyze.")
                return []
            if args.exclude_episodes:
                before_cnt = len(chunks)
                chunks = [c for c in chunks if not EPISODE_SCENE_CHUNK_RE.search(c.name)]
                ep_scene_dropped = before_cnt - len(chunks)
                if exclude_windows:
                    before_win = len(chunks)
                    chunks = [c for c in chunks if not _is_chunk_fully_excluded(c, exclude_windows)]
                    aired_dropped = before_win - len(chunks)
                else:
                    aired_dropped = 0
                print(
                    f"[Exclude] Skipped {aired_dropped} fully aired chunk(s) "
                    f"and {ep_scene_dropped} merged episode-scene chunk(s); {len(chunks)} chunk(s) remain."
                )
                if not chunks:
                    print("[Info] All chunks were excluded.")
                    return []
            chunk_groups = group_chunks_into_blocks(
                chunks,
                max_gap_sec=args.max_chunk_gap,
                max_block_minutes=(1440.0 if not needs_audio_decode else args.block_minutes),
            )
            action_label = "Stitching" if needs_audio_decode else "Indexing SRTs for"
            print(
                f"[1/{total_stages}] {action_label} {len(chunks)} chunk(s) into "
                f"{len(chunk_groups)} contiguous block(s)..."
            )
            for b_idx, group in enumerate(chunk_groups):
                blk = build_chunk_audio_block(b_idx, group, tmpdir, decode_audio=needs_audio_decode)
                if blk is not None:
                    blocks.append(blk)

        if not blocks:
            print("[Info] No valid audio/subtitle blocks could be built.")
            return []

        block_cues_map: dict[int, list[dict[str, Any]]] = {}
        triggers_by_block: dict[int, list[RawTrigger]] = {b.block_index: [] for b in blocks}

        # Stage 2: Fast CPU pass (RMS rolling-median spikes + Whisper SRT cues/beats)
        print(f"[2/{total_stages}] Running CPU heuristics (RMS spikes + SRT cue/beat scan)...")
        for blk in blocks:
            cues = collect_block_cues(blk, exclude_windows=exclude_windows or None)
            block_cues_map[blk.block_index] = cues

            if use_srt and cues:
                srt_hits = detect_transcript_cues(cues)
                triggers_by_block[blk.block_index].extend(srt_hits)
                print(f"  [SRT] Block {blk.block_index}: {len(srt_hits)} cue/beat trigger(s) from {len(cues)} lines")

            if use_rms and blk.wav_path.exists():
                audio, sr = read_mono_wav_float32(blk.wav_path)
                rms_hits = detect_rms_spikes(
                    audio,
                    sr=sr,
                    min_jump_db=args.rms_jump_db,
                    min_peak_db=args.rms_min_db,
                )
                triggers_by_block[blk.block_index].extend(rms_hits)
                print(f"  [RMS] Block {blk.block_index}: {len(rms_hits)} loudness spike(s)")
                del audio

        # Stage 3: PANNs SED (loaded once, VRAM explicitly freed before Pyannote)
        if use_panns:
            print(f"[3/{total_stages}] Running PANNs laughter detection on {device}...")
            panns_hits = run_panns_across_blocks(
                blocks,
                device=device,
                prob_threshold=args.laugh_prob,
                pad_before=args.pad_before,
                pad_after=args.pad_after,
            )
            for b_idx, hits in panns_hits.items():
                triggers_by_block[b_idx].extend(hits)
        else:
            print(f"[3/{total_stages}] PANNs skipped.")

        # Stage 4: Pyannote speaker diarization (runs cleanly on freed VRAM)
        if use_pyannote:
            print(f"[4/{total_stages}] Running Pyannote rapid-banter diarization on {device}...")
            active_indices = (
                {b_idx for b_idx, hits in triggers_by_block.items() if hits}
                if args.prefilter_banter
                else None
            )
            pyannote_hits = run_pyannote_across_blocks(
                blocks,
                hf_token=args.hf_token,
                device=device,
                min_turns_per_window=args.min_turns,
                min_overlap_sec=args.min_overlap,
                pad_before=args.pad_before,
                pad_after=args.pad_after,
                active_block_indices=active_indices,
            )
            for b_idx, hits in pyannote_hits.items():
                triggers_by_block[b_idx].extend(hits)
        else:
            print(f"[4/{total_stages}] Pyannote skipped.")
        
        if exclude_windows:
            for blk in blocks:
                triggers_by_block[blk.block_index] = _filter_triggers_by_exclusions(
                    blk,
                    triggers_by_block[blk.block_index],
                    exclude_windows,
                )
        
        # Merge, score, and enrich local candidates per block
        local_candidates: list[dict[str, Any]] = []
        for blk in blocks:
            blk_cands = merge_block_triggers(
                blk,
                triggers_by_block[blk.block_index],
                block_cues_map[blk.block_index],
                merge_gap=args.merge_gap,
                min_score=args.min_score,
                keep_weak=args.keep_weak,
            )
            local_candidates.extend(blk_cands)

        # Stage 5 (optional): Gemini Developer API scene refinement on numbered + audio-tagged windows
        refined_scenes: list[dict[str, Any]] | None = None
        gemini_meta: dict[str, Any] | None = None

        if wants_gemini_stage:
            print(f"[5/{total_stages}] Building numbered + audio-tagged windows for Gemini ({args.gemini_mode} mode)...")
            lines_by_block, line_lookup = build_tagged_transcript_index(
                blocks,
                block_cues_map,
                triggers_by_block,
            )
            if args.gemini_dump_prompts is not None:
                write_line_index_json(args.gemini_dump_prompts, line_lookup, blocks)

            if args.gemini_mode == "candidates":
                if not local_candidates:
                    print("[Gemini] No local candidates to refine; falling back to full transcript windows.")
                    windows = build_gemini_sliding_windows(
                        blocks,
                        lines_by_block,
                        window_min=args.gemini_window_min,
                        overlap_min=args.gemini_overlap_min,
                        max_batch_chars=args.gemini_batch_chars,
                    )
                else:
                    windows = build_gemini_windows_from_candidates(
                        blocks,
                        local_candidates,
                        lines_by_block,
                        context_sec=args.gemini_context_sec,
                        max_batch_chars=args.gemini_batch_chars,
                    )
            else:
                windows = build_gemini_sliding_windows(
                    blocks,
                    lines_by_block,
                    window_min=args.gemini_window_min,
                    overlap_min=args.gemini_overlap_min,
                    max_batch_chars=args.gemini_batch_chars,
                )

            raw_gemini_scenes = call_gemini_refine_windows(
                windows=windows,
                api_key=args.gemini_api_key,
                model_id=args.gemini_model,
                thinking_level=args.gemini_thinking,
                temperature=args.gemini_temperature,
                rpm=args.gemini_rpm,
                max_requests=args.gemini_max_requests,
                dump_prompts_dir=args.gemini_dump_prompts,
                dry_run=effective_dry_run,
            )
            if not effective_dry_run:
                refined_scenes = resolve_gemini_scenes(
                    raw_scenes=raw_gemini_scenes,
                    blocks=blocks,
                    line_lookup=line_lookup,
                    lines_by_block=lines_by_block,
                    pad_before=args.gemini_pad_before,
                    pad_after=args.gemini_pad_after,
                    min_rating=args.gemini_min_rating,
                )
            else:
                refined_scenes = []

            gemini_meta = {
                "enabled": True,
                "mode": args.gemini_mode,
                "model": args.gemini_model,
                "thinking_level": args.gemini_thinking,
                "windows_built": len(windows),
                "dry_run": effective_dry_run,
                "pad_before_sec": args.gemini_pad_before,
                "pad_after_sec": args.gemini_pad_after,
                "min_rating": args.gemini_min_rating,
                "refined_scene_count": len(refined_scenes),
            }

        # Choose active primary output list (refined scenes if Gemini ran live, else local candidates)
        use_refined_as_primary = (refined_scenes is not None and not effective_dry_run)
        primary_items = list(refined_scenes) if use_refined_as_primary else list(local_candidates)

        if args.merge_existing and args.out_json.exists() and args.out_json.stat().st_size > 0:
            try:
                prev_raw = json.loads(args.out_json.read_text(encoding="utf-8"))
                prev_key = "refined_scenes" if use_refined_as_primary else "candidates"
                if isinstance(prev_raw, dict):
                    prev_list = prev_raw.get(prev_key) or prev_raw.get("candidates") or []
                elif isinstance(prev_raw, list):
                    prev_list = prev_raw
                else:
                    prev_list = []
                primary_items, added = deduplicate_candidates(
                    prev_list,
                    primary_items,
                    tolerance_sec=args.dedup_tolerance,
                )
                print(f"[Dedup] Merged into existing JSON: +{added} new item(s) ({len(primary_items)} total).")
            except Exception as e:
                print(f"[Dedup Warning] Could not read existing {args.out_json}: {e}")

        if args.sort == "score":
            primary_items.sort(
                key=lambda c: (-float(c.get("score", 0.0)), c.get("wallclock_start") or c["start_hms"])
            )
        else:
            primary_items.sort(
                key=lambda c: (c.get("wallclock_start") or "", c["block_index"], c["start_sec"])
            )

        payload: dict[str, Any] = {
            "meta": {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "mode": "single_file" if args.input else "chunks",
                "blocks_analyzed": len(blocks),
                "total_audio_sec": round(sum(b.duration_sec for b in blocks), 1),
                "detectors": {
                    "rms": use_rms,
                    "srt": use_srt,
                    "panns": use_panns,
                    "pyannote": use_pyannote,
                },
                "min_score": args.min_score,
                "local_candidate_count": len(local_candidates),
                "candidate_count": len(primary_items),
            },
            "candidates": local_candidates if use_refined_as_primary else primary_items,
        }
        if gemini_meta is not None:
            payload["meta"]["gemini"] = gemini_meta
            payload["refined_scenes"] = primary_items if use_refined_as_primary else []
        if args.exclude_episodes:
            payload["meta"]["excluded_episodes"] = {
                "files": [str(p) for p in args.exclude_episodes],
                "mode": args.exclude_mode,
                "keep_extended": args.keep_extended,
                "window_count": len(exclude_windows),
                "kept_extended_count": kept_extended_count,
            }

        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        out_spec.parent.mkdir(parents=True, exist_ok=True)
        spec_lines = write_highlights_spec(
            primary_items,
            out_spec,
            spec_format=args.spec_format,
            group_by_category=not args.chronological_spec,
        )

        label = "refined scene(s)" if use_refined_as_primary else "candidate(s)"
        print(
            f"[Done] {len(primary_items)} {label} -> {args.out_json} "
            f"| {spec_lines} highlight spec line(s) -> {out_spec}"
        )
        return primary_items


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(args)
        return 0
    except KeyboardInterrupt:
        print("\n[Interrupted]")
        return 130
    except Exception as e:
        print(f"[Error] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())