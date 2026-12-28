import os
import re
import sys
import time
import json
import math
import array
import shutil
import queue
import signal
import argparse
import threading
import subprocess
from contextlib import nullcontext
from collections import deque
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass

# Force Windows to locate cuBLAS and cuDNN DLLs from site-packages
site_packages = Path(sys.prefix) / "Lib" / "site-packages"
nvidia_dirs = [
    site_packages / "nvidia" / "cublas" / "bin",
    site_packages / "nvidia" / "cudnn" / "bin",
    site_packages / "torch" / "lib",
]

for nv_dir in nvidia_dirs:
    if nv_dir.exists():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(nv_dir))
        os.environ["PATH"] = str(nv_dir) + os.pathsep + os.environ["PATH"]

from media_utils import (  # type: ignore[import-not-found]
    FFMPEG_BIN,
    FFMPEG_INGEST_BIN,
    BASE_DIR,
    CHUNK_DIR,
    CORRUPT_DIR,
    MUTE_DIR,
    BURNED_DIR,
    TRIM_DIR,
    AD_TRIM_DIR,
    ACTOR_TRIM_DIR,
    MERGED_DIR,
    CHUNK_NAME_REGEX,
    NVENC_SURFACES,
    NVENC_TUNE,
    NVENC_PROFILE,
    NVENC_LEVEL,
    FFMPEG_ENCODE_THREADS,
    FFMPEG_FILTER_THREADS,
    NVENC_MAX_TRIM_INPUTS,
    MAX_COPY_KEYFRAME_DELTA_SEC,
    MediaSlice,
    parse_chunk_start_dt,
    format_srt_time,
    escape_ffmpeg_filter_path,
    ensure_runtime_dirs,
    batch_specs_copy_compatible,
    run_managed_subprocess,
    probe_media_duration_cached,
    probe_audio_sample_rate,
    probe_keyframe_deltas_cached,
    probe_stream_signature_cached,
    build_concat_srt,
    build_ffmeta_chapters,
    encode_and_concat_slices,
    encode_and_concat_hybrid,
    concat_files_copy,
)

from speaker_id import (  # type: ignore[import-not-found]
    DEFAULT_VOICEPRINTS_DIR,
    SpeakerIdentifier,
    find_cut_actor_intervals,
    find_keep_actor_cut_intervals,
    format_speaker_srt_text,
    slugify_actor,
)
from overlap_detector import OverlapDetector  # type: ignore[import-not-found]


SWEAR_REGEX = re.compile(
    r"\b(fuck\w*|shit\w*|bullshit|asshole|arse\w*|bloody|cunt\w*|bitch\w*|bastard\w*|dick\w*|piss\w*|prick\w*|wank\w*)\b",
    re.IGNORECASE,
)
DRAMA_REGEX = re.compile(
    r"\b(shut up|idiot|fight|argu\w*|scream\w*|crying|nominat\w*|evict\w*|backstab\w*|liar|fake|alliance|betray\w*)\b",
    re.IGNORECASE,
)
SILENCE_DURATION_REGEX = re.compile(r"silence_duration:\s*([0-9]+(?:\.[0-9]+)?)")
SILENCE_START_REGEX = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
SILENCE_END_REGEX = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?).*?silence_duration:\s*([0-9]+(?:\.[0-9]+)?)")
MAX_CHUNK_RETRIES = 3

# Per-60s-chunk silence trimming & dead-air thresholds
SILENCE_NOISE_DB = -45.0
SILENCE_BRIDGE_GAP_SECONDS = 0.35  # Bridge brief clicks/pops/rustles (use 0.15 for clicks only if catches short words)
MUTE_SINGLE_CUT_SECONDS = 15.0
MUTE_MULTI_MIN_GAP_SECONDS = 10.0
MUTE_MULTI_TOTAL_SECONDS = 30.0
NO_MUTE_MIN_SILENCE_SECONDS = 4.0
MIN_KEPT_AUDIO_SECONDS = 2.0
KEEP_SPEECH_PAD_SECONDS = 0.30
MIN_REMAPPED_CUE_SECONDS = 0.40


# Low-RMS + sparse/low-density SRT dead/hallucination guard
DEAD_RMS_P90_CEILING_DB = -48.0
DEAD_RMS_MAX_ACTIVE_SECONDS = 1
DEAD_SRT_MIN_CHARS = 20
DEAD_SRT_STRETCHED_CUE_SECONDS = 20.0
DEAD_MIN_CHARS_PER_SEC = 1.5

# Hardware tuning for i5-9400F (6c/6t) + GTX 1060 3GB (Pascal NVENC) + 16GB RAM
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "4"))
DEFAULT_WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
EPISODE_SCENE_CHUNK_RE = re.compile(
    r"_ep\d+(?:_(?:\d+|head|tail|keep\d+))?\.mp4$",
    re.IGNORECASE,
)

WHISPER_BASE_PROMPT = (
    "Big Brother, housemates, diary room, living area, eviction, nomination, garden."
)
WHISPER_VAD_PARAMETERS = {
    "threshold": 0.32,
    "min_silence_duration_ms": 200,
    "max_speech_duration_s": 15,
    "speech_pad_ms": 150,
}
_PROMPT_GENERIC_NAMES = {
    "big brother", "bb", "narrator", "announcer", "audience",
    "housemates", "housemate", "all", "others", "man", "woman", "unknown", "models",
}
_whisper_prompt_lock = threading.Lock()
_whisper_prompt_cache: tuple[Path | None, tuple[tuple[str, int], ...], str] | None = None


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
        if len(clean) < 2 or key in _PROMPT_GENERIC_NAMES:
            continue
        if key not in seen:
            seen[key] = clean
    return sorted(seen.values(), key=lambda s: s.lower())


def build_whisper_initial_prompt(voiceprints_dir: Path | None = None) -> str:
    """Builds the shared Whisper initial_prompt enriched with enrolled cast names from `voice/`."""
    global _whisper_prompt_cache
    vp_dir = voiceprints_dir or DEFAULT_VOICEPRINTS_DIR
    if not vp_dir or not vp_dir.exists():
        return WHISPER_BASE_PROMPT

    sig_items: list[tuple[str, int]] = []
    try:
        for p in sorted(vp_dir.iterdir(), key=lambda x: x.name.lower()):
            if p.name.startswith((".", "_")) or p.name.lower() == "models":
                continue
            try:
                sig_items.append((p.name, p.stat().st_mtime_ns))
                if p.is_dir():
                    aj = p / "actor.json"
                    if aj.is_file():
                        sig_items.append((f"{p.name}/actor.json", aj.stat().st_mtime_ns))
                    sd = p / "samples"
                    if sd.is_dir():
                        sig_items.append((f"{p.name}/samples", sd.stat().st_mtime_ns))
            except OSError:
                continue
    except OSError:
        return WHISPER_BASE_PROMPT

    sig = tuple(sig_items)
    with _whisper_prompt_lock:
        if _whisper_prompt_cache is not None:
            c_dir, c_sig, c_prompt = _whisper_prompt_cache
            if c_dir == vp_dir and c_sig == sig:
                return c_prompt

    names = collect_enrolled_cast_names(vp_dir)
    prompt = (
        f"{WHISPER_BASE_PROMPT} Housemates: {', '.join(names)}."
        if names
        else WHISPER_BASE_PROMPT
    )
    with _whisper_prompt_lock:
        _whisper_prompt_cache = (vp_dir, sig, prompt)
    return prompt

AD_PHRASES = [
    # Schedule promos (shorter unique cores catch "Big Brother is on...", "That is on...", etc.)
    "is on sunday monday",
    "sunday monday tuesday",
    "wednesday thursday and even friday",
    "thursday and even friday",
    "sunday to friday on 10",
    "sunday to friday on ten",
    "monday tuesday wednesday thursday",
    "friday on 10",
    "friday on ten",
    # 24/7 livestream promos (catches "Watch and...", "Watching...", "24/7", "24-7", "livestream")
    "live stream 24 7",
    "livestream 24 7",
    "stream 24 7",
    "stream 24 10",
    "24 7 on 10",
    "24 7 on ten",
    # Taglines / bumpers
    "ooh juicy",
    "oh juicy",
    "i'm always watching",
]


def _normalize_ad_text(text: str) -> str:
    cleaned = re.sub(r"['’]", "", text.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_NORMALIZED_AD_PHRASES = [_normalize_ad_text(p) for p in AD_PHRASES]

AD_LEADIN_PHRASES = [
    "this is big brother",
    "watch it live",
    "watch it",
    "big brother is on",
    "big brother's on",
]
_NORMALIZED_AD_LEADIN_PHRASES = [_normalize_ad_text(p) for p in AD_LEADIN_PHRASES]

AD_LEADIN_MAX_GAP_SECONDS = 3.5

# Known seconds from promo start to cue end when Whisper drops opening lines
AD_STRONG_ANCHOR_LEAD_FROM_END: dict[str, float] = {
    "thursday and even friday": 9.0,
    "sunday to friday on 10": 7.7,
    "sunday to friday on ten": 7.7,
    "24 7 on 10": 12.9,
    "24 7 on ten": 12.9,
}
# Short taglines only backfill when a trailing black return-from-ad slate is confirmed
AD_TAGLINE_ANCHOR_LEAD_FROM_END: dict[str, float] = {
    "ooh juicy": 9.2,
    "oh juicy": 9.2,
    "i'm always watching": 14.8,
}
AD_TRAILING_STUB_MAX_CHARS = 8
AD_TRAILING_STUB_MAX_DUR = 1.5
AD_TRAILING_STUB_MAX_GAP_BEFORE = 0.5
AD_TRAILING_STUB_MIN_GAP_AFTER = 2.5

AD_MERGE_GAP_SECONDS = 4.0
AD_PAD_SECONDS = 0.5
AD_LEAD_PAD_SECONDS = 2.2   # Covers silent Big Brother eye-wipe intro before voiceover
AD_TAIL_PAD_SECONDS = 1.2   # Covers trailing end-card SFX after last promo line
AD_BLACK_MAX_EXTEND_SECONDS = 8.0
AD_BLACK_BRIDGE_SECONDS = 1.8
AD_BLACK_MEAN_THRESHOLD = 8.0
AD_BLACK_P95_THRESHOLD = 18.0
AD_TRIM_POST_BLACK_FREEZE = True   # Set False to keep ambient audio during playout holds
AD_FROZEN_MAX_EXTEND_SECONDS = 2.5
AD_FROZEN_MIN_SECONDS = 0.75
AD_FROZEN_MAD_THRESHOLD = 0.05      # Literal duplicate intra-GOP frames (<=0.005 observed vs >=0.190 live)
AD_FROZEN_P99_THRESHOLD = 0.5
AD_FROZEN_IDR_MAD_THRESHOLD = 1.0   # Single-step 1s IDR keyframe quantization tick (~0.40-0.46 observed)
AD_FROZEN_IDR_P99_THRESHOLD = 4.0
MUTE_ONSET_KEEP_SECONDS = 3  # Preserve visual reaction/sight gag right when mute starts
MUTE_RESUME_KEEP_SECONDS = 0.5  # Brief visual lead-in before audio resumes


def shrink_mute_cuts_for_reactions(
    silences: list[tuple[float, float, float]],
    total_dur: float,
    onset_keep: float = MUTE_ONSET_KEEP_SECONDS,
    resume_keep: float = MUTE_RESUME_KEEP_SECONDS,
    prev_ended_active: bool = False,
) -> list[tuple[float, float, float]]:
    """Leaves a short visual margin at mute onset/recovery so physical comedy isn't hard-cut."""
    shrunk: list[tuple[float, float, float]] = []
    for s_start, s_end, _ in silences:
        keep_onset = (s_start > 0.5) or prev_ended_active
        cut_a = (s_start + onset_keep) if keep_onset else s_start
        cut_b = (s_end - resume_keep) if s_end < (total_dur - 0.5) else s_end
        if (cut_b - cut_a) >= 1.0:
            shrunk.append((round(cut_a, 3), round(cut_b, 3), round(cut_b - cut_a, 3)))
    return shrunk


FILLER_CAM_DIR = BASE_DIR / "filler_cams"
FILLER_CAM_W, FILLER_CAM_H = 64, 36
FILLER_CAM_FRAME_BYTES = FILLER_CAM_W * FILLER_CAM_H * 3
FILLER_CAM_P60_THRESHOLD = 20.0      # Clean midpoint between fishcam (<9) and housemates (>41)
FILLER_BRIDGE_GAP_SECONDS = 2.0      # Bridges 1-2s fish-in-lens photobombs
MIN_FILLER_CUT_SECONDS = 3.0         # Ignore stray 1-2s blips
MIN_KEPT_MUTED_HOUSE_SECONDS = 4.0   # Don't keep tiny <4s muted remnants (e.g. 57/60s fishcam)

_filler_templates_lock = threading.Lock()
_filler_templates_sig: tuple[tuple[str, int], ...] | None = None
_filler_templates_cache: dict[str, object] = {}


def _load_filler_templates() -> dict[str, object]:
    """Loads `.npy` median templates from `filler_cams/` and hot-reloads if files change."""
    global _filler_templates_sig, _filler_templates_cache
    if _np is None or not FILLER_CAM_DIR.exists():
        return {}
    files = sorted(FILLER_CAM_DIR.glob("*.npy"))
    sig = tuple((p.name, p.stat().st_mtime_ns) for p in files if p.is_file())
    with _filler_templates_lock:
        if sig == _filler_templates_sig:
            return dict(_filler_templates_cache)
        loaded: dict[str, object] = {}
        for p in files:
            try:
                arr = _np.load(p).astype(_np.float32)
                if arr.shape == (FILLER_CAM_H, FILLER_CAM_W, 3):
                    loaded[p.stem] = arr
            except Exception as e:
                print(f"[FillerCam Warning] Could not load template {p.name}: {e}")
        _filler_templates_sig = sig
        _filler_templates_cache = loaded
        return dict(loaded)


def detect_filler_cam_intervals(
    mp4_path: Path,
    total_dur: float = 60.0,
    threshold: float = FILLER_CAM_P60_THRESHOLD,
) -> tuple[list[tuple[float, float, float]], bool]:
    """
    Scans `mp4_path` at 1 fps on CPU (`64x36` RGB) against `filler_cams/*.npy` using
    60th-percentile pixel error so moving fish/bubbles are ignored.
    Returns `(filler_intervals, has_templates)`.
    """
    templates = _load_filler_templates()
    if not templates or _np is None:
        return [], False

    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-loglevel", "error",
        "-threads", "1",
        "-i", str(mp4_path),
        "-an",
        "-vf", f"fps=1,scale={FILLER_CAM_W}:{FILLER_CAM_H}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "pipe:1",
    ]
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS

    proc = None
    raw = b""
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        register_process(proc)
        raw, _ = proc.communicate(timeout=45)
    except Exception as e:
        print(f"[FillerCam Warning] Frame decode failed on {mp4_path.name}: {e}")
        return [], True
    finally:
        if proc is not None:
            _stop_process_cleanly(proc, wait_timeout=2.0)
            _close_open_pipes(proc.stdout, proc.stderr)
            unregister_process(proc)

    n_frames = len(raw) // FILLER_CAM_FRAME_BYTES
    if n_frames == 0:
        return [], True

    frames = (
        _np.frombuffer(raw[: n_frames * FILLER_CAM_FRAME_BYTES], dtype=_np.uint8)
        .reshape(n_frames, FILLER_CAM_H, FILLER_CAM_W, 3)
        .astype(_np.float32)
    )

    best_scores = _np.full(n_frames, 255.0, dtype=_np.float32)
    for tmpl in templates.values():
        pix_err = _np.abs(frames - tmpl).mean(axis=-1)
        p60 = _np.percentile(pix_err, 60, axis=(1, 2))
        best_scores = _np.minimum(best_scores, p60)

    raw_spans: list[tuple[float, float]] = []
    in_run = False
    run_start = 0.0
    for sec_idx, score in enumerate(best_scores):
        is_filler = float(score) < threshold
        if is_filler and not in_run:
            in_run = True
            run_start = float(sec_idx)
        elif not is_filler and in_run:
            raw_spans.append((run_start, min(total_dur, float(sec_idx))))
            in_run = False
    if in_run:
        raw_spans.append((run_start, total_dur))

    merged: list[tuple[float, float, float]] = []
    for s, e in raw_spans:
        if merged and (s - merged[-1][1]) <= FILLER_BRIDGE_GAP_SECONDS:
            prev_s, prev_e, _ = merged[-1]
            new_e = max(prev_e, e)
            merged[-1] = (round(prev_s, 3), round(new_e, 3), round(new_e - prev_s, 3))
        else:
            merged.append((round(s, 3), round(e, 3), round(e - s, 3)))

    return [span for span in merged if span[2] >= MIN_FILLER_CUT_SECONDS], True


def _filter_filler_cuts_for_silences(
    filler_intervals: list[tuple[float, float, float]],
    silences: list[tuple[float, float, float]],
    non_ad_transcripts: list[dict],
    require_silence: bool = True,
) -> list[tuple[float, float, float]]:
    """
    Keeps filler-cam spans that coincide with muted audio and clamps edges away from
    any adjacent spoken cues so 1-fps quantization never clips a first or last word.
    """
    if not filler_intervals or (require_silence and not silences):
        return []

    speech_spans = [
        (float(item.get("start", 0.0)), float(item.get("end", 0.0)))
        for item in non_ad_transcripts
        if float(item.get("end", 0.0)) > float(item.get("start", 0.0))
    ]

    cuts: list[tuple[float, float, float]] = []
    for f_start, f_end, _ in filler_intervals:
        if require_silence:
            overlaps_silence = any(
                f_start <= (s_end + 1.5) and f_end >= (s_start - 1.5)
                for s_start, s_end, _ in silences
            )
            if not overlaps_silence:
                continue

        a, b = f_start, f_end
        for sp_s, sp_e in speech_spans:
            if sp_e <= a or sp_s >= b:
                continue
            # Clamp boundary away from speech cue right on the camera switch
            if sp_s <= a < sp_e:
                a = max(a, sp_e + 0.15)
            elif sp_s < b <= sp_e:
                b = min(b, sp_s - 0.15)
            elif a < sp_s and sp_e < b:
                # Speech completely inside span -> don't cut over live dialogue
                a = b
                break

        if (b - a) >= MIN_FILLER_CUT_SECONDS:
            cuts.append((round(a, 3), round(b, 3), round(b - a, 3)))

    return cuts


def _make_prod_mute_placeholder(
    chunk_name: str,
    chunk_start_dt: datetime,
    clip_dur: float,
) -> tuple[list[dict], list[str]]:
    end_s = round(min(max(1.0, clip_dur), 3.0), 2)
    text = "[PRODUCTION MUTE]"
    item = {
        "time": chunk_start_dt.strftime("%H:%M:%S"),
        "start": 0.0,
        "end": end_s,
        "chunk": chunk_name,
        "text": text,
        "type": "transcript",
    }
    srt_line = f"1\n{format_srt_time(0.0)} --> {format_srt_time(end_s)}\n{text}\n"
    return [item], [srt_line]


def _find_ad_cue_indices(transcripts: list[dict]) -> set[int]:
    matched: set[int] = set()
    norms = [_normalize_ad_text(item.get("text", "")) for item in transcripts]
    for i, norm in enumerate(norms):
        if any(phrase in norm for phrase in _NORMALIZED_AD_PHRASES):
            matched.add(i)
        if i + 1 < len(norms):
            nxt = norms[i + 1]
            pair = f"{norm} {nxt}".strip()
            if any(
                phrase in pair and phrase not in norm and phrase not in nxt
                for phrase in _NORMALIZED_AD_PHRASES
            ):
                matched.add(i)
                matched.add(i + 1)
        if i + 2 < len(norms):
            n1, n2 = norms[i + 1], norms[i + 2]
            pair01 = f"{norm} {n1}".strip()
            pair12 = f"{n1} {n2}".strip()
            triple = f"{norm} {n1} {n2}".strip()
            if any(
                phrase in triple
                and phrase not in norm
                and phrase not in n1
                and phrase not in n2
                and phrase not in pair01
                and phrase not in pair12
                for phrase in _NORMALIZED_AD_PHRASES
            ):
                matched.update((i, i + 1, i + 2))

    # Absorb promo lead-ins ("This is Big Brother.") ONLY when right before a matched ad cue
    changed = True
    while changed:
        changed = False
        for i, norm in enumerate(norms):
            if i in matched or (i + 1) not in matched:
                continue
            if any(
                (norm == p or norm.endswith(f" {p}")) if len(p.split()) <= 2 else (p in norm)
                for p in _NORMALIZED_AD_LEADIN_PHRASES
            ):
                gap = float(transcripts[i + 1].get("start", 0.0)) - float(transcripts[i].get("end", 0.0))
                if gap <= AD_LEADIN_MAX_GAP_SECONDS:
                    matched.add(i)
                    changed = True

    # Absorb 1-word end-card SFX hallucinations (e.g. "Hair") touching an ad cue before a long gap
    trailing_stubs: set[int] = set()
    for i, norm in enumerate(norms):
        if i in matched or (i - 1) not in matched or (i + 1) >= len(transcripts):
            continue
        if not norm or len(norm) > AD_TRAILING_STUB_MAX_CHARS or len(norm.split()) != 1:
            continue
        cur_s = float(transcripts[i].get("start", 0.0))
        cur_e = float(transcripts[i].get("end", 0.0))
        prev_e = float(transcripts[i - 1].get("end", 0.0))
        next_s = float(transcripts[i + 1].get("start", 0.0))
        if (
            (cur_e - cur_s) <= AD_TRAILING_STUB_MAX_DUR
            and (cur_s - prev_e) <= AD_TRAILING_STUB_MAX_GAP_BEFORE
            and (next_s - cur_e) >= AD_TRAILING_STUB_MIN_GAP_AFTER
        ):
            trailing_stubs.add(i)
    matched.update(trailing_stubs)
    return matched

def find_ad_intervals(
    transcripts: list[dict],
    total_dur: float = 60.0,
) -> tuple[list[tuple[float, float, float]], set[int]]:
    ad_indices = _find_ad_cue_indices(transcripts)
    raw_spans: list[tuple[float, float]] = []
    for i in sorted(ad_indices):
        s = max(0.0, float(transcripts[i].get("start", 0.0)))
        e = min(total_dur, max(s, float(transcripts[i].get("end", 0.0))))
        if e > s:
            raw_spans.append((s, e))

    non_ad_spans = [
        (float(item.get("start", 0.0)), float(item.get("end", 0.0)))
        for i, item in enumerate(transcripts)
        if i not in ad_indices and str(item.get("text", "")).strip()
    ]

    # 1. Merge adjacent unpadded ad cues when no non-ad line lies between them
    grouped: list[tuple[float, float]] = []
    for s, e in sorted(raw_spans):
        if grouped and (s - grouped[-1][1]) <= AD_MERGE_GAP_SECONDS:
            gap_start, gap_end = grouped[-1][1], s
            has_non_ad_in_gap = gap_end > gap_start and any(
                ns < gap_end and ne > gap_start for ns, ne in non_ad_spans
            )
            if not has_non_ad_in_gap:
                grouped[-1] = (grouped[-1][0], max(grouped[-1][1], e))
                continue
        grouped.append((s, e))

    # 2. Apply asymmetric lead/tail padding, clamped away from real non-ad speech cues
    padded: list[tuple[float, float]] = []
    for raw_s, raw_e in grouped:
        prev_ends = [ne for _, ne in non_ad_spans if ne <= raw_s + 0.05]
        next_starts = [ns for ns, _ in non_ad_spans if ns >= raw_e - 0.05]

        pad_s = max(0.0, raw_s - AD_LEAD_PAD_SECONDS)
        if prev_ends:
            min_s = min(raw_s, max(prev_ends) + 0.15)
            pad_s = max(pad_s, min_s)

        pad_e = min(total_dur, raw_e + AD_TAIL_PAD_SECONDS)
        if next_starts:
            max_e = max(raw_e, min(next_starts) - 0.15)
            pad_e = min(pad_e, max_e)

        if padded and pad_s <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], pad_e))
        elif pad_e > pad_s:
            padded.append((pad_s, pad_e))

    merged = [(round(s, 3), round(e, 3), round(e - s, 3)) for s, e in padded]
    return merged, ad_indices


def _is_frozen_pair(a, b, mad_lim: float, p99_lim: float) -> bool:
    pix_diff = _np.abs(a - b).mean(axis=-1)
    return float(pix_diff.mean()) < mad_lim and float(_np.percentile(pix_diff, 99)) < p99_lim


def expand_ad_intervals_over_black_frames(
    mp4_path: Path,
    ad_intervals: list[tuple[float, float, float]],
    non_ad_transcripts: list[dict],
    total_dur: float = 60.0,
    ad_transcripts: list[dict] | None = None,
) -> list[tuple[float, float, float]]:
    """
    Extends each ad interval forward across trailing black return-from-ad slates and
    exact-duplicate playout holds (using mean + p99 pixel diff so subtle live motion
    isn't cut), and backfills fixed promo starts when Whisper dropped opening lines.
    """
    if not ad_intervals or _np is None:
        return ad_intervals

    fps = 4.0
    step = 1.0 / fps
    bridge_frames = int(round(AD_BLACK_BRIDGE_SECONDS * fps))
    non_ad_spans = [
        (float(t.get("start", 0.0)), float(t.get("end", 0.0)))
        for t in non_ad_transcripts
        if str(t.get("text", "")).strip()
    ]
    next_speech_starts = sorted(s for s, _ in non_ad_spans)

    expanded: list[tuple[float, float, float]] = []
    for a_start, a_end, _ in ad_intervals:
        limit_end = min(total_dur, a_end + AD_BLACK_MAX_EXTEND_SECONDS)
        for sp_s in next_speech_starts:
            if sp_s >= a_end - 0.05:
                limit_end = min(limit_end, max(a_end, sp_s - 0.15))
                break

        scan_dur = limit_end - a_end
        new_start = a_start
        new_end = a_end
        black_found = False

        if scan_dur >= 0.5:
            cmd = [
                FFMPEG_INGEST_BIN,
                "-nostdin",
                "-loglevel", "error",
                "-threads", "1",
                "-ss", f"{a_end:.3f}",
                "-t", f"{scan_dur:.3f}",
                "-i", str(mp4_path),
                "-an",
                "-vf", f"fps={fps:g},scale={FILLER_CAM_W}:{FILLER_CAM_H}",
                "-pix_fmt", "rgb24",
                "-f", "rawvideo",
                "pipe:1",
            ]
            popen_kwargs: dict = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = (
                    subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
                )

            proc = None
            raw = b""
            try:
                proc = subprocess.Popen(cmd, **popen_kwargs)
                register_process(proc)
                raw, _ = proc.communicate(timeout=15)
            except Exception as e:
                print(f"[Ad Black Scan Warning] {mp4_path.name}: {e}")
            finally:
                if proc is not None:
                    _stop_process_cleanly(proc, wait_timeout=2.0)
                    _close_open_pipes(proc.stdout, proc.stderr)
                    unregister_process(proc)

            n_frames = len(raw) // FILLER_CAM_FRAME_BYTES
            if n_frames >= 2:
                frames = _np.frombuffer(
                    raw[: n_frames * FILLER_CAM_FRAME_BYTES], dtype=_np.uint8
                ).reshape(n_frames, FILLER_CAM_H, FILLER_CAM_W, 3)
                # Ignore top third (top-left sponsor watermark & top-right channel bug)
                roi = frames[:, 12:, :, :]
                means = roi.mean(axis=(1, 2, 3))
                p95s = _np.percentile(roi, 95, axis=(1, 2, 3))
                is_black = (means < AD_BLACK_MEAN_THRESHOLD) & (p95s < AD_BLACK_P95_THRESHOLD)

                black_start_idx: int | None = None
                search_cap = min(n_frames - 1, bridge_frames + 1)
                for idx in range(search_cap):
                    if bool(is_black[idx]) and bool(is_black[idx + 1]):
                        black_start_idx = idx
                        break

                if black_start_idx is not None:
                    black_found = True
                    last_black = black_start_idx
                    while (last_black + 1) < n_frames and bool(is_black[last_black + 1]):
                        last_black += 1
                    new_end = min(limit_end, a_end + (last_black + 1) * step)

                    if AD_TRIM_POST_BLACK_FREEZE and (last_black + 2) < n_frames:
                        f32 = frames.astype(_np.float32)
                        anchor_idx = last_black + 1
                        # Skip a single cut/fade transition frame without discarding a pre-IDR frozen frame
                        if (anchor_idx + 2) < n_frames:
                            if (
                                not _is_frozen_pair(
                                    f32[anchor_idx + 1], f32[anchor_idx],
                                    AD_FROZEN_IDR_MAD_THRESHOLD, AD_FROZEN_IDR_P99_THRESHOLD,
                                )
                                and _is_frozen_pair(
                                    f32[anchor_idx + 2], f32[anchor_idx + 1],
                                    AD_FROZEN_MAD_THRESHOLD, AD_FROZEN_P99_THRESHOLD,
                                )
                            ):
                                anchor_idx += 1

                        max_frozen_idx = min(
                            n_frames - 1,
                            anchor_idx + int(round(AD_FROZEN_MAX_EXTEND_SECONDS * fps)),
                        )
                        last_frozen = anchor_idx
                        first_anchor = f32[anchor_idx]
                        anchor_frame = first_anchor
                        for j in range(anchor_idx + 1, max_frozen_idx + 1):
                            if (
                                _is_frozen_pair(
                                    f32[j], f32[j - 1],
                                    AD_FROZEN_MAD_THRESHOLD, AD_FROZEN_P99_THRESHOLD,
                                )
                                and _is_frozen_pair(
                                    f32[j], anchor_frame,
                                    AD_FROZEN_MAD_THRESHOLD * 2.0, AD_FROZEN_P99_THRESHOLD * 2.0,
                                )
                            ):
                                last_frozen = j
                                continue

                            # Bridge an isolated 1s IDR keyframe tick ONLY if the next step drops back to frozen
                            if (
                                (j + 1) <= max_frozen_idx
                                and _is_frozen_pair(
                                    f32[j], f32[j - 1],
                                    AD_FROZEN_IDR_MAD_THRESHOLD, AD_FROZEN_IDR_P99_THRESHOLD,
                                )
                                and _is_frozen_pair(
                                    f32[j], first_anchor,
                                    AD_FROZEN_IDR_MAD_THRESHOLD * 1.5, AD_FROZEN_IDR_P99_THRESHOLD * 1.5,
                                )
                                and _is_frozen_pair(
                                    f32[j + 1], f32[j],
                                    AD_FROZEN_MAD_THRESHOLD, AD_FROZEN_P99_THRESHOLD,
                                )
                            ):
                                anchor_frame = f32[j]
                                last_frozen = j
                                continue

                            break

                        if (last_frozen - anchor_idx) * step >= AD_FROZEN_MIN_SECONDS:
                            end_idx = (last_frozen + 1) if last_frozen == (n_frames - 1) else last_frozen
                            new_end = min(limit_end, a_end + end_idx * step)

        # Backfill known fixed promo length when Whisper missed the opening lines
        if ad_transcripts:
            anchors = {_normalize_ad_text(k): v for k, v in AD_STRONG_ANCHOR_LEAD_FROM_END.items()}
            if black_found:
                anchors.update({_normalize_ad_text(k): v for k, v in AD_TAGLINE_ANCHOR_LEAD_FROM_END.items()})
            target_start = a_start
            for item in ad_transcripts:
                c_s = float(item.get("start", 0.0))
                c_e = float(item.get("end", 0.0))
                if c_e < (a_start - 0.1) or c_s > (a_end + 0.1):
                    continue
                norm = _normalize_ad_text(str(item.get("text", "")))
                for phrase, lead_sec in anchors.items():
                    if phrase in norm:
                        target_start = min(target_start, max(0.0, c_e - lead_sec))

            if target_start < a_start:
                prev_ends = [ne for _, ne in non_ad_spans if ne <= a_start + 0.05]
                if prev_ends:
                    target_start = max(target_start, min(a_start, max(prev_ends) + 0.15))
                new_start = min(a_start, target_start)

        if expanded and new_start <= expanded[-1][1]:
            prev_s, prev_e, _ = expanded[-1]
            merged_s = min(prev_s, new_start)
            merged_e = max(prev_e, new_end)
            expanded[-1] = (round(merged_s, 3), round(merged_e, 3), round(merged_e - merged_s, 3))
        else:
            expanded.append((round(new_start, 3), round(new_end, 3), round(new_end - new_start, 3)))

    return expanded


UNTRANSCRIBED_AD_MIN_GAP_SECONDS = 9.0
UNTRANSCRIBED_AD_ACTIVE_DB = -42.0
UNTRANSCRIBED_AD_MIN_ACTIVE_SEC = 5
UNTRANSCRIBED_AD_FALLBACK_LEAD_SEC = 15.5


def _decode_slice_pcm_16k(mp4_path: Path, start_sec: float, end_sec: float):
    """Decodes a [start_sec, end_sec] mono 16 kHz float32 slice when full-chunk PCM isn't in memory."""
    if _np is None or end_sec <= start_sec:
        return None
    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-loglevel", "error",
        "-threads", "1",
        "-i", str(mp4_path),
        "-vn",
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-to", f"{max(0.0, end_sec):.3f}",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-f", "s16le",
        "pipe:1",
    ]
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )
    proc = None
    raw = b""
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        register_process(proc)
        raw, _ = proc.communicate(timeout=20)
    except Exception as e:
        print(f"[Ad Gap Decode Warning] {mp4_path.name}: {e}")
        return None
    finally:
        if proc is not None:
            _stop_process_cleanly(proc, wait_timeout=2.0)
            _close_open_pipes(proc.stdout, proc.stderr)
            unregister_process(proc)

    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return None
    return _np.frombuffer(raw[:usable], dtype=_np.int16).astype(_np.float32) / 32768.0


def _find_black_slate_in_span(
    mp4_path: Path,
    start_sec: float,
    end_sec: float,
    min_black_sec: float = 0.75,
) -> tuple[float, float] | None:
    """Scans [start_sec, end_sec] at 4 fps for a >= min_black_sec return-from-ad black slate."""
    if _np is None or (end_sec - start_sec) < min_black_sec:
        return None
    fps = 4.0
    step = 1.0 / fps
    min_frames = max(2, int(round(min_black_sec * fps)))
    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-loglevel", "error",
        "-threads", "1",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{(end_sec - start_sec):.3f}",
        "-i", str(mp4_path),
        "-an",
        "-vf", f"fps={fps:g},scale={FILLER_CAM_W}:{FILLER_CAM_H}",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "pipe:1",
    ]
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )
    proc = None
    raw = b""
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        register_process(proc)
        raw, _ = proc.communicate(timeout=15)
    except Exception as e:
        print(f"[Ad Gap Black Scan Warning] {mp4_path.name}: {e}")
        return None
    finally:
        if proc is not None:
            _stop_process_cleanly(proc, wait_timeout=2.0)
            _close_open_pipes(proc.stdout, proc.stderr)
            unregister_process(proc)

    n_frames = len(raw) // FILLER_CAM_FRAME_BYTES
    if n_frames < min_frames:
        return None

    frames = _np.frombuffer(
        raw[: n_frames * FILLER_CAM_FRAME_BYTES], dtype=_np.uint8
    ).reshape(n_frames, FILLER_CAM_H, FILLER_CAM_W, 3)
    roi = frames[:, 12:, :, :]
    means = roi.mean(axis=(1, 2, 3))
    p95s = _np.percentile(roi, 95, axis=(1, 2, 3))
    is_black = (means < AD_BLACK_MEAN_THRESHOLD) & (p95s < AD_BLACK_P95_THRESHOLD)

    # Prefer the last qualifying black run in the gap (return-from-ad slate sits at promo end)
    best_run: tuple[float, float] | None = None
    run_start: int | None = None
    for idx in range(n_frames):
        if bool(is_black[idx]):
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            if (idx - run_start) >= min_frames:
                best_run = (start_sec + run_start * step, min(end_sec, start_sec + idx * step))
            run_start = None
    if run_start is not None and (n_frames - run_start) >= min_frames:
        best_run = (start_sec + run_start * step, min(end_sec, start_sec + n_frames * step))
    return best_run


def detect_untranscribed_ad_gaps(
    mp4_path: Path,
    transcripts: list[dict],
    existing_ad_intervals: list[tuple[float, float, float]],
    chunk_silences: list[tuple[float, float, float]],
    audio_metrics: dict,
    total_dur: float = 60.0,
) -> tuple[list[tuple[float, float, float]], list[dict]]:
    """
    Catches music-backed Big Brother promos that Whisper's Silero VAD / no_speech_threshold
    dropped: inspects >= 9s active-audio untranscribed gaps with a targeted `vad_filter=False`
    Whisper probe, falling back to return-from-ad black-slate detection for music-only bumpers.
    """
    rms_sec_db = audio_metrics.get("rms_sec_db") or []
    if not rms_sec_db or total_dur < UNTRANSCRIBED_AD_MIN_GAP_SECONDS:
        return [], []

    covered: list[tuple[float, float, float]] = list(existing_ad_intervals) + list(chunk_silences)
    for item in transcripts:
        s = max(0.0, float(item.get("start", 0.0)))
        e = min(total_dur, float(item.get("end", 0.0)))
        if e > s:
            covered.append((s, e, e - s))

    gaps = [
        (a, b)
        for a, b in compute_kept_segments(covered, total_dur)
        if (b - a) >= UNTRANSCRIBED_AD_MIN_GAP_SECONDS
    ]
    if not gaps:
        return [], []

    audio_16k = audio_metrics.get("audio_16k")
    n_bins = len(rms_sec_db)
    recovered_intervals: list[tuple[float, float, float]] = []
    recovered_cues: list[dict] = []

    for g_start, g_end in gaps:
        b0 = max(0, min(n_bins - 1, int(g_start)))
        b1 = max(b0 + 1, min(n_bins, int(math.ceil(g_end))))
        active_bins = sum(1 for db in rms_sec_db[b0:b1] if db > UNTRANSCRIBED_AD_ACTIVE_DB)
        if active_bins < UNTRANSCRIBED_AD_MIN_ACTIVE_SEC:
            continue

        matched_in_gap = False

        # Layer 1: targeted Whisper probe with vad_filter=False on just this loud gap
        if model is not None:
            if audio_16k is not None:
                i0 = max(0, int(round(g_start * 16000)))
                i1 = min(len(audio_16k), int(round(g_end * 16000)))
                gap_pcm = audio_16k[i0:i1]
            else:
                gap_pcm = _decode_slice_pcm_16k(mp4_path, g_start, g_end)

            if gap_pcm is not None and len(gap_pcm) >= 16000:
                try:
                    with transcribe_lock:
                        re_iter, _ = model.transcribe(
                            gap_pcm,
                            beam_size=1,
                            temperature=0.0,
                            language="en",
                            condition_on_previous_text=False,
                            no_speech_threshold=0.95,
                            vad_filter=False,
                            word_timestamps=True,
                            initial_prompt=(
                                "Big Brother is on Sunday, Monday, Tuesday, Wednesday, Thursday, "
                                "and even Friday. Watch it livestream 24/7 on 10. Ooh juicy. I'm always watching."
                            ),
                        )
                        re_segs = list(re_iter)

                    probe_cues = [
                        {
                            "start": round(g_start + seg_s, 2),
                            "end": round(min(g_end, g_start + seg_e), 2),
                            "text": txt,
                        }
                        for seg_s, seg_e, txt in _extract_tight_cues(re_segs)
                        if len(txt) >= 2 and (g_start + seg_e) > (g_start + seg_s)
                    ]
                    if probe_cues:
                        p_intervals, p_idx = find_ad_intervals(probe_cues, total_dur=total_dur)
                        if not p_intervals and is_ad_transcript(probe_cues, ad_indices=p_idx):
                            p_s = max(g_start, float(probe_cues[0]["start"]) - AD_LEAD_PAD_SECONDS)
                            p_e = min(g_end, float(probe_cues[-1]["end"]) + AD_TAIL_PAD_SECONDS)
                            if p_e > p_s:
                                p_intervals = [(round(p_s, 3), round(p_e, 3), round(p_e - p_s, 3))]
                        if p_intervals:
                            for a, b, _ in p_intervals:
                                ca = max(g_start, a)
                                cb = min(g_end, b)
                                if cb > ca:
                                    recovered_intervals.append((round(ca, 3), round(cb, 3), round(cb - ca, 3)))
                            recovered_cues.extend(
                                probe_cues[i] for i in sorted(p_idx)
                            ) if p_idx else recovered_cues.extend(probe_cues)
                            matched_in_gap = True
                            print(
                                f"[Ad Gap Recovery] Recovered untranscribed promo in {mp4_path.name} "
                                f"({g_start:.1f}-{g_end:.1f}s)"
                            )
                except Exception as e:
                    print(f"[Ad Gap Whisper Warning] {mp4_path.name}: {e}")

        # Layer 2: visual black-slate fallback for music-only bumpers
        if not matched_in_gap:
            slate = _find_black_slate_in_span(mp4_path, g_start, g_end)
            if slate is not None:
                black_s, black_e = slate
                pre_s = max(g_start, black_s - UNTRANSCRIBED_AD_FALLBACK_LEAD_SEC)
                pb0 = max(0, min(n_bins - 1, int(pre_s)))
                pb1 = max(pb0 + 1, min(n_bins, int(math.ceil(black_s))))
                pre_active = sum(1 for db in rms_sec_db[pb0:pb1] if db > UNTRANSCRIBED_AD_ACTIVE_DB)
                if pre_active >= 4 and black_e > pre_s:
                    recovered_intervals.append((round(pre_s, 3), round(black_e, 3), round(black_e - pre_s, 3)))
                    print(
                        f"[Ad Gap Recovery] Visual black-slate promo in {mp4_path.name} "
                        f"({pre_s:.1f}-{black_e:.1f}s)"
                    )

    return recovered_intervals, recovered_cues


def is_ad_transcript(
    transcripts: list[dict],
    ad_indices: set[int] | None = None,
    max_lines: int = 4,
) -> bool:
    """
    Returns True when the chunk has no non-ad text lines (full/partial ad + silence)
    or when a short <= max_lines transcript matches an ad phrase split across 3+ cues.
    """
    if not transcripts:
        return False
    idx_set = ad_indices if ad_indices is not None else _find_ad_cue_indices(transcripts)
    has_non_ad_text = any(
        i not in idx_set and str(item.get("text", "")).strip()
        for i, item in enumerate(transcripts)
    )
    if idx_set and not has_non_ad_text:
        return True
    if not idx_set and len(transcripts) <= max_lines:
        combined = " ".join(_normalize_ad_text(item.get("text", "")) for item in transcripts)
        return any(phrase in combined for phrase in _NORMALIZED_AD_PHRASES)
    return False


def _record_state_event(new_state: str, msg: str, count_cam_event: bool = False) -> dict:
    """Updates stats['active_state'] and returns a timestamped event dict for chunk sidecars."""
    with state_lock:
        stats["active_state"] = new_state
        if count_cam_event:
            stats["cam_events"] += 1
    return {"time": time.strftime("%H:%M:%S"), "text": msg, "type": "info"}


@dataclass
class PipelineFlags:
    burn: bool = False
    merge_batch_size: int | None = None  # None = off; int = batch size (default 10)
    flush_merge: bool = False
    allow_mixed_res: bool = False
    beam_size: int = DEFAULT_WHISPER_BEAM_SIZE
    backlog_dir: str | None = None
    backlog_wait_process: bool = False
    backlog_cutoff_dt: datetime | None = None
    live_audio_monitor_active: bool = False
    chunk_settle_sec: float = 2.0
    no_mute: bool = False
    identify_speakers: bool = False
    cut_actors: tuple[str, ...] = ()
    keep_actors: tuple[str, ...] = ()
    keep_actor_gap: float = 15.0
    keep_actor_solo: bool = False
    voiceprints_dir: str | None = None
    speaker_min_sim: float = 0.45
    speaker_margin: float = 0.03
    speaker_merge_gap: float = 6.0
    speaker_device: str = "cpu"
    wespeaker_onnx: str | None = None
    cut_overlap: bool = False
    overlap_min_sec: float = 0.6
    overlap_gap: float = 2.5
    overlap_threshold: float = 0.50
    overlap_min_solo: float = 4.0
    overlap_max_chunk_ratio: float = 0.25


pipeline_flags = PipelineFlags()
speaker_identifier = SpeakerIdentifier()
overlap_detector = OverlapDetector()
_flags_initialized = False
_config_notices_emitted = False


def add_trimmer_args(parser: argparse.ArgumentParser, include_positional_input: bool = True) -> None:
    if include_positional_input:
        parser.add_argument(
            "input_path",
            nargs="?",
            default=None,
            help="Folder of catchup recordings (or a single .mp4/.mkv/.ts file) to split and trim.",
        )
    parser.add_argument(
        "--backlog-dir",
        "--input",
        dest="backlog_dir",
        type=str,
        default=None,
        metavar="PATH",
        help="Folder of catchup files (or a single video file) to split into 1-min chunks and process.",
    )
    parser.add_argument(
        "--no-mute",
        dest="no_mute",
        action="store_true",
        help="Cut production mutes, ad breaks, and filler cameras out of output video and remap subtitles.",
    )
    parser.add_argument(
        "--burn",
        action="store_true",
        help="Burn subtitles into chunks (off by default).",
    )
    parser.add_argument(
        "--merge",
        nargs="?",
        const=10,
        type=int,
        default=None,
        metavar="N",
        help="Merge chunks into bb/ in batches of N (default: 10 when --merge is passed).",
    )
    parser.add_argument(
        "--flush-merge",
        dest="flush_merge",
        action="store_true",
        help="Flush any trailing partial (< N) batch to bb/ when processing completes.",
    )
    parser.add_argument(
        "--allow-mixed-res",
        dest="allow_mixed_res",
        action="store_true",
        help="Keep mixed-resolution chunks (e.g. 720p episode + 1080p livestream) in the same --merge batch.",
    )
    parser.add_argument(
        "--beam-size",
        dest="beam_size",
        type=int,
        default=DEFAULT_WHISPER_BEAM_SIZE,
        metavar="N",
        help=f"Faster-Whisper beam size for transcription (default: {DEFAULT_WHISPER_BEAM_SIZE}; use 1 for faster greedy decoding).",
    )
    parser.add_argument(
        "--cut-actor",
        dest="cut_actors",
        action="append",
        default=[],
        metavar="NAME",
        help="Speaker/housemate name to cut out (repeatable or comma-separated, e.g. --cut-actor 'Name1,Name2').",
    )
    parser.add_argument(
        "--keep-actor",
        dest="keep_actors",
        action="append",
        default=[],
        metavar="NAME",
        help="Keep only scenes featuring these speaker(s) (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--keep-actor-gap",
        dest="keep_actor_gap",
        type=float,
        default=15.0,
        help="Max gap (seconds) between kept-actor cues to preserve the full conversation (default: 15.0).",
    )
    parser.add_argument(
        "--keep-actor-solo",
        dest="keep_actor_solo",
        action="store_true",
        help="Keep only the target actor's own turns instead of keeping conversation partners' replies.",
    )
    parser.add_argument(
        "--identify-speakers",
        dest="identify_speakers",
        action="store_true",
        help="Label speakers in SRT/JSON sidecars even without cutting (auto-enabled with --cut-actor/--keep-actor).",
    )
    parser.add_argument(
        "--voiceprints-dir",
        dest="voiceprints_dir",
        type=str,
        default=os.getenv("BBAU_VOICEPRINTS_DIR"),
        metavar="DIR",
        help="Path to voiceprints folder (defaults to ./voice if present).",
    )
    parser.add_argument(
        "--speaker-min-sim",
        dest="speaker_min_sim",
        type=float,
        default=0.45,
        help="Minimum hybrid cosine similarity to assign a speaker (default: 0.45).",
    )
    parser.add_argument(
        "--speaker-margin",
        dest="speaker_margin",
        type=float,
        default=0.03,
        help="Minimum similarity lead over runner-up enrolled speaker (default: 0.03).",
    )
    parser.add_argument(
        "--speaker-merge-gap",
        dest="speaker_merge_gap",
        type=float,
        default=6.0,
        help="Max gap (seconds) to merge adjacent cut-actor cues with no kept speaker between them (default: 6.0).",
    )
    parser.add_argument(
        "--speaker-device",
        dest="speaker_device",
        type=str,
        default=os.getenv("BBAU_SPEAKER_DEVICE", "cpu"),
        choices=["cpu", "cuda"],
        help="Device for WeSpeaker embeddings (default: cpu).",
    )
    parser.add_argument(
        "--wespeaker-onnx",
        dest="wespeaker_onnx",
        type=str,
        default=os.getenv("BBAU_WESPEAKER_ONNX"),
        metavar="FILE",
        help="Optional explicit WeSpeaker ONNX model path for CPU ONNX Runtime.",
    )
    parser.add_argument(
        "--cut-overlap",
        dest="cut_overlap",
        action="store_true",
        help="Cut intervals where 2+ people talk over each other (CPU ONNX pyannote-segmentation-3.0).",
    )
    parser.add_argument(
        "--overlap-min-sec",
        dest="overlap_min_sec",
        type=float,
        default=0.6,
        help="Minimum actual overlap duration (seconds) to cut (default: 0.6).",
    )
    parser.add_argument(
        "--overlap-gap",
        dest="overlap_gap",
        type=float,
        default=2.5,
        help="Max gap (seconds) to bridge adjacent overlap bursts into one cut (default: 2.5).",
    )
    parser.add_argument(
        "--overlap-threshold",
        dest="overlap_threshold",
        type=float,
        default=0.50,
        help="Overlap probability threshold in (0.0, 1.0] (default: 0.50).",
    )
    parser.add_argument(
        "--overlap-min-solo",
        dest="overlap_min_solo",
        type=float,
        default=4.0,
        help="Absorb surviving solo islands shorter than this many seconds (default: 4.0).",
    )
    parser.add_argument(
        "--overlap-max-chunk-ratio",
        dest="overlap_max_chunk_ratio",
        type=float,
        default=0.25,
        help="Archive whole chunk when actual overlap ratio >= R in [0.0, 1.0] (default: 0.25; 0 disables).",
    )


def parse_pipeline_args(
    argv: list[str] | None = None,
    add_help: bool = False,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="BBAU 26 offline stream trimmer, subtitle generator, and housemate filter.",
        add_help=add_help,
    )
    add_trimmer_args(parser, include_positional_input=True)
    return parser.parse_known_args(argv)


def apply_pipeline_flags(args: argparse.Namespace, emit_notices: bool = False, force: bool = False):
    global _flags_initialized, _config_notices_emitted
    if _flags_initialized and not force:
        if emit_notices and not _config_notices_emitted:
            _emit_config_notices()
        return
    if force:
        _config_notices_emitted = False

    if args.merge is not None and args.merge < 1:
        raise ValueError("--merge count must be at least 1")

    raw_input = getattr(args, "backlog_dir", None) or getattr(args, "input_path", None)
    pipeline_flags.backlog_dir = raw_input.strip() if raw_input else None
    pipeline_flags.backlog_wait_process = bool(getattr(args, "backlog_wait_process", False))
    pipeline_flags.burn = bool(args.burn)
    beam_size = int(getattr(args, "beam_size", DEFAULT_WHISPER_BEAM_SIZE))
    if beam_size < 1:
        raise ValueError("--beam-size must be at least 1")
    pipeline_flags.merge_batch_size = args.merge
    pipeline_flags.flush_merge = bool(getattr(args, "flush_merge", False))
    pipeline_flags.allow_mixed_res = bool(getattr(args, "allow_mixed_res", False))
    pipeline_flags.beam_size = beam_size
    pipeline_flags.no_mute = bool(args.no_mute)

    speaker_min_sim = float(getattr(args, "speaker_min_sim", 0.45))
    speaker_margin = float(getattr(args, "speaker_margin", 0.03))
    speaker_merge_gap = float(getattr(args, "speaker_merge_gap", 6.0))
    if not (0.0 < speaker_min_sim <= 1.0):
        raise ValueError("--speaker-min-sim must be in (0.0, 1.0]")
    if speaker_margin < 0.0:
        raise ValueError("--speaker-margin must be >= 0.0")
    if speaker_merge_gap < 0.0:
        raise ValueError("--speaker-merge-gap must be >= 0.0")

    raw_actors: list[str] = []
    for entry in (getattr(args, "cut_actors", None) or []):
        for part in str(entry).split(","):
            cleaned = part.strip()
            if cleaned:
                raw_actors.append(cleaned)
    pipeline_flags.cut_actors = tuple(dict.fromkeys(raw_actors))

    raw_keep_actors: list[str] = []
    for entry in (getattr(args, "keep_actors", None) or []):
        for part in str(entry).split(","):
            cleaned = part.strip()
            if cleaned:
                raw_keep_actors.append(cleaned)
    pipeline_flags.keep_actors = tuple(dict.fromkeys(raw_keep_actors))

    keep_actor_gap = float(getattr(args, "keep_actor_gap", 15.0))
    if keep_actor_gap < 0.0:
        raise ValueError("--keep-actor-gap must be >= 0.0")
    pipeline_flags.keep_actor_gap = keep_actor_gap
    pipeline_flags.keep_actor_solo = bool(getattr(args, "keep_actor_solo", False))
    pipeline_flags.identify_speakers = bool(
        getattr(args, "identify_speakers", False)
        or pipeline_flags.cut_actors
        or pipeline_flags.keep_actors
    )
    vp_dir_arg = getattr(args, "voiceprints_dir", None)
    pipeline_flags.voiceprints_dir = vp_dir_arg.strip() if vp_dir_arg else None
    pipeline_flags.speaker_min_sim = speaker_min_sim
    pipeline_flags.speaker_margin = speaker_margin
    pipeline_flags.speaker_merge_gap = speaker_merge_gap
    pipeline_flags.speaker_device = str(getattr(args, "speaker_device", "cpu") or "cpu").strip().lower()
    onnx_arg = getattr(args, "wespeaker_onnx", None)
    pipeline_flags.wespeaker_onnx = onnx_arg.strip() if onnx_arg else None

    overlap_min_sec = float(getattr(args, "overlap_min_sec", 0.6))
    overlap_gap = float(getattr(args, "overlap_gap", 2.5))
    overlap_threshold = float(getattr(args, "overlap_threshold", 0.50))
    overlap_min_solo = float(getattr(args, "overlap_min_solo", 4.0))
    overlap_max_chunk_ratio = float(getattr(args, "overlap_max_chunk_ratio", 0.25))
    if overlap_min_sec < 0.0:
        raise ValueError("--overlap-min-sec must be >= 0.0")
    if overlap_gap < 0.0:
        raise ValueError("--overlap-gap must be >= 0.0")
    if not (0.0 < overlap_threshold <= 1.0):
        raise ValueError("--overlap-threshold must be in (0.0, 1.0]")
    if overlap_min_solo < 0.0:
        raise ValueError("--overlap-min-solo must be >= 0.0")
    if not (0.0 <= overlap_max_chunk_ratio <= 1.0):
        raise ValueError("--overlap-max-chunk-ratio must be in [0.0, 1.0]")
    pipeline_flags.cut_overlap = bool(getattr(args, "cut_overlap", False))
    pipeline_flags.overlap_min_sec = overlap_min_sec
    pipeline_flags.overlap_gap = overlap_gap
    pipeline_flags.overlap_threshold = overlap_threshold
    pipeline_flags.overlap_min_solo = overlap_min_solo
    pipeline_flags.overlap_max_chunk_ratio = overlap_max_chunk_ratio

    speaker_identifier.configure(
        voiceprints_dir=(
            Path(pipeline_flags.voiceprints_dir)
            if pipeline_flags.voiceprints_dir
            else DEFAULT_VOICEPRINTS_DIR
        ),
        device=pipeline_flags.speaker_device,
        onnx_path=pipeline_flags.wespeaker_onnx or "",
    )
    _flags_initialized = True

    if emit_notices:
        _emit_config_notices()


def _emit_config_notices():
    global _config_notices_emitted
    if _config_notices_emitted:
        return
    _config_notices_emitted = True

    if pipeline_flags.no_mute:
        print("[Config] --no-mute enabled: cutting all muted/filler footage and remapping subtitles.")

    if pipeline_flags.cut_overlap:
        print(
            f"[Config] --cut-overlap enabled (min_sec={pipeline_flags.overlap_min_sec:.2f}s, "
            f"gap={pipeline_flags.overlap_gap:.2f}s, threshold={pipeline_flags.overlap_threshold:.2f}, "
            f"min_solo={pipeline_flags.overlap_min_solo:.1f}s, "
            f"chaos_ceiling={pipeline_flags.overlap_max_chunk_ratio * 100:.0f}%)."
        )

    if pipeline_flags.identify_speakers:
        profiles = speaker_identifier.load_profiles()
        print(
            f"[Config] Speaker ID enabled (device={pipeline_flags.speaker_device}, "
            f"voiceprints={speaker_identifier.voiceprints_dir}, enrolled={len(profiles)}, "
            f"min_sim={pipeline_flags.speaker_min_sim:.2f}, margin={pipeline_flags.speaker_margin:.2f})."
        )
        if pipeline_flags.cut_actors:
            enrolled_slugs = set(profiles.keys())
            missing_actors = [a for a in pipeline_flags.cut_actors if slugify_actor(a) not in enrolled_slugs]
            print(f"[Config] --cut-actor active for: {', '.join(pipeline_flags.cut_actors)}")
            if missing_actors:
                print(
                    f"[Config Warning] No voiceprint enrolled yet for: {', '.join(missing_actors)}. "
                    f"Enroll via: python speakers_cli.py enroll <chunk> <actor> <start> <end>"
                )
        if pipeline_flags.keep_actors:
            enrolled_slugs = set(profiles.keys())
            missing_keep = [a for a in pipeline_flags.keep_actors if slugify_actor(a) not in enrolled_slugs]
            mode_str = "solo" if pipeline_flags.keep_actor_solo else f"conversation gap={pipeline_flags.keep_actor_gap:.1f}s"
            print(f"[Config] --keep-actor active for: {', '.join(pipeline_flags.keep_actors)} ({mode_str})")
            if missing_keep:
                print(
                    f"[Config Warning] No voiceprint enrolled yet for: {', '.join(missing_keep)}. "
                    f"Enroll via: python speakers_cli.py enroll <chunk> <actor> <start> <end>"
                )


# Parse and validate CLI flags once before loading Whisper onto CUDA
model = None
_whisper_init_lock = threading.Lock()


def load_whisper_model():
    """Loads Faster-Whisper on CUDA once when transcription is needed."""
    global model
    if model is not None or os.getenv("SKIP_MODEL_LOAD") == "1":
        return model
    with _whisper_init_lock:
        if model is not None:
            return model
        from faster_whisper import WhisperModel

        print("[CLI] Loading Faster-Whisper model ('large-v3-turbo') on CUDA (int8)...")
        model = WhisperModel(
            "large-v3-turbo",
            device="cuda",
            compute_type="int8",
            device_index=0,
            cpu_threads=WHISPER_CPU_THREADS,
            num_workers=1,
        )
        print("[CLI] Whisper model loaded and ready on GPU.")
    return model


state_lock = threading.Lock()
transcribe_lock = threading.Lock()
nvenc_lock = threading.Lock()  # Serializes NVENC encodes to protect 3GB GTX 1060 VRAM
merge_lock = threading.Lock()
shutdown_event = threading.Event()
backlog_ready_event = threading.Event()
producers_done_event = threading.Event()
active_processes: set[subprocess.Popen] = set()
upstream_processes: set[subprocess.Popen] = set()
process_lock = threading.Lock()
burn_queue: queue.Queue[tuple[Path, Path]] = queue.Queue()
MAX_BURN_RETRIES = 3
burn_retries: dict[str, int] = {}
queued_burns: set[str] = set()
burn_queue_lock = threading.Lock()
worker_threads: list[threading.Thread] = []

stats = {
    "mute_count": 0,
    "mute_seconds": 0.0,
    "cam_events": 0,
    "swear_count": 0,
    "drama_count": 0,
    "active_state": "LIVE_HOUSE",
}

recent_transcript_texts: deque[str] = deque(maxlen=3)
processed_chunks: set[str] = set()
in_progress_chunks: set[str] = set()
chunk_retries: dict[str, int] = {}
merged_plain_chunks: set[str] = set()
prev_chunk_tail: dict[str, object] = {
    "end_dt": None,
    "ended_active": False,
    "last_speaker": None,
    "last_speaker_slug": None,
    "active_slugs": set(),
    "ended_with_kept": False,
    "session_centroids": {},
}

def register_process(proc: subprocess.Popen, is_upstream: bool = False):
    with process_lock:
        active_processes.add(proc)
        if is_upstream:
            upstream_processes.add(proc)


def unregister_process(proc: subprocess.Popen):
    with process_lock:
        active_processes.discard(proc)
        upstream_processes.discard(proc)


def _close_open_pipes(*pipes) -> None:
    for pipe in pipes:
        if pipe is not None:
            try:
                if not getattr(pipe, "closed", False):
                    pipe.close()
            except Exception:
                pass


def _start_stderr_reader(proc: subprocess.Popen, prefix: str = "") -> queue.Queue[str | None]:
    q: queue.Queue[str | None] = queue.Queue()
    if proc.stderr is None:
        q.put(None)
        return q

    def _reader() -> None:
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="ignore").rstrip("\r\n")
                q.put(f"{prefix}{line}" if (prefix and line) else line)
        except Exception:
            pass
        finally:
            q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    return q


def _stop_ffmpeg_gracefully(proc: subprocess.Popen, wait_timeout: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    sent_signal = False
    # Only write 'q\n' when stdin is an actual PIPE owned by Python (not an upstream Popen.stdout)
    if proc.stdin is not None and not hasattr(proc.stdin, "read"):
        try:
            if not proc.stdin.closed and proc.stdin.writable():
                proc.stdin.write(b"q\n")
                proc.stdin.flush()
                proc.stdin.close()
                sent_signal = True
        except Exception:
            pass

    if not sent_signal:
        try:
            proc.terminate()
        except Exception:
            pass

    try:
        proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass


def _stop_process_cleanly(proc: subprocess.Popen | None, wait_timeout: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def terminate_all_processes():
    """
    Gracefully shuts down tracked subprocesses:
    1) Sends 'q' to writable FFmpeg stdin (live-edge chunker),
    2) Terminates upstream yt-dlp processes first and waits briefly so DVR FFmpeg receives clean EOF and flushes moov,
    3) Waits on graceful/deferred FFmpeg processes, then kills remaining upstreams before straggling FFmpeg processes.
    """
    with process_lock:
        procs = list(active_processes)
        upstreams = set(upstream_processes)

    upstream_procs = [p for p in procs if p in upstreams and p.poll() is None]
    for proc in upstream_procs:
        try:
            proc.terminate()
        except Exception:
            pass

    graceful_procs = []
    deferred_procs = []
    for proc in procs:
        if proc.poll() is not None or proc in upstreams:
            continue
        if proc.stdin is not None and not hasattr(proc.stdin, "read"):
            try:
                if not proc.stdin.closed and proc.stdin.writable():
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    graceful_procs.append(proc)
                    continue
            except Exception:
                pass
        if upstreams:
            deferred_procs.append(proc)
        else:
            try:
                proc.terminate()
            except Exception:
                pass

    # Give upstream processes a short window to exit and deliver clean EOF via relays
    upstream_deadline = time.monotonic() + 2.0
    for proc in upstream_procs:
        if proc.poll() is not None:
            continue
        remaining = max(0.1, upstream_deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except Exception:
            pass

    deadline = time.monotonic() + 5.0
    for proc in graceful_procs + deferred_procs:
        if proc.poll() is not None:
            continue
        remaining = max(0.1, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass

    # Kill straggling upstreams first so downstream FFmpeg readers unblock before final kill
    for proc in upstream_procs:
        if proc.poll() is not None:
            continue
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass

    for proc in procs:
        if proc.poll() is not None:
            continue
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass


def _prev_chunk_ended_active(chunk_start_dt: datetime, max_gap_sec: float = 5.0) -> bool:
    """Returns True only if the immediately preceding chunk ended in active non-ad audio."""
    with state_lock:
        prev_end = prev_chunk_tail["end_dt"]
        if prev_end is None or not prev_chunk_tail["ended_active"]:
            return False
        return abs((chunk_start_dt - prev_end).total_seconds()) <= max_gap_sec


def _prev_chunk_tail_speaker(
    chunk_start_dt: datetime,
    max_gap_sec: float = 5.0,
) -> tuple[str | None, str | None]:
    """Returns (speaker, speaker_slug) if the immediately preceding chunk ended with a speaker."""
    with state_lock:
        prev_end = prev_chunk_tail["end_dt"]
        if prev_end is None:
            return None, None
        if abs((chunk_start_dt - prev_end).total_seconds()) > max_gap_sec:
            return None, None
        spk = prev_chunk_tail.get("last_speaker")
        slug = prev_chunk_tail.get("last_speaker_slug")
        return (str(spk), str(slug)) if (spk and slug) else (None, None)


def _prev_chunk_scene_context(
    chunk_start_dt: datetime,
    max_gap_sec: float = 5.0,
) -> tuple[set[str], bool, dict]:
    with state_lock:
        prev_end = prev_chunk_tail["end_dt"]
        if prev_end is None or abs((chunk_start_dt - prev_end).total_seconds()) > max_gap_sec:
            return set(), False, {}
        slugs = set(prev_chunk_tail.get("active_slugs") or ())
        centroids = dict(prev_chunk_tail.get("session_centroids") or {})
        return slugs, bool(prev_chunk_tail.get("ended_with_kept")), centroids


def _update_prev_chunk_tail(
    chunk_end_dt: datetime,
    ended_active: bool,
    last_speaker: str | None = None,
    last_speaker_slug: str | None = None,
    active_slugs: set[str] | None = None,
    ended_with_kept: bool = False,
    session_centroids: dict | None = None,
) -> None:
    with state_lock:
        prev_end = prev_chunk_tail["end_dt"]
        if prev_end is None or chunk_end_dt >= prev_end:
            prev_chunk_tail["end_dt"] = chunk_end_dt
            prev_chunk_tail["ended_active"] = ended_active
            prev_chunk_tail["last_speaker"] = last_speaker
            prev_chunk_tail["last_speaker_slug"] = last_speaker_slug
            prev_chunk_tail["active_slugs"] = set(active_slugs or ())
            prev_chunk_tail["ended_with_kept"] = bool(ended_with_kept)
            prev_chunk_tail["session_centroids"] = dict(session_centroids or {})


def try_claim_chunk(chunk_name: str) -> bool:
    with state_lock:
        if chunk_name in processed_chunks or chunk_name in in_progress_chunks:
            return False
        in_progress_chunks.add(chunk_name)
        return True


def release_chunk(chunk_name: str):
    with state_lock:
        in_progress_chunks.discard(chunk_name)


def quarantine_corrupt_chunk(chunk_path: Path):
    """Moves unrecoverable/unfinalized chunks out of segments/ so startup stays clean."""
    try:
        if not chunk_path.exists():
            return
        CORRUPT_DIR.mkdir(exist_ok=True)
        dest = CORRUPT_DIR / chunk_path.name
        chunk_path.replace(dest)
        print(f"[Quarantine] Moved broken chunk to {dest}")
    except Exception as e:
        print(f"[Quarantine Error] Could not move {chunk_path.name}: {e}")


def enqueue_burn(mp4_path: Path, srt_path: Path):
    if not pipeline_flags.burn or shutdown_event.is_set():
        return
    out_mp4 = BURNED_DIR / mp4_path.name
    if out_mp4.exists() and out_mp4.stat().st_size > 0:
        return
    with burn_queue_lock:
        if mp4_path.name in queued_burns:
            return
        queued_burns.add(mp4_path.name)
    burn_queue.put((mp4_path, srt_path))


try:
    import numpy as _np
except ImportError:
    _np = None


def _mean_sq_to_db(mean_sq: float) -> float:
    rms = math.sqrt(max(0.0, mean_sq)) / 32768.0
    return 20.0 * math.log10(max(rms, 1e-6))

def _compute_1s_rms_db(pcm_bytes: bytes, sample_rate: int, noise_db: float) -> tuple[list[float], int]:
    """Computes 1-second RMS dBFS blocks and count of blocks exceeding `noise_db` without integer overflow."""
    usable_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_bytes <= 0 or sample_rate <= 0:
        return [], 0

    min_samples = max(1, sample_rate // 4)
    rms_values_db: list[float] = []
    active_sec = 0

    if _np is not None:
        arr = _np.frombuffer(pcm_bytes[:usable_bytes], dtype=_np.int16)
        total_samples = len(arr)
        for offset in range(0, total_samples, sample_rate):
            block = arr[offset : offset + sample_rate]
            if len(block) < min_samples:
                continue
            db = _mean_sq_to_db(float(_np.mean(block.astype(_np.float64) ** 2)))
            rms_values_db.append(db)
            if db > noise_db:
                active_sec += 1
        return rms_values_db, active_sec

    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable_bytes])
    total_samples = len(samples)
    for offset in range(0, total_samples, sample_rate):
        block = samples[offset : offset + sample_rate]
        if len(block) < min_samples:
            continue
        db = _mean_sq_to_db(sum(s * s for s in block) / len(block))
        rms_values_db.append(db)
        if db > noise_db:
            active_sec += 1
    return rms_values_db, active_sec


def analyze_chunk_audio(
    mp4_path: Path,
    noise_db: float = SILENCE_NOISE_DB,
    min_dur: float = MUTE_MULTI_MIN_GAP_SECONDS,
    return_pcm: bool = False,
) -> dict:
    """
    Single-pass zero-drift audio probe on `mp4_path`:
    - Runs `silencedetect` on stderr for exact chunk-relative silence intervals.
    - Streams 16 kHz mono s16le PCM on stdout to compute 1-second RMS stats (`rms_p90_db`, `active_sec`, `rms_sec_db`).
    """
    sample_rate = 16000
    probe_min_dur = min(min_dur, 2.0)
    cmd = [
        FFMPEG_INGEST_BIN,
        "-nostdin",
        "-nostats",
        "-loglevel", "info",
        "-threads", "1",
        "-i", str(mp4_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-af", f"silencedetect=noise={noise_db:.1f}dB:d={probe_min_dur:.1f}",
        "-f", "s16le",
        "pipe:1",
    ]
    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS

    intervals: list[tuple[float, float, float]] = []
    open_start: float | None = None
    rms_values_db: list[float] = []
    active_sec = 0
    audio_16k = None
    proc = None

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        register_process(proc)
        pcm_bytes, stderr_data = proc.communicate(timeout=60)

        if pcm_bytes:
            rms_values_db, active_sec = _compute_1s_rms_db(pcm_bytes, sample_rate, noise_db)
            if return_pcm and _np is not None:
                usable_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
                if usable_bytes > 0:
                    audio_16k = (
                        _np.frombuffer(pcm_bytes[:usable_bytes], dtype=_np.int16)
                        .astype(_np.float32) / 32768.0
                    )

        chunk_dur: float | None = None

        def get_chunk_dur() -> float:
            nonlocal chunk_dur
            if chunk_dur is None:
                chunk_dur = probe_media_duration_cached(mp4_path, default=0.0)
            return chunk_dur

        stderr_text = stderr_data.decode("utf-8", errors="ignore") if stderr_data else ""
        for line in stderr_text.splitlines():
            m_start = SILENCE_START_REGEX.search(line)
            if m_start:
                open_start = max(0.0, float(m_start.group(1)))
                continue

            m_end = SILENCE_END_REGEX.search(line)
            if m_end:
                dur_limit = get_chunk_dur()
                raw_end = float(m_end.group(1))
                end_sec = min(dur_limit, raw_end) if dur_limit > 0 else raw_end
                dur_sec = float(m_end.group(2))
                start_sec = open_start if open_start is not None else max(0.0, end_sec - dur_sec)
                if end_sec > start_sec:
                    intervals.append((
                        round(start_sec, 3),
                        round(end_sec, 3),
                        round(end_sec - start_sec, 3),
                    ))
                open_start = None

        if open_start is not None:
            dur_limit = get_chunk_dur()
            if dur_limit > open_start:
                dur_sec = round(dur_limit - open_start, 3)
                intervals.append((round(open_start, 3), round(dur_limit, 3), dur_sec))
    except Exception as e:
        print(f"[Audio Probe Warning] {mp4_path.name}: {e}")
    finally:
        if proc is not None:
            _stop_process_cleanly(proc, wait_timeout=2.0)
            _close_open_pipes(proc.stdout, proc.stderr)
            unregister_process(proc)

    if intervals:
        merged_intervals: list[tuple[float, float, float]] = []
        for s_start, s_end, _ in sorted(intervals, key=lambda x: x[0]):
            if merged_intervals and (s_start - merged_intervals[-1][1]) <= SILENCE_BRIDGE_GAP_SECONDS:
                prev_s, prev_e, _ = merged_intervals[-1]
                new_e = max(prev_e, s_end)
                merged_intervals[-1] = (round(prev_s, 3), round(new_e, 3), round(new_e - prev_s, 3))
            else:
                merged_intervals.append((round(s_start, 3), round(s_end, 3), round(s_end - s_start, 3)))
        intervals = [span for span in merged_intervals if span[2] >= min_dur]
    else:
        merged_intervals = []

    if rms_values_db:
        sorted_rms = sorted(rms_values_db)
        p90_idx = min(len(sorted_rms) - 1, int(math.ceil(0.90 * len(sorted_rms))) - 1)
        rms_p90_db = round(sorted_rms[p90_idx], 2)
    else:
        rms_p90_db = -90.0

    return {
        "silences": intervals,
        "all_silences": merged_intervals,
        "rms_p90_db": rms_p90_db,
        "active_sec": active_sec,
        "rms_windows": len(rms_values_db),
        "rms_sec_db": rms_values_db,
        "audio_16k": audio_16k,
    }


def cue_overlaps_silence(
    start_sec: float,
    end_sec: float,
    silences: list[tuple[float, float, float]],
    min_overlap: float = 1.0,
) -> bool:
    """Returns True if [start_sec, end_sec] overlaps any silence gap by at least `min_overlap` seconds."""
    if end_sec <= start_sec:
        return False
    for s_start, s_end, _ in silences:
        if min(end_sec, s_end) - max(start_sec, s_start) >= min_overlap:
            return True
    return False


def estimate_active_speech_seconds(
    transcripts: list[dict],
    rms_sec_db: list[float],
    silences: list[tuple[float, float, float]],
    floor_db: float = SILENCE_NOISE_DB,
) -> float:
    """
    Estimates active vocalization seconds without `word_timestamps=True` by checking
    which 1-second bins inside each cue exceed `floor_db` and aren't inside a silence span.
    """
    if not transcripts or not rms_sec_db:
        return 0.0

    active_bins: set[int] = set()
    n_bins = len(rms_sec_db)

    for item in transcripts:
        seg_start = max(0.0, float(item.get("start", 0.0)))
        seg_end = max(seg_start, float(item.get("end", 0.0)))
        if seg_end <= seg_start:
            continue

        start_bin = max(0, min(n_bins - 1, int(seg_start)))
        end_bin = max(start_bin + 1, min(n_bins, int(math.ceil(seg_end))))

        for b in range(start_bin, end_bin):
            if rms_sec_db[b] <= floor_db:
                continue
            bin_mid = b + 0.5
            in_silence = any(s_start <= bin_mid <= s_end for s_start, s_end, _ in silences)
            if not in_silence:
                active_bins.add(b)

    return float(len(active_bins))


def is_dead_or_hallucinated_chunk(transcripts: list[dict], audio_metrics: dict) -> tuple[bool, str]:
    """
    Catches sustained low-energy / Whisper-hallucination chunks (e.g., 103359.mp4) where 1s RMS
    stays below -45dB almost the entire minute and SRT text is sparse or low-density stretched filler.
    """
    if not transcripts or audio_metrics.get("rms_windows", 0) == 0:
        return False, ""

    active_sec = audio_metrics.get("active_sec", 0)
    rms_p90_db = audio_metrics.get("rms_p90_db", 0.0)
    silences = audio_metrics.get("silences", [])
    rms_sec_db = audio_metrics.get("rms_sec_db", [])
    speech_sec = estimate_active_speech_seconds(transcripts, rms_sec_db, silences)

    if active_sec > DEAD_RMS_MAX_ACTIVE_SECONDS or rms_p90_db > DEAD_RMS_P90_CEILING_DB:
        return False, ""

    total_chars = sum(len(str(item.get("text", "")).strip()) for item in transcripts)
    if total_chars < DEAD_SRT_MIN_CHARS and speech_sec <= 1.0:
        return (
            True,
            f"low 1s RMS (active={active_sec}s, speech~={speech_sec:.0f}s, p90={rms_p90_db:.1f}dB) + sparse text ({total_chars} chars)",
        )

    max_cue_dur = max(
        max(0.0, float(t.get("end", 0.0)) - float(t.get("start", 0.0)))
        for t in transcripts
    )
    total_cue_dur = sum(
        max(0.0, float(t.get("end", 0.0)) - float(t.get("start", 0.0)))
        for t in transcripts
    )
    overall_cps = total_chars / max(total_cue_dur, 0.1)
    any_overlaps_gap = any(
        cue_overlaps_silence(float(t.get("start", 0.0)), float(t.get("end", 0.0)), silences, min_overlap=2.0)
        for t in transcripts
    )
    if (
        max_cue_dur >= DEAD_SRT_STRETCHED_CUE_SECONDS
        and overall_cps < DEAD_MIN_CHARS_PER_SEC
        and (any_overlaps_gap or speech_sec <= 1.0)
    ):
        return (
            True,
            f"low 1s RMS (p90={rms_p90_db:.1f}dB, speech~={speech_sec:.0f}s) + sparse stretched cues ({total_cue_dur:.1f}s, {overall_cps:.2f}c/s)",
        )

    return False, ""


def should_trim_mute_intervals(silences: list[tuple[float, float, float]]) -> tuple[bool, str]:
    """
    Returns (True, reason) if:
    - Rule A: Any single continuous silence interval has dur >= 15.0s, OR
    - Rule B: Continuous silence intervals with dur >= 10.0s sum to >= 30.0s.
    """
    if not silences:
        return False, ""

    reasons = []
    max_single = max(dur for _, _, dur in silences)
    if max_single >= MUTE_SINGLE_CUT_SECONDS:
        reasons.append(f"Rule A: continuous mute {max_single:.1f}s >= {MUTE_SINGLE_CUT_SECONDS:.0f}s")

    qualifying_sum = sum(dur for _, _, dur in silences if dur >= MUTE_MULTI_MIN_GAP_SECONDS)
    if qualifying_sum >= MUTE_MULTI_TOTAL_SECONDS:
        reasons.append(f"Rule B: mutes >={MUTE_MULTI_MIN_GAP_SECONDS:.0f}s sum {qualifying_sum:.1f}s >= {MUTE_MULTI_TOTAL_SECONDS:.0f}s")

    if reasons:
        return True, " & ".join(reasons)
    return False, ""


def compute_kept_segments(silences: list[tuple[float, float, float]], total_dur: float) -> list[tuple[float, float]]:
    """Inverts silence intervals into non-silent [start, end] spans inside [0, total_dur]."""
    if total_dur <= 0.0:
        return []

    clamped = []
    for s_start, s_end, _ in sorted(silences, key=lambda x: x[0]):
        a = max(0.0, min(total_dur, s_start))
        b = max(0.0, min(total_dur, s_end))
        if b > a:
            clamped.append((a, b))

    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in clamped:
        if s_start > cursor + 0.05:
            kept.append((round(cursor, 3), round(s_start, 3)))
        cursor = max(cursor, s_end)

    if total_dur > cursor + 0.05:
        kept.append((round(cursor, 3), round(total_dur, 3)))

    return kept


def remap_transcripts_to_kept_segments(
    transcripts: list[dict],
    kept_segments: list[tuple[float, float]],
    chunk_start_dt: datetime,
    total_dur: float = 60.0,
) -> tuple[list[dict], list[str]]:
    """
    Shifts transcript items and SRT entries onto the concatenated kept-audio timeline,
    applying a small speech edge-pad (clamped to neighbor midpoints so adjacent cues
    never overlap) and merging contiguous shifted spans across kept-segment boundaries.
    """
    mapped_spans: list[tuple[float, float, float, float]] = []
    out_cursor = 0.0
    for k_start, k_end in kept_segments:
        k_dur = k_end - k_start
        if k_dur <= 0.0:
            continue
        mapped_spans.append((k_start, k_end, out_cursor, out_cursor + k_dur))
        out_cursor += k_dur

    valid_items = [
        item for item in transcripts
        if float(item.get("end", 0.0)) > float(item.get("start", 0.0))
        and str(item.get("text", "")).strip()
    ]

    remapped_transcripts: list[dict] = []
    srt_lines: list[str] = []
    idx = 1

    for i, item in enumerate(valid_items):
        orig_start = float(item.get("start", 0.0))
        orig_end = float(item.get("end", 0.0))
        text = str(item.get("text", "")).strip()

        if i > 0:
            prev_end = float(valid_items[i - 1].get("end", 0.0))
            prev_boundary = (prev_end + orig_start) / 2.0 if orig_start >= prev_end else orig_start
        else:
            prev_boundary = 0.0

        if (i + 1) < len(valid_items):
            next_start = float(valid_items[i + 1].get("start", total_dur))
            next_boundary = (orig_end + next_start) / 2.0 if next_start >= orig_end else orig_end
        else:
            next_boundary = total_dur

        padded_start = max(0.0, prev_boundary, orig_start - KEEP_SPEECH_PAD_SECONDS)
        padded_end = min(total_dur, next_boundary, orig_end + KEEP_SPEECH_PAD_SECONDS)

        shifted_spans: list[tuple[float, float]] = []
        was_clipped = False
        raw_kept_overlap = 0.0
        for k_start, k_end, o_start, _ in mapped_spans:
            raw_ov = min(orig_end, k_end) - max(orig_start, k_start)
            if raw_ov <= 0.0:
                continue
            raw_kept_overlap += raw_ov
            if orig_start < (k_start - 0.05) or orig_end > (k_end + 0.05):
                was_clipped = True
            ov_start = max(padded_start, k_start)
            ov_end = min(padded_end, k_end)
            if ov_end > ov_start:
                mapped_a = round(o_start + (ov_start - k_start), 2)
                mapped_b = round(o_start + (ov_end - k_start), 2)
                if mapped_b > mapped_a:
                    shifted_spans.append((mapped_a, mapped_b))

        if not shifted_spans:
            continue

        merged_spans: list[tuple[float, float]] = []
        for s_start, s_end in sorted(shifted_spans):
            if merged_spans and abs(s_start - merged_spans[-1][1]) <= 0.05:
                prev_start, prev_end = merged_spans[-1]
                merged_spans[-1] = (prev_start, max(prev_end, s_end))
            else:
                merged_spans.append((s_start, s_end))

        primary_start, primary_end = max(merged_spans, key=lambda span: span[1] - span[0])
        if remapped_transcripts and primary_start < remapped_transcripts[-1]["end"]:
            primary_start = remapped_transcripts[-1]["end"]
        min_cue_dur = MIN_REMAPPED_CUE_SECONDS if was_clipped else 0.15
        if (was_clipped and raw_kept_overlap < min_cue_dur) or (primary_end - primary_start) < min_cue_dur:
            continue

        line_dt = chunk_start_dt + timedelta(seconds=primary_start)
        updated_item = {k: v for k, v in item.items() if not k.startswith("_")}
        updated_item["time"] = line_dt.strftime("%H:%M:%S")
        updated_item["start"] = primary_start
        updated_item["end"] = primary_end
        updated_item["text"] = text
        remapped_transcripts.append(updated_item)

        srt_text = format_speaker_srt_text(updated_item)
        srt_lines.append(
            f"{idx}\n{format_srt_time(primary_start)} --> {format_srt_time(primary_end)}\n{srt_text}\n"
        )
        idx += 1

    return remapped_transcripts, srt_lines


def build_trimmed_sound_clip(
    src_mp4: Path,
    out_mp4: Path,
    kept_segments: list[tuple[float, float]],
    cq: int = 21,
    preset: str = "p1",
    max_inputs_per_pass: int = NVENC_MAX_TRIM_INPUTS,
) -> bool:
    """Extracts and concatenates non-silent `kept_segments` from `src_mp4` into `out_mp4`."""
    slices = [
        MediaSlice(src_mp4=src_mp4, start_sec=a, duration_sec=(b - a))
        for (a, b) in kept_segments
        if (b - a) >= 0.25
    ]
    return encode_and_concat_slices(
        slices,
        out_mp4,
        cq=cq,
        preset=preset,
        max_inputs_per_pass=max_inputs_per_pass,
        nvenc_lock=nvenc_lock,
        register_fn=register_process,
        unregister_fn=unregister_process,
        label="Mute Trim",
        audio_fade_sec=0.015,
    )


def burn_chunk(mp4_path: Path, srt_path: Path, out_mp4: Path, cq: int = 21, preset: str = "p1") -> bool:
    """Burns .srt subtitles into an MP4 chunk using low-VRAM Pascal NVENC with 1s IDR keyframes."""
    BURNED_DIR.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_name(f"{out_mp4.stem}.tmp.mp4")

    cmd = [
        FFMPEG_BIN, "-y", "-nostdin", "-loglevel", "error",
        "-threads", FFMPEG_ENCODE_THREADS,
        "-filter_threads", FFMPEG_FILTER_THREADS,
        "-i", str(mp4_path),
    ]
    if srt_path.exists() and srt_path.stat().st_size > 0:
        escaped_srt = escape_ffmpeg_filter_path(srt_path)
        cmd += ["-vf", f"subtitles='{escaped_srt}'"]

    cmd += [
        "-c:v", "h264_nvenc",
        "-profile:v", NVENC_PROFILE,
        "-level", NVENC_LEVEL,
        "-coder", "cabac",
        "-preset", preset,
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
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]

    try:
        rc, err_msg = run_managed_subprocess(
            cmd,
            timeout=300,
            register_fn=register_process,
            unregister_fn=unregister_process,
            lock=nvenc_lock,
            label="Burn",
        )
        if rc != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size == 0:
            print(f"[Burn Error] Failed burning {mp4_path.name}: {err_msg}")
            return False
        tmp_mp4.replace(out_mp4)
        return True
    finally:
        tmp_mp4.unlink(missing_ok=True)


_merge_seq = 0
MERGED_PLAIN_MANIFEST = MERGED_DIR / ".merged_plain_chunks.json"


def _load_merged_plain_manifest() -> set[str]:
    if not MERGED_PLAIN_MANIFEST.exists() or MERGED_PLAIN_MANIFEST.stat().st_size == 0:
        return set()
    try:
        data = json.loads(MERGED_PLAIN_MANIFEST.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(name) for name in data}
    except Exception:
        pass
    return set()


def _save_merged_plain_manifest(names: set[str]) -> None:
    MERGED_DIR.mkdir(exist_ok=True)
    tmp_path = MERGED_PLAIN_MANIFEST.with_name(f"{MERGED_PLAIN_MANIFEST.name}.tmp")
    tmp_path.write_text(json.dumps(sorted(names), indent=2), encoding="utf-8")
    tmp_path.replace(MERGED_PLAIN_MANIFEST)


def _merge_chunk_batch_locked(
    batch_size: int = 10,
    from_burned: bool = False,
    flush_partial: bool = False,
    allow_mixed_res: bool = False,
) -> Path | None:
    """Internal locked implementation of `merge_chunk_batch` enforcing strict contiguous ordering."""
    global _merge_seq
    source_dir = BURNED_DIR if from_burned else CHUNK_DIR
    now_ts = time.time()

    with state_lock:
        busy_names = set(in_progress_chunks)
        already_merged = set(merged_plain_chunks)
        ready_plain = set(processed_chunks)
    if from_burned:
        with burn_queue_lock:
            pending_burns = set(queued_burns)
    else:
        pending_burns = set()

    pending_blockers = sorted(
        name for name in (busy_names | pending_burns)
        if CHUNK_NAME_REGEX.match(name)
    )
    first_blocker = pending_blockers[0] if pending_blockers else None

    candidates = []
    for f in sorted(source_dir.glob("chunk_*.mp4"), key=lambda p: p.name):
        if not CHUNK_NAME_REGEX.match(f.name):
            continue
        if first_blocker is not None and f.name >= first_blocker:
            break
        if not from_burned:
            if f.name in already_merged:
                continue
            if f.name in busy_names or f.name not in ready_plain:
                break
        try:
            st = f.stat()
        except FileNotFoundError:
            continue
        if st.st_size == 0:
            break
        if not from_burned and not producers_done_event.is_set() and (now_ts - st.st_mtime) < 5.0:
            break
        candidates.append(f)

    if not candidates:
        return None

    first_sig = probe_stream_signature_cached(candidates[0])
    first_res = first_sig[0][2:4] if first_sig and first_sig[0] else None
    batch = [candidates[0]]
    sig_set = {first_sig}
    res_changed = False

    for c in candidates[1:batch_size]:
        sig = probe_stream_signature_cached(c)
        res = sig[0][2:4] if sig and sig[0] else None
        if not allow_mixed_res and first_res and res and res != first_res:
            res_changed = True
            break
        batch.append(c)
        sig_set.add(sig)

    if len(batch) < batch_size and not res_changed and not flush_partial:
        return None

    uniform_signatures = (None not in sig_set) and (len(sig_set) == 1)
    if uniform_signatures:
        for p in batch:
            deltas = probe_keyframe_deltas_cached(p)
            if not deltas or max(deltas) > MAX_COPY_KEYFRAME_DELTA_SEC:
                uniform_signatures = False
                break

    if uniform_signatures and not batch_specs_copy_compatible(batch):
        uniform_signatures = False

    audio_rate = probe_audio_sample_rate(batch[0], default_rate=48000)

    MERGED_DIR.mkdir(exist_ok=True)
    _merge_seq += 1
    stamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_merge_seq:03d}"
    prefix = "burned_batch" if from_burned else "plain_batch"
    meta_file = source_dir / f"batch{len(batch)}_{stamp}.ffmeta"
    merged_file = MERGED_DIR / f"{prefix}{len(batch)}_{stamp}.mp4"
    tmp_merged = MERGED_DIR / f"{prefix}{len(batch)}_{stamp}.tmp.mp4"

    batch_slices = [
        MediaSlice(
            src_mp4=p,
            start_sec=0.0,
            duration_sec=probe_media_duration_cached(p),
            label=parse_chunk_start_dt(p).strftime("%H:%M:%S"),
        )
        for p in batch
    ]

    try:
        build_ffmeta_chapters(batch_slices, meta_file)

        if uniform_signatures:
            ok = concat_files_copy(
                batch,
                tmp_merged,
                meta_path=meta_file,
                timeout=300,
                register_fn=register_process,
                unregister_fn=unregister_process,
                label="Merge Copy",
                sync_audio=(len(batch) > 1),
                audio_rate=audio_rate,
            )
            if not ok:
                return None
            mode_label = "copy+resync-audio" if len(batch) > 1 else "copy"
        else:
            ok, n_copy, n_enc = encode_and_concat_hybrid(
                batch_slices,
                tmp_merged,
                cq=21,
                preset="p1",
                nvenc_lock=nvenc_lock,
                register_fn=register_process,
                unregister_fn=unregister_process,
                label="Merge Hybrid",
                meta_path=meta_file,
                sync_audio=True,
            )
            if not ok:
                return None
            mode_label = f"hybrid: {n_copy} copy + {n_enc} nvenc"

        tmp_merged.replace(merged_file)

        if not from_burned:
            merged_srt = merged_file.with_suffix(".srt")
            cue_count = build_concat_srt(batch_slices, merged_srt)
            if cue_count == 0:
                merged_srt.unlink(missing_ok=True)

        if from_burned:
            for p in batch:
                try:
                    p.unlink()
                except Exception as e:
                    print(f"[Merge Cleanup Warning] Could not delete {p.name}: {e}")
            print(f"[Merger] Created {merged_file.name} ({mode_label}) and removed {len(batch)} burned chunks.")
        else:
            with state_lock:
                for p in batch:
                    merged_plain_chunks.add(p.name)
                merged_snapshot = set(merged_plain_chunks)
            _save_merged_plain_manifest(merged_snapshot)
            print(f"[Merger] Created {merged_file.name} ({mode_label}) from {len(batch)} plain chunks (kept in segments/).")

        return merged_file
    except Exception as e:
        print(f"[Merge Exception] {e}")
        return None
    finally:
        tmp_merged.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)


def merge_chunk_batch(
    batch_size: int = 10,
    from_burned: bool = False,
    blocking: bool = False,
    flush_partial: bool = False,
    allow_mixed_res: bool = False,
) -> Path | None:
    """
    Merges closed chunks in strict chronological order into `MERGED_DIR`, draining
    all currently available full batches until no complete batch remains.
    """
    if batch_size < 1:
        return None
    if not merge_lock.acquire(blocking=blocking):
        return None
    last_merged: Path | None = None
    try:
        while not shutdown_event.is_set():
            merged = _merge_chunk_batch_locked(
                batch_size=batch_size,
                from_burned=from_burned,
                flush_partial=flush_partial,
                allow_mixed_res=allow_mixed_res,
            )
            if merged is None:
                break
            last_merged = merged
        return last_merged
    finally:
        merge_lock.release()


def archive_relocated_chunk(
    target_chunk: Path,
    target_dir: Path,
    new_state: str,
    reason: str,
    transcripts: list[dict],
    srt_lines: list[str],
):
    """Moves a full chunk + sidecars out of CHUNK_DIR into `target_dir` (`mute/`, `ad_trim/`, or `actor_trim/`)."""
    stem = target_chunk.stem
    srt_path = CHUNK_DIR / f"{stem}.srt"
    json_path = CHUNK_DIR / f"{stem}.json"

    print(f"[Processor] Matched {reason} for {target_chunk.name}. Relocating to {target_dir.name}/ & updating state to {new_state}...")
    target_dir.mkdir(parents=True, exist_ok=True)
    with state_lock:
        stats["active_state"] = new_state
        stats["cam_events"] += 1
        stats_snapshot = dict(stats)
        msg = f"[FEED STATE] Switched to {new_state} ({reason} in {target_chunk.name})"
        event_item = {
            "time": time.strftime("%H:%M:%S"),
            "text": msg,
            "type": "info",
        }

    archived_metadata = {
        "chunk": target_chunk.name,
        "stats": stats_snapshot,
        "transcripts": _clean_transcripts_for_json(transcripts),
        "new_event": event_item,
    }
    (target_dir / f"{stem}.json").write_text(json.dumps(archived_metadata, indent=2), encoding="utf-8")
    (target_dir / f"{stem}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

    if target_chunk.exists():
        target_chunk.replace(target_dir / target_chunk.name)
    if srt_path.exists():
        srt_path.unlink()
    if json_path.exists():
        json_path.unlink()

    with state_lock:
        processed_chunks.add(target_chunk.name)
        chunk_retries.pop(target_chunk.name, None)


def _validate_chunk_for_transcription(chunk_path: Path) -> float:
    """Validates stream signature and duration before audio analysis or Whisper decoding."""
    sig = probe_stream_signature_cached(chunk_path)
    if not sig or not isinstance(sig, tuple) or len(sig) < 2:
        raise ValueError(f"Invalid stream signature for {chunk_path.name}")
    vid_sig, aud_sig = sig[0], sig[1]
    if vid_sig is None and aud_sig is None:
        raise ValueError(f"No readable video or audio streams in {chunk_path.name}")
    if aud_sig is None:
        raise ValueError(f"Missing audio stream in {chunk_path.name}")

    dur = probe_media_duration_cached(chunk_path, default=0.0)
    if dur <= 0.0:
        raise ValueError(f"Non-positive media duration ({dur}s) in {chunk_path.name}")
    return dur

MAX_WORD_GAP_SECONDS = 0.70
PUNCT_WORD_GAP_SECONDS = 0.25
MAX_SINGLE_WORD_SECONDS = 1.25
_SENTENCE_END_RE = re.compile(r"""[.?!…]["')\]]*$""")


def _clean_transcripts_for_json(items: list[dict]) -> list[dict]:
    return [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]


def _tighten_span_with_rms(
    audio_16k,
    start_s: float,
    end_s: float,
    max_dur: float,
    sr: int = 16000,
) -> tuple[float, float]:
    """Locates the active energy core inside a stretched Whisper boundary/solo word."""
    if audio_16k is None or _np is None or (end_s - start_s) <= max_dur:
        return start_s, end_s
    i0 = max(0, int(round(start_s * sr)))
    i1 = min(len(audio_16k), int(round(end_s * sr)))
    seg = audio_16k[i0:i1]
    win = int(0.02 * sr)
    if len(seg) < win * 2:
        return max(start_s, end_s - max_dur), end_s
    n_frames = len(seg) // win
    frames = seg[: n_frames * win].reshape(n_frames, win)
    rms = _np.sqrt(_np.mean(frames * frames, axis=1))
    p90 = float(_np.percentile(rms, 90))
    if p90 < 1e-4:
        return max(start_s, end_s - max_dur), end_s
    active = _np.where(rms >= p90 * 0.15)[0]
    if len(active) == 0:
        return max(start_s, end_s - max_dur), end_s
    a_start = start_s + int(active[0]) * 0.02
    a_end = start_s + (int(active[-1]) + 1) * 0.02
    if (a_end - a_start) > max_dur:
        a_start = max(a_start, a_end - max_dur)
    return max(start_s, a_start), min(end_s, max(a_end, a_start + 0.20))


def _extract_tight_cues(segments, audio_16k=None, include_words: bool = False):
    """
    Rebuilds tight cues from `segment.words`, splitting conversational turns on >0.70s pauses
    or >=0.25s post-punctuation pauses, and tightening stretched solo/boundary words via RMS.
    Returns `(start, end, text)` tuples by default, or `(start, end, text, words)` when `include_words=True`.
    """
    cues = []
    for segment in segments:
        words = getattr(segment, "words", None)
        if not words:
            text = segment.text.strip()
            if text:
                entry = (float(segment.start), float(segment.end), text)
                cues.append((*entry, []) if include_words else entry)
            continue

        groups: list[list] = []
        for w in words:
            if not w.word or not w.word.strip():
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
            text = "".join(w.word for w in grp).strip()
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

            g_start = max(0.0, g_start)
            if include_words:
                word_tuples = [
                    (min(g_end, max(g_start, float(w.start))), min(g_end, max(g_start, float(w.start), float(w.end))), w.word)
                    for w in grp
                ]
                cues.append((g_start, g_end, text, word_tuples))
            else:
                cues.append((g_start, g_end, text))

    return cues


def _transcribe_segments_safe(
    whisper_input,
    beam_size: int,
    whisper_prompt: str,
    chunk_name: str,
) -> list:
    """
    Runs Faster-Whisper with targeted fallbacks for faster-whisper's numpy
    word-alignment/VAD IndexError edge case on rare chunks.
    """
    attempts = [
        (
            "default",
            dict(
                beam_size=beam_size,
                vad_filter=True,
                vad_parameters=dict(WHISPER_VAD_PARAMETERS),
                word_timestamps=True,
                hallucination_silence_threshold=2.0,
            ),
        ),
        (
            "beam=1",
            dict(
                beam_size=1,
                vad_filter=True,
                vad_parameters=dict(WHISPER_VAD_PARAMETERS),
                word_timestamps=True,
                hallucination_silence_threshold=2.0,
            ),
        ),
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
    ]
    if beam_size == 1:
        attempts = [a for a in attempts if a[0] != "beam=1"]

    last_err: Exception | None = None
    for label, opts in attempts:
        try:
            segments_iter, _ = model.transcribe(
                whisper_input,
                temperature=[0.0, 0.2, 0.4],
                language="en",
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                initial_prompt=whisper_prompt,
                **opts,
            )
            return list(segments_iter)
        except IndexError as e:
            last_err = e
            print(
                f"[Whisper Fallback] {chunk_name} hit IndexError on {label} ({e}); trying next fallback..."
            )
    raise last_err  # type: ignore[misc]


def process_chunk(target_chunk: Path, is_reprocess: bool = False):
    """
    Transcribes a single closed MP4 chunk with word-aligned tight cues, probes zero-drift
    chunk audio metrics (reusing 16kHz PCM for speaker ID when enabled), records DVR/backlog
    mutes chronologically, visually separates filler cams from live muted housemates, identifies
    and optionally cuts enrolled actors, and performs a single-pass Ad + Actor + Filler/Mute
    trim into CHUNK_DIR (segments/).
    """
    stem = target_chunk.stem
    srt_path = CHUNK_DIR / f"{stem}.srt"
    json_path = CHUNK_DIR / f"{stem}.json"

    if target_chunk.stat().st_size == 0:
        raise ValueError(f"Chunk {target_chunk.name} is empty (0 bytes)")

    if model is None:
        raise RuntimeError(
            "Whisper model not loaded (SKIP_MODEL_LOAD=1); attach a model before calling process_chunk."
        )

    with state_lock:
        identify_speakers_enabled = bool(pipeline_flags.identify_speakers)
        active_cut_actors = tuple(pipeline_flags.cut_actors)
        active_keep_actors = tuple(pipeline_flags.keep_actors)
        keep_actor_gap = float(pipeline_flags.keep_actor_gap)
        keep_actor_solo = bool(pipeline_flags.keep_actor_solo)
        speaker_min_sim = float(pipeline_flags.speaker_min_sim)
        speaker_margin = float(pipeline_flags.speaker_margin)
        speaker_merge_gap = float(pipeline_flags.speaker_merge_gap)
        cut_overlap_enabled = bool(pipeline_flags.cut_overlap)
        overlap_min_sec = float(pipeline_flags.overlap_min_sec)
        overlap_gap = float(pipeline_flags.overlap_gap)
        overlap_threshold = float(pipeline_flags.overlap_threshold)
        overlap_min_solo = float(pipeline_flags.overlap_min_solo)
        overlap_max_chunk_ratio = float(pipeline_flags.overlap_max_chunk_ratio)
        active_beam_size = max(1, int(pipeline_flags.beam_size))

    total_dur = _validate_chunk_for_transcription(target_chunk)
    chunk_start_dt = parse_chunk_start_dt(target_chunk)
    chunk_end_dt = chunk_start_dt + timedelta(seconds=total_dur)
    prev_ended_active = _prev_chunk_ended_active(chunk_start_dt)
    prev_tail_speaker, prev_tail_speaker_slug = _prev_chunk_tail_speaker(chunk_start_dt)
    prev_active_slugs, prev_ended_with_kept, prev_session_centroids = _prev_chunk_scene_context(chunk_start_dt)
    tail_active_slugs: set[str] = set()
    tail_session_centroids: dict = {}
    tail_ended_with_kept = False

    audio_metrics = analyze_chunk_audio(
        target_chunk,
        noise_db=SILENCE_NOISE_DB,
        min_dur=MUTE_MULTI_MIN_GAP_SECONDS,
        return_pcm=True,
    )
    chunk_silences = audio_metrics["silences"]

    try:
        whisper_prompt = build_whisper_initial_prompt(speaker_identifier.voiceprints_dir)
        vram_guard = nvenc_lock if active_beam_size > 1 else nullcontext()
        with transcribe_lock, vram_guard:
            whisper_input = (
                audio_metrics["audio_16k"]
                if audio_metrics.get("audio_16k") is not None
                else str(target_chunk)
            )
            segments = _transcribe_segments_safe(
                whisper_input,
                beam_size=active_beam_size,
                whisper_prompt=whisper_prompt,
                chunk_name=target_chunk.name,
            )

        chunk_transcripts = []
        srt_lines = []
        last_text = ""
        last_end_s = -99.0
        repeat_count = 0
        idx = 1
        new_swears = 0
        new_drama = 0

        for seg_start, seg_end, text, cue_words in _extract_tight_cues(
            segments, audio_16k=audio_metrics.get("audio_16k"), include_words=True
        ):
            if len(text) < 2:
                continue
            norm_text = text.lower()
            if norm_text == last_text:
                repeat_count += 1
                is_short_turn = len(norm_text) <= 10 and (seg_start - last_end_s) >= 0.45
                if repeat_count >= (4 if is_short_turn else 2):
                    continue
            else:
                last_text = norm_text
                repeat_count = 0
            last_end_s = seg_end

            line_dt = chunk_start_dt + timedelta(seconds=seg_start)
            line_time_str = line_dt.strftime("%H:%M:%S")

            if SWEAR_REGEX.search(text):
                new_swears += 1
            if DRAMA_REGEX.search(text):
                new_drama += 1

            log_item = {
                "time": line_time_str,
                "start": round(seg_start, 2),
                "end": round(seg_end, 2),
                "chunk": target_chunk.name,
                "text": text,
                "type": "transcript",
                "_words": cue_words,
            }
            chunk_transcripts.append(log_item)
            srt_lines.append(
                f"{idx}\n{format_srt_time(seg_start)} --> {format_srt_time(seg_end)}\n{text}\n"
            )
            idx += 1

        # Record per-chunk mutes chronologically when live audio_monitor is not active (DVR / backlog)
        chunk_mute_items: list[dict] = []
        record_chunk_mutes = (
            not is_reprocess
            and (
                not pipeline_flags.live_audio_monitor_active
                or (bool(pipeline_flags.backlog_dir) and not backlog_ready_event.is_set())
            )
        )
        if record_chunk_mutes and chunk_silences:
            chunk_mute_total = round(sum(d for _, _, d in chunk_silences), 1)
            with state_lock:
                prev_history = list(recent_transcript_texts)
                for s_start, _, s_dur in chunk_silences:
                    prior_in_chunk = [
                        t["text"] for t in chunk_transcripts if float(t.get("start", 0.0)) <= s_start
                    ][-3:]
                    ctx_lines = prior_in_chunk or prev_history
                    ctx_str = " | Last transcribed: " + " ".join(ctx_lines) if ctx_lines else ""
                    mute_dt = chunk_start_dt + timedelta(seconds=s_start)
                    chunk_mute_items.append({
                        "time": mute_dt.strftime("%H:%M:%S"),
                        "duration_sec": round(s_dur, 1),
                        "text": f"[CENSOR MUTE] {s_dur:.1f}s silence in {target_chunk.name}{ctx_str}",
                        "type": "mute",
                    })
                stats["mute_count"] += len(chunk_mute_items)
                stats["mute_seconds"] = round(stats["mute_seconds"] + chunk_mute_total, 1)

        event_item = None
        ad_intervals: list[tuple[float, float, float]] = []
        actor_cut_intervals: list[tuple[float, float, float]] = []
        overlap_cut_intervals: list[tuple[float, float, float]] = []
        non_ad_transcripts = list(chunk_transcripts)
        skip_trim_steps = False
        tail_spk: tuple[str | None, str | None] = (None, None)

        def _effective_ad_spans() -> list[tuple[float, float, float]]:
            """Returns `ad_intervals`, or spans all transcript cues when a 3+-cue ad fallback matched."""
            if ad_intervals:
                return list(ad_intervals)
            starts = [float(t.get("start", 0.0)) for t in chunk_transcripts]
            ends = [float(t.get("end", 0.0)) for t in chunk_transcripts]
            if not starts or not ends:
                return [(0.0, round(total_dur, 3), round(total_dur, 3))]
            a = max(0.0, min(starts) - AD_PAD_SECONDS)
            b = min(total_dur, max(ends) + AD_PAD_SECONDS)
            if b <= a:
                return [(0.0, round(total_dur, 3), round(total_dur, 3))]
            return [(round(a, 3), round(b, 3), round(b - a, 3))]

        def _keep_or_trim_muted_chunk(
            reason_label: str,
            ad_cut_intervals: list[tuple[float, float, float]] | None = None,
            precomputed_filler: tuple[list[tuple[float, float, float]], bool] | None = None,
            extra_cut_intervals: list[tuple[float, float, float]] | None = None,
            overlap_cuts: list[tuple[float, float, float]] | None = None,
            tail_spk: tuple[str | None, str | None] = (None, None),
        ) -> bool:
            """
            Handles empty-transcript, low-RMS/hallucinated, ad+muted, overlap+muted, and cut-actor+muted
            chunks when filler templates exist. Routes pure actor-cut archives to ACTOR_TRIM_DIR
            (ACTOR_CUT) and preserves >= 4s live muted housemates when filler templates are active.
            Returns True if relocated/finished (caller should return), or False if live muted
            housemates were kept/trimmed and should commit in Step 5.
            """
            nonlocal chunk_transcripts, srt_lines, non_ad_transcripts, event_item, skip_trim_steps, new_swears, new_drama

            has_ads = bool(ad_cut_intervals)
            has_extra = bool(extra_cut_intervals)
            has_overlap = bool(overlap_cuts)
            pure_actor_cut = has_extra and not has_ads and not has_overlap
            pure_overlap_cut = has_overlap and not has_ads and not has_extra

            fallback_dir = (
                AD_TRIM_DIR
                if has_ads
                else (ACTOR_TRIM_DIR if pure_actor_cut else (TRIM_DIR if has_overlap else MUTE_DIR))
            )
            fallback_state = (
                "AD BREAK / CARD"
                if has_ads
                else (
                    "ACTOR_CUT"
                    if pure_actor_cut
                    else ("OVERLAP_CUT" if pure_overlap_cut else ("MUTE" if (pipeline_flags.no_mute or active_keep_actors) else "FISH_CAM"))
                )
            )
            keep_sidecars = has_ads or has_extra or has_overlap

            if pipeline_flags.no_mute or active_keep_actors:
                filler_intervals, has_templates = [], False
            elif precomputed_filler is not None:
                filler_intervals, has_templates = precomputed_filler
            else:
                filler_intervals, has_templates = detect_filler_cam_intervals(target_chunk, total_dur=total_dur)

            if not has_templates:
                archive_reason = (
                    f"{reason_label} (no kept actor)"
                    if (active_keep_actors and not has_ads and not pure_actor_cut and not has_overlap)
                    else reason_label
                )
                archive_relocated_chunk(
                    target_chunk=target_chunk,
                    target_dir=fallback_dir,
                    new_state=fallback_state,
                    reason=archive_reason,
                    transcripts=(chunk_transcripts if keep_sidecars else []),
                    srt_lines=(srt_lines if keep_sidecars else []),
                )
                if has_ads or pure_actor_cut or has_overlap:
                    return_label = "ad break" if has_ads else ("actor cut" if pure_actor_cut else "overlap cut")
                    _record_state_event(
                        "LIVE_HOUSE",
                        f"[FEED STATE] Returned to LIVE_HOUSE after {return_label} ({target_chunk.name})",
                    )
                _update_prev_chunk_tail(
                    chunk_end_dt,
                    False,
                    last_speaker=tail_spk[0],
                    last_speaker_slug=tail_spk[1],
                    ended_with_kept=False,
                )
                return True

            cut_spans: list[tuple[float, float, float]] = list(filler_intervals)
            if ad_cut_intervals:
                cut_spans.extend(ad_cut_intervals)
            if extra_cut_intervals:
                cut_spans.extend(extra_cut_intervals)
            if overlap_cuts:
                cut_spans.extend(overlap_cuts)

            # Require each kept span >= 4s on ad/actor/overlap+muted chunks so brief slivers don't leak through
            min_seg_dur = MIN_KEPT_MUTED_HOUSE_SECONDS if (has_ads or has_extra or has_overlap) else MIN_KEPT_AUDIO_SECONDS
            kept_segments = [
                (a, b) for (a, b) in compute_kept_segments(cut_spans, total_dur)
                if (b - a) >= min_seg_dur
            ]
            kept_total = sum(b - a for a, b in kept_segments)

            # Whole chunk is filler cam / ad / cut-actor / overlap (or only a <4s sliver left) -> relocate untouched
            if kept_total < MIN_KEPT_MUTED_HOUSE_SECONDS:
                filler_dur = round(sum(d for _, _, d in filler_intervals), 1)
                if (has_ads or has_extra or has_overlap) and filler_intervals:
                    full_reason = f"{reason_label} + {filler_dur:.1f}s filler cam"
                elif has_ads or has_extra or has_overlap:
                    full_reason = reason_label
                else:
                    full_reason = f"filler cam ({filler_dur:.1f}s) / {reason_label}"

                archive_relocated_chunk(
                    target_chunk=target_chunk,
                    target_dir=fallback_dir,
                    new_state=fallback_state,
                    reason=full_reason,
                    transcripts=(chunk_transcripts if keep_sidecars else []),
                    srt_lines=(srt_lines if keep_sidecars else []),
                )
                if has_ads or pure_actor_cut or has_overlap:
                    return_label = "ad break" if has_ads else ("actor cut" if pure_actor_cut else "overlap cut")
                    _record_state_event(
                        "LIVE_HOUSE",
                        f"[FEED STATE] Returned to LIVE_HOUSE after {return_label} ({target_chunk.name})",
                    )
                _update_prev_chunk_tail(
                    chunk_end_dt,
                    False,
                    last_speaker=tail_spk[0],
                    last_speaker_slug=tail_spk[1],
                )
                return True

            # Trim out ads, cut-actors, overlaps, and/or filler cam, preserving >=4s live muted housemates in segments/
            if cut_spans:
                ad_dur = round(sum(d for _, _, d in ad_cut_intervals), 1) if ad_cut_intervals else 0.0
                extra_dur = round(sum(d for _, _, d in extra_cut_intervals), 1) if extra_cut_intervals else 0.0
                overlap_dur = round(sum(d for _, _, d in overlap_cuts), 1) if overlap_cuts else 0.0
                filler_dur = round(sum(d for _, _, d in filler_intervals), 1)
                dest_dir = AD_TRIM_DIR if has_ads else (ACTOR_TRIM_DIR if pure_actor_cut else TRIM_DIR)
                dest_dir.mkdir(parents=True, exist_ok=True)
                archive_mp4 = dest_dir / target_chunk.name
                trimmed_tmp = target_chunk.with_name(f"{target_chunk.stem}.trimmed.mp4")

                trimmed_ok = build_trimmed_sound_clip(target_chunk, trimmed_tmp, kept_segments)
                if target_chunk.exists():
                    target_chunk.replace(archive_mp4)
                if trimmed_ok and trimmed_tmp.exists():
                    trimmed_tmp.replace(target_chunk)
                    (dest_dir / f"{stem}.json").write_text(
                        json.dumps({
                            "chunk": target_chunk.name,
                            "total_duration": round(total_dur, 3),
                            "ad_intervals": ad_cut_intervals or [],
                            "actor_cut_intervals": extra_cut_intervals or [],
                            "overlap_cut_intervals": overlap_cuts or [],
                            "silences": chunk_silences,
                            "filler_intervals": filler_intervals,
                            "kept_segments": kept_segments,
                            "original_transcripts": _clean_transcripts_for_json(chunk_transcripts),
                        }, indent=2),
                        encoding="utf-8",
                    )
                    (dest_dir / f"{stem}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

                    parts_desc = []
                    tag_parts = []
                    if ad_dur > 0:
                        parts_desc.append(f"{ad_dur:.1f}s ad")
                        tag_parts.append("AD")
                    if extra_dur > 0:
                        parts_desc.append(f"{extra_dur:.1f}s cut-actor")
                        tag_parts.append("ACTOR")
                    if overlap_dur > 0:
                        parts_desc.append(f"{overlap_dur:.1f}s overlap")
                        tag_parts.append("OVERLAP")
                    if filler_dur > 0:
                        parts_desc.append(f"{filler_dur:.1f}s filler cam")
                        tag_parts.append("FILLER")
                    tag = "+".join(tag_parts) + " TRIM"
                    event_item = _record_state_event(
                        "LIVE_HOUSE",
                        f"[{tag}] Removed {' + '.join(parts_desc)} from muted {target_chunk.name}; kept {kept_total:.1f}s live housemates",
                        count_cam_event=True,
                    )
                    print(f"[Processor] {event_item['text']}")
                else:
                    trimmed_tmp.unlink(missing_ok=True)
                    if has_ads or has_extra or has_overlap:
                        # Don't leave untrimmed ad, overlap, or cut-actor footage in segments/ if NVENC trim failed
                        srt_path.unlink(missing_ok=True)
                        json_path.unlink(missing_ok=True)
                        (dest_dir / f"{stem}.json").write_text(
                            json.dumps({
                                "chunk": target_chunk.name,
                                "total_duration": round(total_dur, 3),
                                "ad_intervals": ad_cut_intervals or [],
                                "actor_cut_intervals": extra_cut_intervals or [],
                                "overlap_cut_intervals": overlap_cuts or [],
                                "silences": chunk_silences,
                                "filler_intervals": filler_intervals,
                                "transcripts": _clean_transcripts_for_json(chunk_transcripts),
                            }, indent=2),
                            encoding="utf-8",
                        )
                        (dest_dir / f"{stem}.srt").write_text("\n".join(srt_lines), encoding="utf-8")
                        with state_lock:
                            processed_chunks.add(target_chunk.name)
                            chunk_retries.pop(target_chunk.name, None)
                        return_label = "ad archive" if has_ads else ("actor-cut archive" if pure_actor_cut else "overlap archive")
                        _record_state_event(
                            "LIVE_HOUSE",
                            f"[FEED STATE] Returned to LIVE_HOUSE after {return_label} ({target_chunk.name})",
                        )
                        _update_prev_chunk_tail(
                            chunk_end_dt,
                            False,
                            last_speaker=tail_spk[0],
                            last_speaker_slug=tail_spk[1],
                        )
                        return True
                    archive_mp4.replace(target_chunk)  # Keep original rather than losing live housemates
                    kept_total = total_dur
            else:
                event_item = _record_state_event(
                    "LIVE_HOUSE",
                    f"[PROD MUTE] Kept live muted housemate chunk {target_chunk.name} ({reason_label})",
                )
                print(f"[Processor] {event_item['text']}")

            chunk_transcripts, srt_lines = _make_prod_mute_placeholder(
                target_chunk.name, chunk_start_dt, kept_total
            )
            non_ad_transcripts = list(chunk_transcripts)
            new_swears = 0
            new_drama = 0
            skip_trim_steps = True
            return False

        # 1. Empty transcript / no audio -> check untranscribed loud ads before mute/filler routing
        if not chunk_transcripts:
            if audio_metrics.get("active_sec", 0) >= UNTRANSCRIBED_AD_MIN_ACTIVE_SEC:
                extra_ad_intervals, extra_ad_cues = detect_untranscribed_ad_gaps(
                    target_chunk,
                    [],
                    [],
                    chunk_silences,
                    audio_metrics,
                    total_dur=total_dur,
                )
            else:
                extra_ad_intervals, extra_ad_cues = [], []
            audio_metrics["audio_16k"] = None
            if extra_ad_intervals:
                ad_intervals = expand_ad_intervals_over_black_frames(
                    target_chunk,
                    extra_ad_intervals,
                    [],
                    total_dur=total_dur,
                    ad_transcripts=extra_ad_cues,
                )
                ad_dur = round(sum(d for _, _, d in ad_intervals), 1)
                if _keep_or_trim_muted_chunk(
                    f"untranscribed ad ({ad_dur:.1f}s) + empty/mute remainder",
                    ad_cut_intervals=ad_intervals,
                ):
                    return
            elif _keep_or_trim_muted_chunk("empty transcript / no audio"):
                return

        if not skip_trim_steps:
            ad_intervals, ad_indices = find_ad_intervals(chunk_transcripts, total_dur=total_dur)
            orig_ad_cues = [chunk_transcripts[i] for i in sorted(ad_indices)]
            ad_transcripts = list(orig_ad_cues)
            non_ad_transcripts = [
                item for i, item in enumerate(chunk_transcripts)
                if i not in ad_indices and str(item.get("text", "")).strip()
            ]
            extra_ad_intervals, extra_ad_cues = detect_untranscribed_ad_gaps(
                target_chunk,
                chunk_transcripts,
                ad_intervals,
                chunk_silences,
                audio_metrics,
                total_dur=total_dur,
            )
            if extra_ad_intervals:
                ad_transcripts = list(ad_transcripts) + extra_ad_cues
                merged_ads: list[tuple[float, float, float]] = []
                for s, e, _ in sorted(ad_intervals + extra_ad_intervals, key=lambda x: x[0]):
                    if merged_ads and s <= merged_ads[-1][1]:
                        ps, pe, _ = merged_ads[-1]
                        ne = max(pe, e)
                        merged_ads[-1] = (round(ps, 3), round(ne, 3), round(ne - ps, 3))
                    else:
                        merged_ads.append((round(s, 3), round(e, 3), round(e - s, 3)))
                ad_intervals = merged_ads
            if ad_intervals:
                ad_intervals = expand_ad_intervals_over_black_frames(
                    target_chunk,
                    ad_intervals,
                    non_ad_transcripts,
                    total_dur=total_dur,
                    ad_transcripts=ad_transcripts,
                )

            # 2. Ad with no non-ad speech -> visually separate filler cam vs live muted housemates
            if is_ad_transcript(chunk_transcripts, ad_indices=ad_indices):
                audio_metrics["audio_16k"] = None
                eff_ads = _effective_ad_spans()
                if not ad_intervals:
                    eff_ads = expand_ad_intervals_over_black_frames(
                        target_chunk,
                        eff_ads,
                        non_ad_transcripts,
                        total_dur=total_dur,
                        ad_transcripts=chunk_transcripts,
                    )
                ad_intervals = eff_ads
                ad_dur = round(sum(d for _, _, d in eff_ads), 1)
                reason = (
                    f"ad + empty/mute remainder ({ad_dur:.1f}s ad, no non-ad lines)"
                    if ad_indices
                    else f"full ad/promo ({ad_dur:.1f}s)"
                )
                if _keep_or_trim_muted_chunk(reason, ad_cut_intervals=eff_ads):
                    return

            # 3. Low-RMS / hallucination check (skip if Step 2 already kept muted housemates)
            if not skip_trim_steps:
                check_transcripts = non_ad_transcripts if ad_intervals else chunk_transcripts
                is_dead_hallucination, dead_reason = is_dead_or_hallucinated_chunk(check_transcripts, audio_metrics)
                if is_dead_hallucination:
                    audio_metrics["audio_16k"] = None
                    if ad_intervals:
                        if _keep_or_trim_muted_chunk(f"ad + {dead_reason}", ad_cut_intervals=ad_intervals):
                            return
                    elif _keep_or_trim_muted_chunk(dead_reason):
                        return

        # 4. Speaker ID + Overlap detection + single-pass combined Ad + Actor + Overlap + Filler-Cam/Mute trim
        if not skip_trim_steps:
            step4_audio_16k = audio_metrics.get("audio_16k")
            if identify_speakers_enabled and non_ad_transcripts:
                try:
                    if step4_audio_16k is not None:
                        non_ad_transcripts = speaker_identifier.identify_cues(
                            step4_audio_16k,
                            non_ad_transcripts,
                            min_sim=speaker_min_sim,
                            margin=speaker_margin,
                            prev_tail_speaker=prev_tail_speaker,
                            prev_tail_slug=prev_tail_speaker_slug,
                            prev_active_slugs=prev_active_slugs,
                            prev_session_centroids=prev_session_centroids,
                            out_session_centroids=tail_session_centroids,
                        )
                except Exception as e:
                    print(f"[Speaker ID Warning] {target_chunk.name}: {e}")

                # Reconcile chunk_transcripts if Pass 1b split any multi-speaker merged cues
                chunk_transcripts = sorted(
                    orig_ad_cues + non_ad_transcripts,
                    key=lambda c: (float(c.get("start", 0.0)), float(c.get("end", 0.0)))
                )
                for item in chunk_transcripts:
                    item.pop("_words", None)

                # Rebuild SRT lines with [Speaker] prefixes while keeping item["text"] clean
                srt_lines = [
                    f"{i}\n{format_srt_time(float(item.get('start', 0.0)))} --> "
                    f"{format_srt_time(float(item.get('end', 0.0)))}\n"
                    f"{format_speaker_srt_text(item)}\n"
                    for i, item in enumerate(chunk_transcripts, start=1)
                ]

                # Track tail speaker for cross-chunk continuity if the last cue reaches near chunk end
                last_cue = non_ad_transcripts[-1]
                last_spk = last_cue.get("speaker")
                last_slug = last_cue.get("speaker_slug")
                last_end = float(last_cue.get("end", 0.0))
                if last_spk and last_slug and (total_dur - last_end) <= max(speaker_merge_gap, 5.0):
                    trailing_ad = any(a_start >= (last_end - 0.1) for a_start, _, _ in ad_intervals)
                    trailing_silence = any(
                        s_end >= (total_dur - 1.0) and s_start >= (last_end - 0.1)
                        for s_start, s_end, _ in chunk_silences
                    )
                    if not trailing_ad and not trailing_silence:
                        tail_spk = (str(last_spk), str(last_slug))

                tail_active_slugs = {
                    str(c["speaker_slug"])
                    for c in non_ad_transcripts
                    if c.get("speaker_slug") and float(c.get("end", 0.0)) >= (total_dur - 20.0)
                }

                raw_actor_cuts: list[tuple[float, float, float]] = []
                if active_keep_actors:
                    keep_actor_slugs = {slugify_actor(a) for a in active_keep_actors}
                    keep_cuts, _ = find_keep_actor_cut_intervals(
                        non_ad_transcripts,
                        keep_actor_slugs,
                        total_dur=total_dur,
                        bridge_gap_sec=keep_actor_gap,
                        solo_only=keep_actor_solo,
                        prev_ended_with_kept=prev_ended_with_kept,
                    )
                    raw_actor_cuts.extend(keep_cuts)
                    last_kept_end = max(
                        (float(c.get("end", 0.0)) for c in non_ad_transcripts if c.get("speaker_slug") in keep_actor_slugs),
                        default=-1.0,
                    )
                    kept_trailing_ad = last_kept_end >= 0 and any(
                        a_start >= (last_kept_end - 0.1) for a_start, _, _ in ad_intervals
                    )
                    kept_trailing_silence = last_kept_end >= 0 and any(
                        s_end >= (total_dur - 1.0) and s_start >= (last_kept_end - 0.1)
                        for s_start, s_end, _ in chunk_silences
                    )
                    tail_ended_with_kept = (
                        last_kept_end >= 0
                        and (total_dur - last_kept_end) <= keep_actor_gap
                        and not kept_trailing_ad
                        and not kept_trailing_silence
                    )

                if active_cut_actors:
                    cut_actor_slugs = {slugify_actor(a) for a in active_cut_actors}
                    cut_spans, _ = find_cut_actor_intervals(
                        non_ad_transcripts,
                        cut_actor_slugs,
                        total_dur=total_dur,
                        merge_gap_sec=speaker_merge_gap,
                    )
                    raw_actor_cuts.extend(cut_spans)

                if raw_actor_cuts:
                    merged_actor_cuts: list[tuple[float, float, float]] = []
                    for s, e, _ in sorted(raw_actor_cuts, key=lambda x: x[0]):
                        if merged_actor_cuts and s <= merged_actor_cuts[-1][1]:
                            ps, pe, _ = merged_actor_cuts[-1]
                            ne = max(pe, e)
                            merged_actor_cuts[-1] = (round(ps, 3), round(ne, 3), round(ne - ps, 3))
                        else:
                            merged_actor_cuts.append((round(s, 3), round(e, 3), round(e - s, 3)))
                    actor_cut_intervals = merged_actor_cuts
            else:
                # Strip _words when identify_speakers_enabled is False
                for item in chunk_transcripts:
                    item.pop("_words", None)

            if cut_overlap_enabled and step4_audio_16k is not None:
                try:
                    overlap_cut_intervals = overlap_detector.detect_overlaps(
                        step4_audio_16k,
                        total_dur=total_dur,
                        prob_threshold=overlap_threshold,
                        min_overlap_sec=overlap_min_sec,
                        merge_gap_sec=overlap_gap,
                        cues=non_ad_transcripts,
                        min_solo_sec=overlap_min_solo,
                        max_chunk_ratio=overlap_max_chunk_ratio,
                    )
                except Exception as e:
                    print(f"[Overlap Warning] {target_chunk.name}: {e}")
            audio_metrics["audio_16k"] = None
            step4_audio_16k = None

            # Fast path: whole chunk covered by cut-actor (no ads, no surviving >= 2s segment) -> lossless archive, skip NVENC
            if actor_cut_intervals and not ad_intervals:
                actor_kept = [
                    (a, b) for (a, b) in compute_kept_segments(actor_cut_intervals, total_dur)
                    if (b - a) >= MIN_KEPT_AUDIO_SECONDS
                ]
                if not actor_kept:
                    actor_dur = round(sum(d for _, _, d in actor_cut_intervals), 1)
                    archive_relocated_chunk(
                        target_chunk=target_chunk,
                        target_dir=ACTOR_TRIM_DIR,
                        new_state="ACTOR_CUT",
                        reason=f"whole-chunk cut-actor ({actor_dur:.1f}s)",
                        transcripts=chunk_transcripts,
                        srt_lines=srt_lines,
                    )
                    _record_state_event(
                        "LIVE_HOUSE",
                        f"[FEED STATE] Returned to LIVE_HOUSE after actor cut ({target_chunk.name})",
                    )
                    _update_prev_chunk_tail(
                        chunk_end_dt,
                        False,
                        last_speaker=tail_spk[0],
                        last_speaker_slug=tail_spk[1],
                        active_slugs=tail_active_slugs,
                        ended_with_kept=False,
                        session_centroids=tail_session_centroids,
                    )
                    return

            # Fast path: whole chunk covered by overlap (no ads/actors, no surviving >= 2s segment) -> lossless archive
            if overlap_cut_intervals and not ad_intervals and not actor_cut_intervals:
                overlap_kept = [
                    (a, b) for (a, b) in compute_kept_segments(overlap_cut_intervals, total_dur)
                    if (b - a) >= MIN_KEPT_AUDIO_SECONDS
                ]
                if not overlap_kept:
                    overlap_dur = round(sum(d for _, _, d in overlap_cut_intervals), 1)
                    archive_relocated_chunk(
                        target_chunk=target_chunk,
                        target_dir=TRIM_DIR,
                        new_state="OVERLAP_CUT",
                        reason=f"whole-chunk overlap ({overlap_dur:.1f}s)",
                        transcripts=chunk_transcripts,
                        srt_lines=srt_lines,
                    )
                    _record_state_event(
                        "LIVE_HOUSE",
                        f"[FEED STATE] Returned to LIVE_HOUSE after overlap cut ({target_chunk.name})",
                    )
                    _update_prev_chunk_tail(
                        chunk_end_dt,
                        False,
                        last_speaker=tail_spk[0],
                        last_speaker_slug=tail_spk[1],
                        active_slugs=tail_active_slugs,
                        ended_with_kept=False,
                        session_centroids=tail_session_centroids,
                    )
                    return

            cut_intervals: list[tuple[float, float, float]] = []
            if ad_intervals:
                cut_intervals.extend(ad_intervals)
            if actor_cut_intervals:
                cut_intervals.extend(actor_cut_intervals)
            if overlap_cut_intervals:
                cut_intervals.extend(overlap_cut_intervals)

            should_trim_mute = False
            trim_reason = ""
            filler_cuts: list[tuple[float, float, float]] = []
            precomputed_filler: tuple[list[tuple[float, float, float]], bool] | None = None

            if pipeline_flags.no_mute:
                mute_parts: list[str] = []
                no_mute_silences = [
                    s for s in (audio_metrics.get("all_silences") or chunk_silences)
                    if s[2] >= NO_MUTE_MIN_SILENCE_SECONDS
                ]
                if no_mute_silences:
                    should_trim_mute = True
                    mute_parts.append(f"no-mute ({sum(d for _, _, d in no_mute_silences):.1f}s silence)")
                    cut_intervals.extend(no_mute_silences)
                filler_intervals, has_templates = detect_filler_cam_intervals(target_chunk, total_dur=total_dur)
                precomputed_filler = (filler_intervals, has_templates)
                if has_templates and filler_intervals:
                    filler_cuts = _filter_filler_cuts_for_silences(
                        filler_intervals,
                        no_mute_silences,
                        non_ad_transcripts,
                        require_silence=False,
                    )
                    if filler_cuts:
                        should_trim_mute = True
                        filler_dur = sum(d for _, _, d in filler_cuts)
                        mute_parts.append(f"filler cam {filler_dur:.1f}s")
                        cut_intervals.extend(filler_cuts)
                trim_reason = " + ".join(mute_parts)
            elif chunk_silences:
                filler_intervals, has_templates = detect_filler_cam_intervals(target_chunk, total_dur=total_dur)
                precomputed_filler = (filler_intervals, has_templates)
                if has_templates:
                    filler_cuts = _filter_filler_cuts_for_silences(
                        filler_intervals, chunk_silences, non_ad_transcripts
                    )
                    if filler_cuts:
                        should_trim_mute = True
                        filler_dur = sum(d for _, _, d in filler_cuts)
                        trim_reason = f"filler cam {filler_dur:.1f}s"
                        cut_intervals.extend(filler_cuts)
                else:
                    should_trim_mute, trim_reason = should_trim_mute_intervals(chunk_silences)
                    if should_trim_mute:
                        cut_intervals.extend(
                            shrink_mute_cuts_for_reactions(
                                chunk_silences,
                                total_dur,
                                prev_ended_active=prev_ended_active,
                            )
                        )

            if cut_intervals:
                kept_segments = [
                    (a, b) for (a, b) in compute_kept_segments(cut_intervals, total_dur)
                    if (b - a) >= MIN_KEPT_AUDIO_SECONDS
                ]
                remapped_transcripts, remapped_srt_lines = (
                    remap_transcripts_to_kept_segments(
                        non_ad_transcripts, kept_segments, chunk_start_dt, total_dur=total_dur
                    )
                    if kept_segments and non_ad_transcripts
                    else ([], [])
                )

                # Cutting ads/actors/overlap/filler left zero surviving speech -> preserve >=4s live muted housemates or archive losslessly
                if not remapped_transcripts and (ad_intervals or filler_cuts or actor_cut_intervals or overlap_cut_intervals):
                    # Pure actor/overlap cut on an active (non-muted) chunk: archive directly instead of keeping ambient pause as [PRODUCTION MUTE]
                    if (actor_cut_intervals or overlap_cut_intervals) and not ad_intervals and not filler_cuts and not chunk_silences:
                        pure_actor = bool(actor_cut_intervals) and not overlap_cut_intervals
                        dest_archive = ACTOR_TRIM_DIR if pure_actor else TRIM_DIR
                        state_name = "ACTOR_CUT" if pure_actor else "OVERLAP_CUT"
                        cut_desc: list[str] = []
                        if actor_cut_intervals:
                            cut_desc.append(f"cut-actor ({sum(d for _, _, d in actor_cut_intervals):.1f}s)")
                        if overlap_cut_intervals:
                            cut_desc.append(f"overlap ({sum(d for _, _, d in overlap_cut_intervals):.1f}s)")
                        archive_relocated_chunk(
                            target_chunk=target_chunk,
                            target_dir=dest_archive,
                            new_state=state_name,
                            reason=f"{' + '.join(cut_desc)} removed all speech",
                            transcripts=_clean_transcripts_for_json(chunk_transcripts),
                            srt_lines=srt_lines,
                        )
                        _record_state_event(
                            "LIVE_HOUSE",
                            f"[FEED STATE] Returned to LIVE_HOUSE after {'actor cut' if pure_actor else 'overlap cut'} ({target_chunk.name})",
                        )
                        _update_prev_chunk_tail(
                            chunk_end_dt,
                            False,
                            last_speaker=tail_spk[0],
                            last_speaker_slug=tail_spk[1],
                            active_slugs=tail_active_slugs,
                            ended_with_kept=False,
                            session_centroids=tail_session_centroids,
                        )
                        return
                    reason_parts: list[str] = []
                    if ad_intervals:
                        reason_parts.append(f"{sum(d for _, _, d in ad_intervals):.1f}s ad")
                    if actor_cut_intervals:
                        reason_parts.append(f"{sum(d for _, _, d in actor_cut_intervals):.1f}s cut-actor")
                    if overlap_cut_intervals:
                        reason_parts.append(f"{sum(d for _, _, d in overlap_cut_intervals):.1f}s overlap")
                    if filler_cuts:
                        reason_parts.append(trim_reason)
                    fallback_reason = f"{' + '.join(reason_parts)} (no surviving speech lines)"
                    if _keep_or_trim_muted_chunk(
                        fallback_reason,
                        ad_cut_intervals=(ad_intervals or None),
                        precomputed_filler=precomputed_filler,
                        extra_cut_intervals=(actor_cut_intervals or None),
                        overlap_cuts=(overlap_cut_intervals or None),
                        tail_spk=tail_spk,
                    ):
                        return
                else:
                    has_ad = bool(ad_intervals)
                    has_actor = bool(actor_cut_intervals)
                    has_overlap = bool(overlap_cut_intervals)
                    has_mute = bool(should_trim_mute)

                    ad_only = has_ad and not has_mute and not has_actor and not has_overlap
                    actor_only = has_actor and not has_ad and not has_mute and not has_overlap
                    dest_dir = AD_TRIM_DIR if ad_only else (ACTOR_TRIM_DIR if actor_only else TRIM_DIR)
                    state_label = (
                        "AD BREAK / CARD"
                        if ad_only
                        else (
                            "ACTOR_CUT"
                            if actor_only
                            else ("FISH_CAM" if filler_cuts else ("MUTE" if has_mute else ("OVERLAP_CUT" if has_overlap else "ACTOR_CUT")))
                        )
                    )

                    detail_parts: list[str] = []
                    if has_ad:
                        detail_parts.append(f"{sum(d for _, _, d in ad_intervals):.1f}s ad")
                    if has_actor:
                        detail_parts.append(f"{sum(d for _, _, d in actor_cut_intervals):.1f}s cut-actor")
                    if has_overlap:
                        detail_parts.append(f"{sum(d for _, _, d in overlap_cut_intervals):.1f}s overlap")
                    if has_mute:
                        detail_parts.append(trim_reason)
                    detail = " + ".join(detail_parts)

                    _record_state_event(
                        state_label,
                        f"[FEED STATE] Switched to {state_label} ({detail} in {target_chunk.name})",
                        count_cam_event=True,
                    )

                    dest_dir.mkdir(parents=True, exist_ok=True)
                    archive_mp4 = dest_dir / target_chunk.name
                    trimmed_tmp = target_chunk.with_name(f"{target_chunk.stem}.trimmed.mp4")

                    trimmed_ok = (
                        build_trimmed_sound_clip(target_chunk, trimmed_tmp, kept_segments)
                        if (kept_segments and remapped_transcripts and target_chunk.exists())
                        else False
                    )

                    if target_chunk.exists():
                        target_chunk.replace(archive_mp4)
                    if trimmed_ok and remapped_transcripts and trimmed_tmp.exists():
                        trimmed_tmp.replace(target_chunk)
                    else:
                        trimmed_tmp.unlink(missing_ok=True)
                        srt_path.unlink(missing_ok=True)
                        json_path.unlink(missing_ok=True)
                        (dest_dir / f"{stem}.json").write_text(
                            json.dumps({
                                "chunk": target_chunk.name,
                                "total_duration": round(total_dur, 3),
                                "ad_intervals": ad_intervals,
                                "actor_cut_intervals": actor_cut_intervals,
                                "overlap_cut_intervals": overlap_cut_intervals,
                                "silences": chunk_silences if should_trim_mute else [],
                                "filler_intervals": filler_cuts,
                                "transcripts": _clean_transcripts_for_json(chunk_transcripts) if (has_actor or has_overlap) else [],
                            }, indent=2),
                            encoding="utf-8",
                        )
                        (dest_dir / f"{stem}.srt").write_text(
                            "\n".join(srt_lines) if (has_actor or has_overlap) else "",
                            encoding="utf-8",
                        )
                        with state_lock:
                            processed_chunks.add(target_chunk.name)
                            chunk_retries.pop(target_chunk.name, None)
                        _record_state_event(
                            "LIVE_HOUSE",
                            f"[FEED STATE] Returned to LIVE_HOUSE after full trim archive ({target_chunk.name})",
                        )
                        _update_prev_chunk_tail(
                            chunk_end_dt,
                            False,
                            last_speaker=tail_spk[0],
                            last_speaker_slug=tail_spk[1],
                        )
                        return

                    (dest_dir / f"{stem}.json").write_text(
                        json.dumps({
                            "chunk": target_chunk.name,
                            "total_duration": round(total_dur, 3),
                            "ad_intervals": ad_intervals,
                            "actor_cut_intervals": actor_cut_intervals,
                            "overlap_cut_intervals": overlap_cut_intervals,
                            "silences": chunk_silences if should_trim_mute else [],
                            "filler_intervals": filler_cuts,
                            "kept_segments": kept_segments,
                            "original_transcripts": _clean_transcripts_for_json(chunk_transcripts),
                        }, indent=2),
                        encoding="utf-8",
                    )
                    (dest_dir / f"{stem}.srt").write_text("\n".join(srt_lines), encoding="utf-8")

                    chunk_transcripts = remapped_transcripts
                    srt_lines = remapped_srt_lines
                    new_swears = sum(1 for item in chunk_transcripts if SWEAR_REGEX.search(item.get("text", "")))
                    new_drama = sum(1 for item in chunk_transcripts if DRAMA_REGEX.search(item.get("text", "")))

                    tag_parts: list[str] = []
                    if has_mute:
                        tag_parts.append("FILLER" if filler_cuts else "MUTE")
                    if has_ad:
                        tag_parts.append("AD")
                    if has_actor:
                        tag_parts.append("ACTOR")
                    if has_overlap:
                        tag_parts.append("OVERLAP")
                    tag = "+".join(tag_parts) + " TRIM"

                    event_item = _record_state_event(
                        "LIVE_HOUSE",
                        f"[{tag}] Archived full {target_chunk.name} to {dest_dir.name}/ ({detail}); kept {len(kept_segments)} part(s)",
                    )
                    print(f"[Processor] {event_item['text']}")

        # 5. Commit final (or trimmed) chunk sidecars in CHUNK_DIR (segments/)
        with state_lock:
            if stats["active_state"] in ("FISH_CAM", "AD BREAK / CARD", "MUTE", "ACTOR_CUT", "OVERLAP_CUT"):
                stats["active_state"] = "LIVE_HOUSE"
            stats["swear_count"] += new_swears
            stats["drama_count"] += new_drama
            for t in chunk_transcripts[-3:]:
                txt = str(t.get("text", "")).strip()
                if txt:
                    recent_transcript_texts.append(txt)
            stats_snapshot = dict(stats)

        srt_temp = CHUNK_DIR / f"{stem}.srt.tmp"
        srt_temp.write_text("\n".join(srt_lines), encoding="utf-8")
        srt_temp.replace(srt_path)

        chunk_metadata: dict = {
            "chunk": target_chunk.name,
            "stats": stats_snapshot,
            "transcripts": _clean_transcripts_for_json(chunk_transcripts),
        }
        if event_item:
            chunk_metadata["new_event"] = event_item
        if chunk_mute_items:
            chunk_metadata["new_mutes"] = chunk_mute_items
            chunk_metadata["new_mute"] = chunk_mute_items[-1]

        json_temp = CHUNK_DIR / f"{stem}.json.tmp"
        json_temp.write_text(json.dumps(chunk_metadata, indent=2), encoding="utf-8")
        json_temp.replace(json_path)

        with state_lock:
            processed_chunks.add(target_chunk.name)
            chunk_retries.pop(target_chunk.name, None)

        rms_sec_db = audio_metrics.get("rms_sec_db", [])
        ended_in_silence = any(s_end >= (total_dur - 1.0) for _, s_end, _ in chunk_silences)
        ended_in_ad = any(a_end >= (total_dur - 1.0) for _, a_end, _ in ad_intervals)
        ended_in_actor_cut = any(c_end >= (total_dur - 1.0) for _, c_end, _ in actor_cut_intervals)
        ended_in_overlap = any(o_end >= (total_dur - 1.0) for _, o_end, _ in overlap_cut_intervals)
        tail_has_audio = bool(rms_sec_db) and any(db > SILENCE_NOISE_DB for db in rms_sec_db[-2:])
        ended_active = (
            bool(non_ad_transcripts)
            and tail_has_audio
            and not ended_in_silence
            and not ended_in_ad
            and not ended_in_actor_cut
            and not ended_in_overlap
        )
        _update_prev_chunk_tail(
            chunk_end_dt,
            ended_active,
            last_speaker=tail_spk[0],
            last_speaker_slug=tail_spk[1],
            active_slugs=tail_active_slugs,
            ended_with_kept=tail_ended_with_kept,
            session_centroids=tail_session_centroids,
        )

        enqueue_burn(target_chunk, srt_path)
    finally:
        audio_metrics["audio_16k"] = None


def load_existing_index():
    """Fast startup pass: indexes existing .json/.srt sidecars, archived counts, and merged-batch state."""
    print("[Startup] Indexing existing segment sidecars...")
    ensure_runtime_dirs()

    existing_keys: set[tuple] = set()
    chunks = sorted([f for f in CHUNK_DIR.glob("chunk_*.mp4") if CHUNK_NAME_REGEX.match(f.name)])
    loaded_mute_count = 0
    loaded_mute_seconds = 0.0
    latest_stats_mutes: tuple[int, float] | None = None

    def _accumulate_mute_item(m_item: dict) -> None:
        nonlocal loaded_mute_count, loaded_mute_seconds
        loaded_mute_count += 1
        dur_val = m_item.get("duration_sec")
        if isinstance(dur_val, (int, float)):
            loaded_mute_seconds += float(dur_val)
            return
        m_dur = re.search(r"([0-9]+(?:\.[0-9]+)?)s\s+silence", str(m_item.get("text", "")))
        if m_dur:
            loaded_mute_seconds += float(m_dur.group(1))

    for target_chunk in chunks:
        stem = target_chunk.stem
        json_path = CHUNK_DIR / f"{stem}.json"
        srt_path = CHUNK_DIR / f"{stem}.srt"

        if not json_path.exists() or not srt_path.exists() or json_path.stat().st_size == 0:
            continue

        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            loaded = data.get("transcripts", [])
            with state_lock:
                for t in loaded:
                    chunk_name = t.get("chunk") or target_chunk.name
                    text = str(t.get("text", "")).strip()
                    key = (chunk_name, t.get("start"), text)
                    if key not in existing_keys:
                        existing_keys.add(key)
                        if text:
                            recent_transcript_texts.append(text)
                        if SWEAR_REGEX.search(text):
                            stats["swear_count"] += 1
                        if DRAMA_REGEX.search(text):
                            stats["drama_count"] += 1
                processed_chunks.add(target_chunk.name)

            if isinstance(data.get("new_mutes"), list):
                for m_item in data["new_mutes"]:
                    if isinstance(m_item, dict):
                        _accumulate_mute_item(m_item)
            elif isinstance(data.get("new_mute"), dict):
                _accumulate_mute_item(data["new_mute"])

            st_obj = data.get("stats")
            if isinstance(st_obj, dict):
                mc = int(st_obj.get("mute_count", 0) or 0)
                ms = float(st_obj.get("mute_seconds", 0.0) or 0.0)
                if latest_stats_mutes is None:
                    latest_stats_mutes = (mc, ms)
                else:
                    latest_stats_mutes = (max(latest_stats_mutes[0], mc), max(latest_stats_mutes[1], ms))
        except Exception as e:
            print(f"[Startup Read Error] Corrupt sidecar {json_path.name} ({e}); removing for backfill.")
            try:
                json_path.unlink(missing_ok=True)
            except Exception:
                pass

    archived_count = 0
    for archive_folder in (MUTE_DIR, TRIM_DIR, AD_TRIM_DIR, ACTOR_TRIM_DIR):
        for meta_file in sorted(archive_folder.glob("chunk_*.json")):
            is_trimmed_backup = False
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                is_trimmed_backup = isinstance(meta, dict) and "kept_segments" in meta and "new_event" not in meta
                if isinstance(meta.get("new_mutes"), list):
                    for m_item in meta["new_mutes"]:
                        if isinstance(m_item, dict):
                            _accumulate_mute_item(m_item)
                elif isinstance(meta.get("new_mute"), dict):
                    _accumulate_mute_item(meta["new_mute"])
                st_obj = meta.get("stats")
                if isinstance(st_obj, dict):
                    mc = int(st_obj.get("mute_count", 0) or 0)
                    ms = float(st_obj.get("mute_seconds", 0.0) or 0.0)
                    if latest_stats_mutes is None:
                        latest_stats_mutes = (mc, ms)
                    else:
                        latest_stats_mutes = (max(latest_stats_mutes[0], mc), max(latest_stats_mutes[1], ms))
            except Exception:
                is_trimmed_backup = (CHUNK_DIR / f"{meta_file.stem}.mp4").exists()
            if not is_trimmed_backup:
                archived_count += 1

    persisted_merged = _load_merged_plain_manifest()
    with state_lock:
        stats["cam_events"] += archived_count
        if latest_stats_mutes is not None:
            stats["mute_count"] = max(stats["mute_count"], latest_stats_mutes[0], loaded_mute_count)
            stats["mute_seconds"] = round(max(stats["mute_seconds"], latest_stats_mutes[1], loaded_mute_seconds), 1)
        elif loaded_mute_count:
            stats["mute_count"] += loaded_mute_count
            stats["mute_seconds"] = round(stats["mute_seconds"] + loaded_mute_seconds, 1)
        merged_plain_chunks.update(persisted_merged)

    print(
        f"[Startup] Fast index complete: {len(processed_chunks)} chunks ready, "
        f"{len(merged_plain_chunks)} previously merged."
    )


def startup_backfill_worker():
    """Enqueues existing processed chunks for `--burn` on startup; transcription is handled solely by chunk_processor_worker."""
    if not pipeline_flags.burn:
        return

    chunks = sorted([f for f in CHUNK_DIR.glob("chunk_*.mp4") if CHUNK_NAME_REGEX.match(f.name)])
    now_ts = time.time()

    for target_chunk in chunks:
        if shutdown_event.is_set():
            break
        try:
            st = target_chunk.stat()
        except FileNotFoundError:
            continue

        if (now_ts - st.st_mtime) < 2.0:
            continue

        stem = target_chunk.stem
        json_path = CHUNK_DIR / f"{stem}.json"
        srt_path = CHUNK_DIR / f"{stem}.srt"
        if json_path.exists() and srt_path.exists() and json_path.stat().st_size > 0:
            enqueue_burn(target_chunk, srt_path)


def burner_worker():
    """Dedicated worker thread that burns subtitles when --burn is set and merges batches when --merge is set."""
    while not shutdown_event.is_set():
        try:
            mp4_path, srt_path = burn_queue.get(timeout=2.0)
        except queue.Empty:
            if pipeline_flags.merge_batch_size is not None and not shutdown_event.is_set():
                merge_chunk_batch(
                    batch_size=pipeline_flags.merge_batch_size,
                    from_burned=pipeline_flags.burn,
                    allow_mixed_res=pipeline_flags.allow_mixed_res,
                )
            continue

        requeued = False
        try:
            if shutdown_event.is_set() or not mp4_path.exists() or not srt_path.exists():
                continue

            if not pipeline_flags.burn:
                continue

            out_mp4 = BURNED_DIR / mp4_path.name
            if out_mp4.exists() and out_mp4.stat().st_size > 0:
                with burn_queue_lock:
                    burn_retries.pop(mp4_path.name, None)
                continue

            print(f"[Burner] Burning subtitles into {out_mp4.name}...")
            if burn_chunk(mp4_path, srt_path, out_mp4):
                print(f"[Burner] Saved {out_mp4.name}")
                with burn_queue_lock:
                    burn_retries.pop(mp4_path.name, None)
                    queued_burns.discard(mp4_path.name)
                if pipeline_flags.merge_batch_size is not None:
                    merge_chunk_batch(
                        batch_size=pipeline_flags.merge_batch_size,
                        from_burned=pipeline_flags.burn,
                        allow_mixed_res=pipeline_flags.allow_mixed_res,
                    )
            else:
                with burn_queue_lock:
                    attempts = burn_retries.get(mp4_path.name, 0) + 1
                    burn_retries[mp4_path.name] = attempts

                if attempts < MAX_BURN_RETRIES and not shutdown_event.is_set():
                    print(
                        f"[Burner Retry] {mp4_path.name} failed "
                        f"(attempt {attempts}/{MAX_BURN_RETRIES}); re-queuing in 3s..."
                    )
                    requeued = True
                else:
                    print(
                        f"[Burner] Giving up on {mp4_path.name} after {attempts} failed attempts."
                    )
                    with burn_queue_lock:
                        burn_retries.pop(mp4_path.name, None)
        except Exception as e:
            print(f"[Burner Error] {mp4_path.name}: {e}")
        finally:
            if not requeued or shutdown_event.is_set() or not pipeline_flags.burn:
                with burn_queue_lock:
                    queued_burns.discard(mp4_path.name)
            burn_queue.task_done()

            if requeued and not shutdown_event.is_set() and pipeline_flags.burn:
                shutdown_event.wait(3.0)
                if not shutdown_event.is_set() and pipeline_flags.burn:
                    burn_queue.put((mp4_path, srt_path))
                else:
                    with burn_queue_lock:
                        queued_burns.discard(mp4_path.name)


BACKLOG_STAGE_DIR = CHUNK_DIR / ".backlog_stage"
BACKLOG_MANIFEST = CHUNK_DIR / ".backlog_imported.json"
CATCHUP_15M_REGEX = re.compile(
    r"^(?P<date>\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\s*-\s*(?P<seq>\d+)\s*-\s*(?P<time>\d{1,2}[.:]\d{2}\s*(?:am|pm))$",
    re.IGNORECASE,
)


def parse_catchup_15m_start_dt(mp4_path: Path) -> tuple[datetime, int] | None:
    """Parses '13 Nov 2026 - 001 - 12.00 am.mp4' -> (datetime(2026, 11, 13, 0, 0), 1)."""
    m = CATCHUP_15M_REGEX.match(mp4_path.stem.strip())
    if not m:
        return None
    date_part = re.sub(r"\s+", " ", m.group("date").strip())
    time_part = m.group("time").strip().replace(".", ":")
    time_part = re.sub(r"(?i)\s*(am|pm)$", r" \1", time_part).upper()
    try:
        dt = datetime.strptime(f"{date_part} {time_part}", "%d %b %Y %I:%M %p")
        return dt, int(m.group("seq"))
    except ValueError:
        return None


def _load_backlog_manifest() -> set[str]:
    if not BACKLOG_MANIFEST.exists() or BACKLOG_MANIFEST.stat().st_size == 0:
        return set()
    try:
        data = json.loads(BACKLOG_MANIFEST.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(x) for x in data}
    except Exception:
        pass
    return set()


def _save_backlog_manifest(entries: set[str]) -> None:
    CHUNK_DIR.mkdir(exist_ok=True)
    tmp = BACKLOG_MANIFEST.with_name(f"{BACKLOG_MANIFEST.name}.tmp")
    tmp.write_text(json.dumps(sorted(entries), indent=2), encoding="utf-8")
    tmp.replace(BACKLOG_MANIFEST)


def split_15m_to_chunks(src_mp4: Path, start_dt: datetime) -> tuple[int, int]:
    """
    Losslessly splits a 15-min MP4 into ~60s faststart chunk_YYYYMMDD_HHMMSS.mp4 files.
    Returns `(promoted, skipped_existing)` so interrupted restarts skip already-promoted
    minutes instead of creating +1s duplicate chunks.
    """
    BACKLOG_STAGE_DIR.mkdir(parents=True, exist_ok=True)
    for leftover in BACKLOG_STAGE_DIR.glob("part_*.mp4"):
        leftover.unlink(missing_ok=True)

    stage_pattern = str(BACKLOG_STAGE_DIR / "part_%06d.mp4")
    cmd = [
        FFMPEG_INGEST_BIN, "-y", "-nostdin", "-loglevel", "error",
        "-i", str(src_mp4),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        "-f", "segment",
        "-segment_time", "60",
        "-segment_format", "mp4",
        "-segment_format_options", "movflags=+faststart",
        "-reset_timestamps", "1",
        stage_pattern,
    ]
    rc, err_msg = run_managed_subprocess(
        cmd,
        timeout=180,
        register_fn=register_process,
        unregister_fn=unregister_process,
        label="Backlog Split",
    )
    if rc != 0:
        print(f"[Backlog Error] Failed splitting {src_mp4.name}: {err_msg}")
        return 0, 0

    existing_dirs = (CHUNK_DIR, TRIM_DIR, MUTE_DIR, AD_TRIM_DIR, ACTOR_TRIM_DIR, CORRUPT_DIR)
    cursor_dt = start_dt
    promoted = 0
    skipped = 0

    for part in sorted(BACKLOG_STAGE_DIR.glob("part_*.mp4")):
        if shutdown_event.is_set():
            break
        if part.stat().st_size == 0:
            part.unlink(missing_ok=True)
            continue

        dur = probe_media_duration_cached(part, default=0.0)
        if dur < 0.5:  # Drop tiny trailing keyframe slivers
            part.unlink(missing_ok=True)
            continue

        dest_name = f"chunk_{cursor_dt.strftime('%Y%m%d_%H%M%S')}.mp4"
        if any((folder / dest_name).exists() for folder in existing_dirs):
            part.unlink(missing_ok=True)
            cursor_dt = cursor_dt + timedelta(seconds=dur)
            skipped += 1
            continue

        part.replace(CHUNK_DIR / dest_name)
        cursor_dt = cursor_dt + timedelta(seconds=dur)
        promoted += 1

    return promoted, skipped


def backlog_15min_worker():
    """Splits catchup recordings (15-min BBAU files or generic videos) chronologically into 1-min chunks."""
    try:
        root = Path(pipeline_flags.backlog_dir) if pipeline_flags.backlog_dir else None
        if root is None or not root.exists():
            print(f"[Backlog Warning] Input path not found: {root}")
            return

        dvr_start_dt = pipeline_flags.backlog_cutoff_dt
        imported = _load_backlog_manifest()
        media_exts = {".mp4", ".mkv", ".ts"}
        candidates = (
            [root]
            if root.is_file()
            else sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in media_exts)
        )

        discovered: list[tuple[datetime, int, Path]] = []
        generic_files: list[Path] = []
        for mp4 in candidates:
            parsed = parse_catchup_15m_start_dt(mp4)
            if parsed is None:
                generic_files.append(mp4)
                continue
            start_dt, seq = parsed
            if dvr_start_dt is not None and start_dt >= dvr_start_dt:
                continue  # Avoid duplicating the DVR download window
            discovered.append((start_dt, seq, mp4))

        discovered.sort(key=lambda item: (item[0], item[1], item[2].name))

        # Generic filename fallback so users can pass any MP4/MKV/TS catchup files
        if generic_files:
            cursor_dt = (
                discovered[-1][0] + timedelta(minutes=15)
                if discovered
                else datetime(2026, 1, 1, 0, 0, 0)
            )
            for idx, mp4 in enumerate(generic_files, start=1):
                dur = max(60.0, probe_media_duration_cached(mp4, default=900.0))
                discovered.append((cursor_dt, idx, mp4))
                cursor_dt += timedelta(seconds=math.ceil(dur) + 1)

        pending = [item for item in discovered if str(item[2].resolve()) not in imported]
        print(f"[Backlog] Found {len(discovered)} input file(s) ({len(pending)} pending import).")

        for start_dt, _, mp4 in pending:
            if shutdown_event.is_set():
                break

            # Throttle splitting if >= 60 unprocessed chunks are already queued
            while not shutdown_event.is_set():
                with state_lock:
                    done_set = set(processed_chunks)
                queued = sum(
                    1 for f in CHUNK_DIR.glob("chunk_*.mp4")
                    if CHUNK_NAME_REGEX.match(f.name)
                    and not EPISODE_SCENE_CHUNK_RE.search(f.name)
                    and f.name not in done_set
                )
                if queued < 60:
                    break
                shutdown_event.wait(3.0)

            if shutdown_event.is_set():
                break

            print(f"[Backlog] Splitting {mp4.name} ({start_dt.strftime('%Y-%m-%d %H:%M')})...")
            promoted, skipped = split_15m_to_chunks(mp4, start_dt)
            if (promoted + skipped) > 0 and not shutdown_event.is_set():
                imported.add(str(mp4.resolve()))
                _save_backlog_manifest(imported)
                skip_note = f" ({skipped} already existed)" if skipped else ""
                print(f"[Backlog] Promoted {promoted} chunk(s) from {mp4.name}{skip_note}.")

        if pipeline_flags.backlog_wait_process and not shutdown_event.is_set():
            print("[Backlog] Waiting for all backlogged chunks to finish processing...")
            while not shutdown_event.is_set():
                with state_lock:
                    done_set = set(processed_chunks)
                remaining = [
                    f.name for f in CHUNK_DIR.glob("chunk_*.mp4")
                    if CHUNK_NAME_REGEX.match(f.name)
                    and not EPISODE_SCENE_CHUNK_RE.search(f.name)
                    and f.name not in done_set
                ]
                if not remaining:
                    break
                shutdown_event.wait(3.0)

        print("[Backlog] Complete.")
    finally:
        backlog_ready_event.set()


def process_pending_chunks_once():
    """Single pass of closed-chunk transcription; waits for mtime settle before processing."""
    if model is None:
        return

    chunks = sorted([
        f for f in CHUNK_DIR.glob("chunk_*.mp4")
        if CHUNK_NAME_REGEX.match(f.name) and not EPISODE_SCENE_CHUNK_RE.search(f.name)
    ])
    if not chunks:
        return

    now_ts = time.time()
    candidate_chunks = list(chunks[:-1])

    last_chunk = chunks[-1]
    try:
        last_st = last_chunk.stat()
        ready_to_drain = producers_done_event.is_set() or (
            (now_ts - last_st.st_mtime) >= float(pipeline_flags.chunk_settle_sec)
        )
        if ready_to_drain and last_st.st_size > 0:
            candidate_chunks.append(last_chunk)
    except FileNotFoundError:
        pass

    for target_chunk in candidate_chunks:
        if shutdown_event.is_set():
            break
        try:
            st = target_chunk.stat()
            if not producers_done_event.is_set() and (now_ts - st.st_mtime) < 2.0:
                continue
        except FileNotFoundError:
            continue

        if not try_claim_chunk(target_chunk.name):
            continue

        try:
            print(f"[Worker] Transcribing completed 1-minute chunk: {target_chunk.name} ({st.st_size} bytes)")
            process_chunk(target_chunk)
            if (CHUNK_DIR / f"{target_chunk.stem}.json").exists():
                print(f"[Worker] Sidecars committed for {target_chunk.name}")
        except Exception as e:
            size_bytes = target_chunk.stat().st_size if target_chunk.exists() else -1
            print(f"[Processor Error] {target_chunk.name} ({size_bytes} bytes): {e}")
            with state_lock:
                retries = chunk_retries.get(target_chunk.name, 0) + 1
                chunk_retries[target_chunk.name] = retries
                if retries >= MAX_CHUNK_RETRIES:
                    print(f"[Processor] Giving up on {target_chunk.name} after {retries} failed attempts.")
                    quarantine_corrupt_chunk(target_chunk)
                    processed_chunks.add(target_chunk.name)
                    chunk_retries.pop(target_chunk.name, None)
        finally:
            release_chunk(target_chunk.name)


def chunk_processor_worker():
    """Processes every closed 1-minute chunk in chronological order."""
    while not shutdown_event.is_set():
        shutdown_event.wait(0.5 if producers_done_event.is_set() else 3.0)
        if shutdown_event.is_set():
            break
        process_pending_chunks_once()


def _is_valid_chunk_filename(filename: str) -> bool:
    return bool(filename and Path(filename).name == filename and CHUNK_NAME_REGEX.match(filename))


def _locate_original_chunk_mp4(filename: str) -> Path | None:
    """Locates the original untrimmed MP4 (prefers archive copies before `segments/`)."""
    if not _is_valid_chunk_filename(filename):
        return None
    for folder in (ACTOR_TRIM_DIR, TRIM_DIR, AD_TRIM_DIR, MUTE_DIR, CHUNK_DIR):
        p = folder / filename
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def reprocess_chunk_file(
    chunk_name: str,
    *,
    identify_speakers: bool = True,
    cut_actors: tuple[str, ...] = (),
    keep_actors: tuple[str, ...] = (),
    keep_actor_gap: float = 15.0,
    keep_actor_solo: bool = False,
    voiceprints_dir: str | None = None,
    speaker_min_sim: float = 0.45,
    speaker_margin: float = 0.03,
    speaker_merge_gap: float = 6.0,
    speaker_device: str = "cpu",
    wespeaker_onnx: str | None = None,
    no_mute: bool = False,
    cut_overlap: bool = False,
    overlap_min_sec: float = 0.6,
    overlap_gap: float = 2.5,
    overlap_threshold: float = 0.50,
    overlap_min_solo: float = 4.0,
    overlap_max_chunk_ratio: float = 0.25,
) -> Path:
    """
    Restores the original untrimmed chunk (if archived) into CHUNK_DIR and runs a full
    Whisper + Speaker ID + NVENC trim pass synchronously. Used by `speakers_cli.py --reprocess`.
    """
    ensure_runtime_dirs()
    orig_mp4 = _locate_original_chunk_mp4(chunk_name)
    if orig_mp4 is None:
        raise FileNotFoundError(f"Chunk not found: {chunk_name}")

    pipeline_flags.identify_speakers = bool(identify_speakers or cut_actors or keep_actors)
    pipeline_flags.cut_actors = tuple(cut_actors)
    pipeline_flags.keep_actors = tuple(keep_actors)
    pipeline_flags.keep_actor_gap = float(keep_actor_gap)
    pipeline_flags.keep_actor_solo = bool(keep_actor_solo)
    pipeline_flags.speaker_min_sim = float(speaker_min_sim)
    pipeline_flags.speaker_margin = float(speaker_margin)
    pipeline_flags.speaker_merge_gap = float(speaker_merge_gap)
    pipeline_flags.speaker_device = speaker_device.strip().lower()
    pipeline_flags.wespeaker_onnx = wespeaker_onnx
    pipeline_flags.no_mute = bool(no_mute)
    pipeline_flags.cut_overlap = bool(cut_overlap)
    pipeline_flags.overlap_min_sec = float(overlap_min_sec)
    pipeline_flags.overlap_gap = float(overlap_gap)
    pipeline_flags.overlap_threshold = float(overlap_threshold)
    pipeline_flags.overlap_min_solo = float(overlap_min_solo)
    pipeline_flags.overlap_max_chunk_ratio = float(overlap_max_chunk_ratio)
    speaker_identifier.configure(
        voiceprints_dir=Path(voiceprints_dir) if voiceprints_dir else DEFAULT_VOICEPRINTS_DIR,
        device=pipeline_flags.speaker_device,
        onnx_path=wespeaker_onnx or "",
    )

    load_whisper_model()

    dest = CHUNK_DIR / chunk_name
    stem = dest.stem
    if orig_mp4.resolve() != dest.resolve():
        tmp_copy = dest.with_name(f".{stem}.restore.tmp.mp4")
        try:
            shutil.copy2(orig_mp4, tmp_copy)
            tmp_copy.replace(dest)
        finally:
            tmp_copy.unlink(missing_ok=True)
        for ext in (".mp4", ".json", ".srt"):
            (orig_mp4.parent / f"{stem}{ext}").unlink(missing_ok=True)

    (BURNED_DIR / chunk_name).unlink(missing_ok=True)
    with state_lock:
        processed_chunks.discard(chunk_name)
        in_progress_chunks.add(chunk_name)
    try:
        process_chunk(dest, is_reprocess=True)
    finally:
        release_chunk(chunk_name)
    return dest


def _has_unprocessed_chunks() -> bool:
    with state_lock:
        done = set(processed_chunks)
        busy = set(in_progress_chunks)
    if busy:
        return True
    for f in CHUNK_DIR.glob("chunk_*.mp4"):
        if (
            CHUNK_NAME_REGEX.match(f.name)
            and not EPISODE_SCENE_CHUNK_RE.search(f.name)
            and f.name not in done
        ):
            try:
                if f.stat().st_size > 0:
                    return True
            except FileNotFoundError:
                continue
    return False


def _is_burn_queue_busy() -> bool:
    with burn_queue_lock:
        if queued_burns:
            return True
    return burn_queue.unfinished_tasks > 0


def run_pipeline(
    producer_threads: list[threading.Thread],
    extra_background_threads: list[threading.Thread] | None = None,
) -> int:
    """Runs Whisper + speaker ID + burn/merge workers until producers finish or Ctrl+C."""
    def _handle_sig(signum, _frame):
        if not shutdown_event.is_set():
            print(f"\n[CLI] Received signal {signum}; shutting down cleanly...")
            shutdown_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    ensure_runtime_dirs()
    load_whisper_model()
    load_existing_index()

    t_processor = threading.Thread(target=chunk_processor_worker, name="processor", daemon=True)
    t_burner = threading.Thread(target=burner_worker, name="burner", daemon=True)
    t_backfill = threading.Thread(target=startup_backfill_worker, name="backfill", daemon=True)
    background_threads = list(extra_background_threads or []) + [t_processor, t_burner, t_backfill]

    worker_threads.clear()
    worker_threads.extend(producer_threads + background_threads)
    for t in worker_threads:
        t.start()

    try:
        while not shutdown_event.is_set():
            if not any(t.is_alive() for t in producer_threads):
                break
            time.sleep(0.5)

        if not shutdown_event.is_set():
            print("[CLI] Producers finished; draining remaining chunks...")
            shutdown_event.wait(2.0)
            producers_done_event.set()

            while not shutdown_event.is_set() and t_backfill.is_alive():
                time.sleep(0.25)

            while not shutdown_event.is_set():
                if not _has_unprocessed_chunks() and not _is_burn_queue_busy():
                    break
                time.sleep(0.5)

            if not shutdown_event.is_set() and pipeline_flags.merge_batch_size is not None:
                merge_chunk_batch(
                    batch_size=pipeline_flags.merge_batch_size,
                    from_burned=pipeline_flags.burn,
                    blocking=True,
                    flush_partial=pipeline_flags.flush_merge,
                    allow_mixed_res=pipeline_flags.allow_mixed_res,
                )

            with state_lock:
                st = dict(stats)
                total_done = len(processed_chunks)
            print(
                f"[CLI] Complete. Processed={total_done} chunks | "
                f"Mutes={st['mute_count']} ({st['mute_seconds']}s) | "
                f"Events={st['cam_events']} | Swears={st['swear_count']} | Drama={st['drama_count']}"
            )
    except KeyboardInterrupt:
        print("\n[CLI] Interrupted by user; shutting down...")
    finally:
        shutdown_event.set()
        terminate_all_processes()
        for t in worker_threads:
            t.join(timeout=5.0)
    return 0


def run_cli(argv: list[str] | None = None) -> int:
    parsed_args, unknown = parse_pipeline_args(argv, add_help=True)
    if unknown:
        print(f"[Config Warning] Ignoring unrecognized arguments: {' '.join(unknown)}")
    apply_pipeline_flags(parsed_args, emit_notices=True, force=True)
    pipeline_flags.live_audio_monitor_active = False
    pipeline_flags.chunk_settle_sec = 2.0
    pipeline_flags.backlog_cutoff_dt = None

    producer_threads: list[threading.Thread] = []
    if pipeline_flags.backlog_dir:
        backlog_ready_event.clear()
        producer_threads.append(
            threading.Thread(target=backlog_15min_worker, name="backlog_importer", daemon=True)
        )
    else:
        backlog_ready_event.set()

    return run_pipeline(producer_threads)


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
