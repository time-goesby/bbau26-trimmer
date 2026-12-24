from __future__ import annotations

import os
import re
import sys
import math
import json
import shutil
import threading
import subprocess
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Callable


def resolve_binary(env_var: str, fallback_name: str) -> str:
    env_val = os.getenv(env_var)
    if env_val:
        return env_val
    return shutil.which(fallback_name) or fallback_name


FFMPEG_BIN = resolve_binary("FFMPEG_BIN", "ffmpeg")
FFMPEG_INGEST_BIN = resolve_binary("FFMPEG_INGEST_BIN", "ffmpeg")
FFPROBE_BIN = resolve_binary("FFPROBE_BIN", "ffprobe")

BASE_DIR = Path(os.getenv("BBAU_BASE_DIR", str(Path(__file__).resolve().parent))).resolve()
CHUNK_DIR = BASE_DIR / "segments"
CORRUPT_DIR = CHUNK_DIR / "corrupt"
MUTE_DIR = CHUNK_DIR / "mute"
BURNED_DIR = BASE_DIR / "burned"
TRIM_DIR = CHUNK_DIR/ "trim"
AD_TRIM_DIR = CHUNK_DIR / "ad_trim"
ACTOR_TRIM_DIR = CHUNK_DIR / "actor_trim"
MERGED_DIR = BASE_DIR / "bb"


def ensure_runtime_dirs() -> None:
    """Creates working directories lazily at runtime instead of on module import."""
    for folder in (CHUNK_DIR, MUTE_DIR, TRIM_DIR, BURNED_DIR, AD_TRIM_DIR, ACTOR_TRIM_DIR, MERGED_DIR):
        folder.mkdir(parents=True, exist_ok=True)

#CHUNK_NAME_REGEX = re.compile(r"^chunk_(\d{8}_\d{6})\.mp4$")
CHUNK_NAME_REGEX = re.compile(
    r"^chunk_(\d{8}_\d{6})(?:_(ep\d+)(?:_(?:\d+|head|tail|keep\d+))?)?\.mp4$",
    re.IGNORECASE,
)
SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)

NVENC_SURFACES = os.getenv("NVENC_SURFACES", "8")
NVENC_TUNE = os.getenv("NVENC_TUNE", "").strip()
NVENC_PROFILE = "high"   # Use "high"/"4.1" to reuse existing trimmed chunks without re-encoding
NVENC_LEVEL = "4.1"
_NVENC_FFPROBE_PROFILE = {"baseline": "Baseline", "main": "Main", "high": "High"}
FFMPEG_ENCODE_THREADS = os.getenv("FFMPEG_ENCODE_THREADS", "4")
FFMPEG_FILTER_THREADS = os.getenv("FFMPEG_FILTER_THREADS", "2")
NVENC_MAX_TRIM_INPUTS = 8
MAX_COPY_KEYFRAME_DELTA_SEC = 2.0

_probe_cache_lock = threading.Lock()
_duration_cache: dict[tuple[str, int, int], float | None] = {}
_stream_sig_cache: dict[tuple[str, int, int], tuple] = {}
_keyframe_delta_cache: dict[tuple[str, int, int], tuple[float, ...]] = {}
_nvenc_spec_cache: dict[tuple[str, int, int], dict | None] = {}


@dataclass
class MediaSlice:
    src_mp4: Path
    start_sec: float
    duration_sec: float
    label: str = ""
    section: str = ""


def get_chunk_search_dirs(prefer_burned: bool = False) -> list[Path]:
    if prefer_burned:
        return [BURNED_DIR, CHUNK_DIR]
    return [CHUNK_DIR, BURNED_DIR]


def collect_chunks(include_burned: bool = True, prefer_burned: bool = False) -> list[Path]:
    dirs = get_chunk_search_dirs(prefer_burned=prefer_burned) if include_burned else [CHUNK_DIR]
    seen: set[str] = set()
    found: list[Path] = []
    for folder in dirs:
        if not folder.exists():
            continue
        for p in sorted(folder.glob("chunk_*.mp4"), key=lambda x: x.name):
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if p.name not in seen and CHUNK_NAME_REGEX.match(p.name) and sz > 0:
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


def parse_cutoff_dt(since_spec: str, default_date: str) -> datetime:
    """Parses 'HH:MM[:SS]' or 'YYYYMMDD:HH:MM[:SS]' into a datetime."""
    date_prefix = default_date
    time_part = since_spec.strip()
    if len(time_part) > 9 and time_part[:8].isdigit() and time_part[8] == ":":
        date_prefix, time_part = time_part[:8], time_part[9:]

    parts = [int(x) for x in time_part.split(":")]
    if len(parts) == 2:
        h, m, s = parts[0], parts[1], 0
    elif len(parts) == 3:
        h, m, s = parts[0], parts[1], parts[2]
    else:
        raise ValueError(
            f"Invalid time format '{since_spec}' (expected HH:MM, HH:MM:SS, or YYYYMMDD:HH:MM[:SS])"
        )

    base = datetime.strptime(date_prefix, "%Y%m%d")
    return base.replace(hour=h, minute=m, second=s)


def normalize_chunk_name(raw_name: str) -> str:
    name = (raw_name or "").strip()
    if ":" in name:
        name = name.split(":", 1)[0].strip()
    if not name:
        return ""
    if not name.lower().endswith(".mp4"):
        name = f"{name}.mp4"
    return name


def filter_after_last_chunk(chunks: list[Path], last_chunk_arg: str) -> list[Path] | None:
    """Returns chunks strictly after `last_chunk_arg`, falling back to timestamp comparison if relocated."""
    target_name = normalize_chunk_name(last_chunk_arg)
    if not target_name:
        return None
    for idx, chunk_path in enumerate(chunks):
        if chunk_path.name == target_name:
            return chunks[idx + 1 :]
    match = CHUNK_NAME_REGEX.match(target_name)
    if match:
        try:
            last_dt = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
        except ValueError:
            return None
        return [c for c in chunks if parse_chunk_start_dt(c) > last_dt]
    return None


def parse_chunk_start_dt(chunk_path: Path) -> datetime:
    match = CHUNK_NAME_REGEX.match(chunk_path.name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(chunk_path.stat().st_mtime)
    except (OSError, ValueError):
        return datetime(1970, 1, 1)


def format_srt_time(seconds: float) -> str:
    if not math.isfinite(seconds):
        seconds = 0.0
    total_ms = int(round(max(0.0, seconds) * 1000.0))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, milliseconds = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def escape_ffmpeg_filter_path(path: Path) -> str:
    s = path.resolve().as_posix()
    # 2-level FFmpeg filtergraph escaping for subtitles='<escaped>':
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'\\''")


def escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def escape_ffmeta_value(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", " ")
        .strip()
    )


def default_popen_kwargs(new_process_group: bool = False) -> dict:
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        if new_process_group:
            flags |= subprocess.CREATE_NEW_PROCESS_GROUP
        kwargs["creationflags"] = flags
    return kwargs


def run_managed_subprocess(
    cmd: list[str],
    timeout: float,
    register_fn: Callable[[subprocess.Popen], None] | None = None,
    unregister_fn: Callable[[subprocess.Popen], None] | None = None,
    lock: threading.Lock | None = None,
    label: str = "FFmpeg",
) -> tuple[int, str]:
    """Runs a subprocess with optional locking, process registration, and safe timeout cleanup."""
    popen_kwargs = default_popen_kwargs()
    proc: subprocess.Popen | None = None

    def _exec() -> tuple[int, str]:
        nonlocal proc
        proc = subprocess.Popen(cmd, **popen_kwargs)
        if register_fn is not None:
            register_fn(proc)
        _, stderr_data = proc.communicate(timeout=timeout)
        err_msg = stderr_data.decode("utf-8", errors="ignore").strip() if stderr_data else ""
        return proc.returncode, err_msg

    try:
        if lock is not None:
            with lock:
                return _exec()
        return _exec()
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                proc.kill()
                proc.communicate(timeout=5)
            except Exception:
                pass
        return -1, f"{label} timed out after {timeout}s"
    except Exception as e:
        return -1, str(e)
    finally:
        if proc is not None and unregister_fn is not None:
            unregister_fn(proc)


def _cache_put(cache: dict, key: tuple, value, max_entries: int = 512):
    cache.pop(key, None)
    if max_entries <= 0:
        return
    cache[key] = value
    while len(cache) > max_entries:
        cache.pop(next(iter(cache)))


def _probe_media_duration_raw(media_path: Path) -> float | None:
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            val = float(res.stdout.strip())
            if not math.isfinite(val):
                return None
            return max(0.0, val)
    except Exception:
        pass
    return None


def probe_media_duration(media_path: Path, default: float = 60.0) -> float:
    dur = _probe_media_duration_raw(media_path)
    return dur if dur is not None else default


def probe_media_duration_cached(media_path: Path, default: float = 60.0) -> float:
    try:
        st = media_path.stat()
    except OSError:
        return probe_media_duration(media_path, default=default)

    cache_key = (str(media_path.resolve()), st.st_size, st.st_mtime_ns)
    with _probe_cache_lock:
        if cache_key in _duration_cache:
            cached = _duration_cache.pop(cache_key)
            _duration_cache[cache_key] = cached
            return cached if cached is not None else default

    dur = _probe_media_duration_raw(media_path)
    with _probe_cache_lock:
        _cache_put(_duration_cache, cache_key, dur)
    return dur if dur is not None else default


def probe_audio_sample_rate(mp4_path: Path, default_rate: int = 48000) -> int:
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            return max(8000, int(res.stdout.strip()))
    except Exception:
        pass
    return default_rate


def probe_keyframe_deltas(mp4_path: Path) -> tuple[float, ...]:
    """
    Returns sorted unique rounded keyframe intervals (in seconds) for video stream 0.
    Returns () if fewer than 2 keyframes exist or the first keyframe is significantly
    delayed past t=0 (indicating PTS skew / non-keyframe-aligned cut).
    """
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "packet=pts_time,flags",
            "-of", "csv=print_section=0",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return ()
        kf_times: list[float] = []
        for line in res.stdout.splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 2 and "K" in parts[1] and parts[0] and parts[0] != "N/A":
                try:
                    kf_t = float(parts[0])
                except ValueError:
                    continue
                if math.isfinite(kf_t):
                    kf_times.append(kf_t)
        if len(kf_times) < 2:
            return ()
        kf_times.sort()
        if kf_times[0] > 0.5:
            return ()
        deltas = sorted(
            {round(kf_times[i] - kf_times[i - 1], 2) for i in range(1, len(kf_times))}
        )
        return tuple(deltas)
    except Exception:
        return ()


def probe_keyframe_deltas_cached(mp4_path: Path) -> tuple[float, ...]:
    try:
        st = mp4_path.stat()
    except OSError:
        return ()
    cache_key = (str(mp4_path.resolve()), st.st_size, st.st_mtime_ns)
    with _probe_cache_lock:
        if cache_key in _keyframe_delta_cache:
            cached = _keyframe_delta_cache.pop(cache_key)
            _keyframe_delta_cache[cache_key] = cached
            return cached

    deltas = probe_keyframe_deltas(mp4_path)
    with _probe_cache_lock:
        _cache_put(_keyframe_delta_cache, cache_key, deltas)
    return deltas


def probe_stream_signature(mp4_path: Path) -> tuple | None:
    """Returns video/audio codec signature so concat only stream-copies compatible chunks."""
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,profile,width,height,r_frame_rate,sample_rate",
            "-of", "json",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return None
        info = json.loads(res.stdout)
        streams = info.get("streams", [])
        v_sig = next(
            (
                (s.get("codec_name"), s.get("profile"), s.get("width"), s.get("height"), s.get("r_frame_rate"))
                for s in streams
                if s.get("codec_type") == "video"
            ),
            None,
        )
        a_sig = next(
            (
                (s.get("codec_name"), s.get("sample_rate"))
                for s in streams
                if s.get("codec_type") == "audio"
            ),
            None,
        )
        return (v_sig, a_sig)
    except Exception:
        return None


def probe_stream_signature_cached(mp4_path: Path) -> tuple | None:
    try:
        st = mp4_path.stat()
    except OSError:
        return None
    cache_key = (str(mp4_path.resolve()), st.st_size, st.st_mtime_ns)
    with _probe_cache_lock:
        if cache_key in _stream_sig_cache:
            cached = _stream_sig_cache.pop(cache_key)
            _stream_sig_cache[cache_key] = cached
            return cached

    sig = probe_stream_signature(mp4_path)
    if sig is not None:
        with _probe_cache_lock:
            _cache_put(_stream_sig_cache, cache_key, sig)
    return sig


def _safe_int(val) -> int | None:
    try:
        return int(val) if val not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


def _safe_float(val) -> float | None:
    if val in (None, "", "N/A"):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_rate(raw: str | None) -> float | None:
    if not raw or raw in ("0/0", "N/A"):
        return None
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        num, den = _safe_float(num_s), _safe_float(den_s)
        if num is None or den is None or den == 0.0:
            return None
        return num / den
    return _safe_float(raw)


def probe_nvenc_stream_spec(mp4_path: Path) -> dict | None:
    """Probes H.264/AAC container parameters plus raw `avcC` extradata for safe MP4 `-c copy`."""
    try:
        cmd = [
            FFPROBE_BIN,
            "-v", "error",
            "-show_data",
            "-show_entries",
            "stream=codec_type,codec_name,profile,level,pix_fmt,width,height,"
            "r_frame_rate,avg_frame_rate,time_base,refs,has_b_frames,"
            "color_range,color_space,color_transfer,color_primaries,"
            "sample_rate,channels,duration,extradata",
            "-of", "json",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return None
        streams = json.loads(res.stdout).get("streams", [])
        v = next((s for s in streams if s.get("codec_type") == "video"), None)
        a = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if v is None or a is None:
            return None
        return {
            "v_codec": v.get("codec_name"),
            "profile": v.get("profile"),
            "level": _safe_int(v.get("level")),
            "pix_fmt": v.get("pix_fmt"),
            "width": _safe_int(v.get("width")),
            "height": _safe_int(v.get("height")),
            "r_frame_rate": v.get("r_frame_rate"),
            "avg_fps": _parse_rate(v.get("avg_frame_rate")),
            "v_time_base": v.get("time_base"),
            "refs": _safe_int(v.get("refs")),
            "has_b_frames": _safe_int(v.get("has_b_frames")),
            "color": (
                v.get("color_range"),
                v.get("color_space"),
                v.get("color_transfer"),
                v.get("color_primaries"),
            ),
            "v_extradata": (v.get("extradata") or "").strip(),
            "v_dur": _safe_float(v.get("duration")),
            "a_codec": a.get("codec_name"),
            "a_rate": _safe_int(a.get("sample_rate")),
            "a_channels": _safe_int(a.get("channels")),
            "a_extradata": (a.get("extradata") or "").strip(),
            "a_dur": _safe_float(a.get("duration")),
        }
    except Exception:
        return None


def probe_nvenc_stream_spec_cached(mp4_path: Path) -> dict | None:
    try:
        st = mp4_path.stat()
    except OSError:
        return None
    cache_key = (str(mp4_path.resolve()), st.st_size, st.st_mtime_ns)
    with _probe_cache_lock:
        if cache_key in _nvenc_spec_cache:
            cached = _nvenc_spec_cache.pop(cache_key)
            _nvenc_spec_cache[cache_key] = cached
            return cached

    spec = probe_nvenc_stream_spec(mp4_path)
    if spec is not None:
        with _probe_cache_lock:
            _cache_put(_nvenc_spec_cache, cache_key, spec)
    return spec


def _is_nvenc_passthrough_candidate(
    mp4_path: Path,
    spec: dict | None,
    target_dims: tuple[int, int],
    audio_rate: int,
    max_av_skew_sec: float = 0.10,
) -> bool:
    """True when `mp4_path` matches our normalized NVENC 30fps 1s-GOP output."""
    if not spec:
        return False
    expected_profile = _NVENC_FFPROBE_PROFILE.get(NVENC_PROFILE.lower(), NVENC_PROFILE.title())
    expected_level = int(round(float(NVENC_LEVEL) * 10))
    if (
        spec["v_codec"] != "h264"
        or spec["profile"] != expected_profile
        or spec["level"] != expected_level
        or spec["pix_fmt"] != "yuv420p"
        or (spec["width"], spec["height"]) != target_dims
        or spec["r_frame_rate"] != "30/1"
        or spec["avg_fps"] is None
        or abs(spec["avg_fps"] - 30.0) > 0.1
        or spec["v_time_base"] != "1/15360"
        or spec["refs"] not in (1, None)
        or spec["has_b_frames"] not in (0, None)
        or spec["a_codec"] != "aac"
        or spec["a_rate"] != audio_rate
        or spec["a_channels"] != 2
    ):
        return False
    if spec["v_dur"] is not None and spec["a_dur"] is not None:
        if abs(spec["v_dur"] - spec["a_dur"]) > max_av_skew_sec:
            return False
    deltas = probe_keyframe_deltas_cached(mp4_path)
    return bool(deltas) and max(deltas) <= 1.05


def _specs_avcc_compatible(
    cand: dict | None,
    ref: dict | None,
    check_audio_extradata: bool = True,
) -> bool:
    if not cand or not ref:
        return False
    keys = (
        "v_codec", "profile", "level", "pix_fmt", "width", "height",
        "r_frame_rate", "v_time_base", "refs", "has_b_frames", "color",
        "a_codec", "a_rate", "a_channels",
    )
    if any(cand.get(k) != ref.get(k) for k in keys):
        return False
    if not cand["v_extradata"] or not ref["v_extradata"] or cand["v_extradata"] != ref["v_extradata"]:
        return False
    if (
        check_audio_extradata
        and cand["a_extradata"]
        and ref["a_extradata"]
        and cand["a_extradata"] != ref["a_extradata"]
    ):
        return False
    return True


def batch_specs_copy_compatible(paths: list[Path]) -> bool:
    """True only when every MP4 shares identical codec params, time_base, color tags, and raw avcC."""
    if len(paths) < 2:
        return True
    ref = probe_nvenc_stream_spec_cached(paths[0])
    if ref is None:
        return False
    return all(
        _specs_avcc_compatible(probe_nvenc_stream_spec_cached(p), ref, check_audio_extradata=True)
        for p in paths[1:]
    )


def _srt_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600.0 + int(m) * 60.0 + int(s) + int(ms) / 1000.0


def parse_srt_cues(srt_path: Path) -> list[tuple[float, float, str]]:
    if not srt_path.exists() or srt_path.stat().st_size == 0:
        return []
    raw = srt_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        return []

    cues: list[tuple[float, float, str]] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw):
        lines = [ln.rstrip("\r") for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_idx = 1 if SRT_TIME_RE.search(lines[1]) else 0
        m = SRT_TIME_RE.search(lines[time_idx])
        if not m:
            continue
        start_s = _srt_to_sec(*m.groups()[:4])
        end_s = _srt_to_sec(*m.groups()[4:])
        text = "\n".join(lines[time_idx + 1 :]).strip()
        if text and end_s > start_s:
            cues.append((start_s, end_s, text))
    return cues


def find_srt_for_clip(src_mp4: Path) -> Path | None:
    """Finds the chunk-relative .srt matching `src_mp4` (even if `src_mp4` came from burned/)."""
    srt_name = f"{src_mp4.stem}.srt"
    search_order = [
        src_mp4.parent / srt_name,
        CHUNK_DIR / srt_name,
        BURNED_DIR / srt_name,
    ]
    for candidate in search_order:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def build_concat_srt(slices: list[MediaSlice], out_srt: Path, min_cue_sec: float = 0.20) -> int:
    """Slices chunk-relative SRT cues for each MediaSlice and shifts onto the concatenated timeline."""
    srt_cache: dict[Path, list[tuple[float, float, str]]] = {}
    out_cues: list[tuple[float, float, str]] = []
    reel_offset_sec = 0.0

    for sl in slices:
        clip_start = sl.start_sec
        clip_end = sl.start_sec + sl.duration_sec
        srt_path = find_srt_for_clip(sl.src_mp4)

        if srt_path is not None:
            if srt_path not in srt_cache:
                srt_cache[srt_path] = parse_srt_cues(srt_path)
            for c_start, c_end, text in srt_cache[srt_path]:
                if c_end <= clip_start or c_start >= clip_end:
                    continue
                clipped_start = max(c_start, clip_start) - clip_start + reel_offset_sec
                clipped_end = min(c_end, clip_end) - clip_start + reel_offset_sec
                if (clipped_end - clipped_start) >= min_cue_sec:
                    out_cues.append((round(clipped_start, 3), round(clipped_end, 3), text))

        reel_offset_sec += sl.duration_sec

    lines = [
        f"{idx}\n{format_srt_time(s)} --> {format_srt_time(e)}\n{text}\n"
        for idx, (s, e, text) in enumerate(out_cues, start=1)
    ]
    out_srt.write_text("\n".join(lines), encoding="utf-8")
    return len(out_cues)


def group_chapter_spans(slices: list[MediaSlice]) -> list[tuple[int, int, str]]:
    """Groups consecutive slices with the same (section, label) into (start_ms, end_ms, title)."""
    grouped: list[tuple[int, int, str]] = []
    cursor_ms = 0
    active_key: tuple[str, str] | None = None
    active_start_ms = 0
    active_title = ""

    for idx, sl in enumerate(slices, start=1):
        dur_ms = max(1, int(round(sl.duration_sec * 1000.0)))
        clip_start_ms = cursor_ms
        clip_end_ms = cursor_ms + dur_ms

        sec_clean = sl.section.strip()
        lbl_clean = sl.label.strip() or f"Cut {idx}"
        key = (sec_clean, lbl_clean)
        title = f"{sec_clean} - {lbl_clean}" if sec_clean else lbl_clean

        if active_key is None:
            active_key = key
            active_start_ms = clip_start_ms
            active_title = title
        elif key != active_key:
            grouped.append((active_start_ms, clip_start_ms, active_title))
            active_key = key
            active_start_ms = clip_start_ms
            active_title = title

        cursor_ms = clip_end_ms

    if active_key is not None and cursor_ms > active_start_ms:
        grouped.append((active_start_ms, cursor_ms, active_title))

    return grouped


def build_ffmeta_chapters(slices: list[MediaSlice], out_meta: Path) -> int:
    """Writes an FFMETADATA1 chapter file with one chapter per contiguous slice group."""
    spans = group_chapter_spans(slices)
    lines: list[str] = [";FFMETADATA1"]

    for start_ms, end_ms, title in spans:
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
            f"title={escape_ffmeta_value(title)}",
        ])

    out_meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(spans)


_FFMPEG_FILTER_SCRIPT_FLAG: str | None = None


def _get_filter_complex_script_flag() -> str:
    """Uses `-/filter_complex` on FFmpeg 7.0+ and falls back to `-filter_complex_script` on FFmpeg <= 6.x."""
    global _FFMPEG_FILTER_SCRIPT_FLAG
    if _FFMPEG_FILTER_SCRIPT_FLAG is not None:
        return _FFMPEG_FILTER_SCRIPT_FLAG
    try:
        res = subprocess.run(
            [
                FFMPEG_BIN,
                "-nostdin",
                "-loglevel", "error",
                "-/filter_complex", os.devnull,
                "-f", "null",
                "-",
            ],
            capture_output=True,
            timeout=5,
        )
        err_text = (res.stderr or b"").decode("utf-8", errors="ignore").lower()
        _FFMPEG_FILTER_SCRIPT_FLAG = (
            "-filter_complex_script" if "unrecognized option" in err_text else "-/filter_complex"
        )
    except Exception:
        _FFMPEG_FILTER_SCRIPT_FLAG = "-filter_complex_script"
    return _FFMPEG_FILTER_SCRIPT_FLAG


def encode_slice_group(
    slices: list[MediaSlice],
    out_mp4: Path,
    audio_rate: int,
    cq: int = 21,
    preset: str = "p1",
    nvenc_lock: threading.Lock | None = None,
    register_fn: Callable[[subprocess.Popen], None] | None = None,
    unregister_fn: Callable[[subprocess.Popen], None] | None = None,
    label: str = "NVENC Slice",
    target_dims: tuple[int, int] | None = None,
    meta_path: Path | None = None,
    audio_fade_sec: float = 0.0,
) -> bool:
    """
    Encodes <= NVENC_MAX_TRIM_INPUTS slices using fast input seeking (`-ss`/`-t` before `-i`)
    + `-filter_complex_script` with clean 1s IDR keyframes (`-g 30 -forced-idr 1 -strict_gop 1`).
    """
    script_path = out_mp4.with_name(f".{out_mp4.stem}.filter.txt")
    cmd = [
        FFMPEG_BIN, "-y", "-nostdin", "-loglevel", "error",
        "-threads", FFMPEG_ENCODE_THREADS,
        "-filter_threads", FFMPEG_FILTER_THREADS,
    ]

    sigs = [probe_stream_signature_cached(sl.src_mp4) for sl in slices]
    dims = [
        (sig[0][2], sig[0][3])
        for sig in sigs
        if sig and sig[0] and sig[0][2] and sig[0][3]
    ]
    if target_dims is not None:
        target_w, target_h = target_dims
        mixed_dims = any(d != target_dims for d in dims)
    else:
        mixed_dims = len(set(dims)) > 1
        target_w, target_h = max(dims, key=lambda d: d[0] * d[1]) if mixed_dims else (None, None)

    filter_lines: list[str] = []
    concat_pins: list[str] = []
    use_audio_fades = audio_fade_sec > 0.0 and len(slices) > 1
    for idx, sl in enumerate(slices):
        cmd += ["-ss", f"{sl.start_sec:.3f}", "-t", f"{sl.duration_sec:.3f}", "-i", str(sl.src_mp4)]
        v_chain = "setpts=PTS-STARTPTS"
        if mixed_dims and target_w and target_h:
            v_chain = (
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:"
                f"in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,{v_chain}"
            )
        a_chain = f"aformat=sample_rates={audio_rate}:channel_layouts=stereo,asetpts=PTS-STARTPTS"
        if use_audio_fades and sl.duration_sec >= max(0.30, audio_fade_sec * 4.0):
            fade_out_st = max(0.0, sl.duration_sec - audio_fade_sec)
            a_chain += (
                f",afade=t=in:st=0:d={audio_fade_sec:.3f}"
                f",afade=t=out:st={fade_out_st:.3f}:d={audio_fade_sec:.3f}"
            )
        filter_lines.append(f"[{idx}:v]{v_chain}[v{idx}];[{idx}:a]{a_chain}[a{idx}]")
        concat_pins.append(f"[v{idx}][a{idx}]")

    n = len(slices)
    filter_lines.append(
        f"{''.join(concat_pins)}concat=n={n}:v=1:a=1[vcat][acat];"
        f"[vcat]fps=30,setpts=PTS-STARTPTS[outv];"
        f"[acat]aresample=async=1:first_pts=0,asetpts=PTS-STARTPTS[outa]"
    )
    script_path.write_text(";\n".join(filter_lines), encoding="utf-8")

    has_meta = meta_path is not None and meta_path.exists() and meta_path.stat().st_size > 0
    meta_idx = len(slices)
    if has_meta:
        cmd += ["-f", "ffmetadata", "-i", str(meta_path)]

    cmd += [
        _get_filter_complex_script_flag(), str(script_path),
        "-map", "[outv]",
        "-map", "[outa]",
        *(["-map_metadata", str(meta_idx), "-map_chapters", str(meta_idx)] if has_meta else []),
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
        "-c:a", "aac",
        "-ar", str(audio_rate),
        "-ac", "2",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_mp4),
    ]

    try:
        rc, err_msg = run_managed_subprocess(
            cmd,
            timeout=300,
            register_fn=register_fn,
            unregister_fn=unregister_fn,
            lock=nvenc_lock,
            label=label,
        )
        if rc != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
            print(f"[{label} Error] {err_msg}")
            out_mp4.unlink(missing_ok=True)
            return False
        return True
    finally:
        script_path.unlink(missing_ok=True)


def concat_files_copy(
    input_paths: list[Path],
    out_path: Path,
    meta_path: Path | None = None,
    timeout: float = 180,
    register_fn: Callable[[subprocess.Popen], None] | None = None,
    unregister_fn: Callable[[subprocess.Popen], None] | None = None,
    label: str = "Concat Copy",
    sync_audio: bool = False,
    audio_rate: int = 48000,
) -> bool:
    """
    Concatenates uniform MP4 files via `-f concat` with optional FFMETADATA1 chapters.
    When `sync_audio=True`, keeps video lossless (`-c:v copy`) while resampling AAC
    (`aresample=async=1000:first_pts=0`) to close tiny per-chunk V/A duration seams.
    """
    list_file = out_path.with_name(f".{out_path.stem}.concat.txt")
    list_file.write_text(
        "\n".join(f"file '{escape_concat_path(p)}'" for p in input_paths),
        encoding="utf-8",
    )
    cmd = [
        FFMPEG_INGEST_BIN, "-y", "-nostdin", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
    ]
    has_meta = meta_path is not None and meta_path.exists() and meta_path.stat().st_size > 0
    if has_meta:
        cmd += ["-f", "ffmetadata", "-i", str(meta_path)]

    cmd += ["-map", "0:v", "-map", "0:a?"]
    if has_meta:
        cmd += ["-map_metadata", "1", "-map_chapters", "1"]

    if sync_audio:
        cmd += [
            "-c:v", "copy",
            "-c:a", "aac",
            "-ar", str(audio_rate),
            "-ac", "2",
            "-b:a", "128k",
            "-af", "aresample=async=1000:first_pts=0",
            "-movflags", "+faststart",
            str(out_path),
        ]
    else:
        cmd += ["-c", "copy", "-movflags", "+faststart", str(out_path)]

    try:
        rc, err_msg = run_managed_subprocess(
            cmd,
            timeout=timeout,
            register_fn=register_fn,
            unregister_fn=unregister_fn,
            label=label,
        )
        if rc != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            print(f"[{label} Error] {err_msg}")
            out_path.unlink(missing_ok=True)
            return False
        return True
    finally:
        list_file.unlink(missing_ok=True)


def encode_and_concat_slices(
    slices: list[MediaSlice],
    out_mp4: Path,
    cq: int = 21,
    preset: str = "p1",
    max_inputs_per_pass: int = NVENC_MAX_TRIM_INPUTS,
    nvenc_lock: threading.Lock | None = None,
    register_fn: Callable[[subprocess.Popen], None] | None = None,
    unregister_fn: Callable[[subprocess.Popen], None] | None = None,
    on_batch_progress: Callable[[int, int], None] | None = None,
    label: str = "NVENC Concat",
    meta_path: Path | None = None,
    audio_fade_sec: float = 0.0,
) -> bool:
    """
    Extracts and concatenates `slices` into `out_mp4`.
    Batches into sub-clips of <= `max_inputs_per_pass` segments when needed, then `-c copy` concats.
    """
    if max_inputs_per_pass <= 0:
        raise ValueError(f"max_inputs_per_pass must be > 0, got {max_inputs_per_pass}")
    valid_slices = [sl for sl in slices if sl.duration_sec >= 0.25 and sl.src_mp4.exists()]
    if not valid_slices:
        return False

    audio_rate = probe_audio_sample_rate(valid_slices[0].src_mp4, default_rate=48000)
    if len(valid_slices) <= max_inputs_per_pass:
        return encode_slice_group(
            valid_slices,
            out_mp4,
            audio_rate=audio_rate,
            cq=cq,
            preset=preset,
            nvenc_lock=nvenc_lock,
            register_fn=register_fn,
            unregister_fn=unregister_fn,
            label=label,
            meta_path=meta_path,
            audio_fade_sec=audio_fade_sec,
        )

    all_sigs = [probe_stream_signature_cached(sl.src_mp4) for sl in valid_slices]
    all_dims = [
        (sig[0][2], sig[0][3])
        for sig in all_sigs
        if sig and sig[0] and sig[0][2] and sig[0][3]
    ]
    global_target_dims = max(all_dims, key=lambda d: d[0] * d[1]) if len(set(all_dims)) > 1 else None

    tmp_dir = out_mp4.parent / f".trim_{out_mp4.stem}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sub_clips: list[Path] = []
    try:
        for group_idx in range(0, len(valid_slices), max_inputs_per_pass):
            group = valid_slices[group_idx : group_idx + max_inputs_per_pass]
            batch_num = group_idx // max_inputs_per_pass + 1
            if on_batch_progress is not None:
                on_batch_progress(batch_num, len(group))
            sub_mp4 = tmp_dir / f"sub_{batch_num:03d}.mp4"
            if not encode_slice_group(
                group,
                sub_mp4,
                audio_rate=audio_rate,
                cq=cq,
                preset=preset,
                nvenc_lock=nvenc_lock,
                register_fn=register_fn,
                unregister_fn=unregister_fn,
                label=label,
                target_dims=global_target_dims,
                audio_fade_sec=audio_fade_sec,
            ):
                return False
            sub_clips.append(sub_mp4)

        return concat_files_copy(
            sub_clips,
            out_mp4,
            meta_path=meta_path,
            timeout=180,
            register_fn=register_fn,
            unregister_fn=unregister_fn,
            label=f"{label} Copy",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        
def encode_and_concat_hybrid(
    slices: list[MediaSlice],
    out_mp4: Path,
    cq: int = 21,
    preset: str = "p1",
    max_inputs_per_pass: int = NVENC_MAX_TRIM_INPUTS,
    nvenc_lock: threading.Lock | None = None,
    register_fn: Callable[[subprocess.Popen], None] | None = None,
    unregister_fn: Callable[[subprocess.Popen], None] | None = None,
    on_batch_progress: Callable[[int, int], None] | None = None,
    label: str = "NVENC Hybrid",
    meta_path: Path | None = None,
    sync_audio: bool = True,
) -> tuple[bool, int, int]:
    """
    Stream-copies already-normalized full-file NVENC `High@L4.1` chunks and re-encodes
    only non-matching (untrimmed) chunks in contiguous runs of <= `max_inputs_per_pass`
    using `concat=n=N:v=1:a=1` so per-chunk A/V deltas align inside each run.
    Returns `(ok, copied_chunk_count, encoded_chunk_count)`.
    """
    if max_inputs_per_pass <= 0:
        raise ValueError(f"max_inputs_per_pass must be > 0, got {max_inputs_per_pass}")
    valid_slices = [sl for sl in slices if sl.duration_sec >= 0.25 and sl.src_mp4.exists()]
    if not valid_slices:
        return False, 0, 0

    audio_rate = probe_audio_sample_rate(valid_slices[0].src_mp4, default_rate=48000)
    specs = [probe_nvenc_stream_spec_cached(sl.src_mp4) for sl in valid_slices]
    all_dims = [
        (sp["width"], sp["height"])
        for sp in specs
        if sp and sp["width"] and sp["height"]
    ]
    if not all_dims:
        return False, 0, 0
    target_dims = max(all_dims, key=lambda d: d[0] * d[1])

    # Classify each slice: full-file NVENC High@L4.1 candidates vs slices needing encode
    is_cand: list[bool] = []
    for sl, sp in zip(valid_slices, specs):
        file_dur = probe_media_duration_cached(sl.src_mp4, default=0.0)
        is_full_file = (
            sl.start_sec <= 0.001
            and file_dur > 0.0
            and abs(sl.duration_sec - file_dur) <= 0.15
        )
        is_cand.append(
            is_full_file
            and _is_nvenc_passthrough_candidate(sl.src_mp4, sp, target_dims, audio_rate)
        )

    # If nothing is reusable, delegate directly to the standard batched encoder
    if not any(is_cand):
        ok = encode_and_concat_slices(
            valid_slices,
            out_mp4,
            cq=cq,
            preset=preset,
            max_inputs_per_pass=max_inputs_per_pass,
            nvenc_lock=nvenc_lock,
            register_fn=register_fn,
            unregister_fn=unregister_fn,
            on_batch_progress=on_batch_progress,
            label=label,
            meta_path=meta_path,
        )
        return ok, 0, (len(valid_slices) if ok else 0)

    tmp_dir = out_mp4.parent / f".hybrid_{out_mp4.stem}_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    staged_items: list[tuple[str, object, int]] = []
    pending_run: list[MediaSlice] = []
    run_num = 0
    first_encoded_path: Path | None = None

    def _flush_pending_run() -> bool:
        nonlocal run_num, first_encoded_path
        while pending_run:
            grp = pending_run[:max_inputs_per_pass]
            del pending_run[:max_inputs_per_pass]
            run_num += 1
            if on_batch_progress is not None:
                on_batch_progress(run_num, len(grp))
            sub_mp4 = tmp_dir / f"run_{run_num:03d}.mp4"
            if not encode_slice_group(
                grp,
                sub_mp4,
                audio_rate=audio_rate,
                cq=cq,
                preset=preset,
                nvenc_lock=nvenc_lock,
                register_fn=register_fn,
                unregister_fn=unregister_fn,
                label=label,
                target_dims=target_dims,
            ):
                return False
            if first_encoded_path is None:
                first_encoded_path = sub_mp4
            staged_items.append(("encoded", sub_mp4, len(grp)))
        return True

    try:
        for sl, sp, cand in zip(valid_slices, specs, is_cand):
            if cand:
                if not _flush_pending_run():
                    return False, 0, 0
                staged_items.append(("copy", (sl, sp), 1))
            else:
                pending_run.append(sl)
        if not _flush_pending_run():
            return False, 0, 0

        check_a_extra = not sync_audio
        if first_encoded_path is not None:
            ref_spec = probe_nvenc_stream_spec(first_encoded_path)
        else:
            copy_specs = [payload[1] for _, payload, _ in staged_items]
            if copy_specs and all(
                _specs_avcc_compatible(sp, copy_specs[0], check_audio_extradata=check_a_extra)
                for sp in copy_specs[1:]
            ):
                ref_spec = copy_specs[0]
            else:
                ok = encode_and_concat_slices(
                    valid_slices,
                    out_mp4,
                    cq=cq,
                    preset=preset,
                    max_inputs_per_pass=max_inputs_per_pass,
                    nvenc_lock=nvenc_lock,
                    register_fn=register_fn,
                    unregister_fn=unregister_fn,
                    on_batch_progress=on_batch_progress,
                    label=label,
                    meta_path=meta_path,
                )
                return ok, 0, (len(valid_slices) if ok else 0)

        # Verify every pass-through candidate matches `ref_spec` (incl. raw avcC SPS/PPS)
        final_parts: list[Path] = []
        fix_buffer: list[MediaSlice] = []
        fix_num = 0
        copied_chunks = 0
        encoded_chunks = sum(cnt for kind, _, cnt in staged_items if kind == "encoded")

        def _flush_fixes() -> bool:
            nonlocal fix_num, encoded_chunks
            while fix_buffer:
                grp = fix_buffer[:max_inputs_per_pass]
                del fix_buffer[:max_inputs_per_pass]
                fix_num += 1
                fix_mp4 = tmp_dir / f"fix_{fix_num:03d}.mp4"
                if not encode_slice_group(
                    grp,
                    fix_mp4,
                    audio_rate=audio_rate,
                    cq=cq,
                    preset=preset,
                    nvenc_lock=nvenc_lock,
                    register_fn=register_fn,
                    unregister_fn=unregister_fn,
                    label=f"{label} Fix",
                    target_dims=target_dims,
                ):
                    return False
                final_parts.append(fix_mp4)
                encoded_chunks += len(grp)
            return True

        for kind, payload, _ in staged_items:
            if kind == "encoded":
                if not _flush_fixes():
                    return False, 0, 0
                final_parts.append(payload)  # type: ignore[arg-type]
            else:
                sl_obj, cand_spec = payload  # type: ignore[misc]
                if ref_spec is not None and _specs_avcc_compatible(
                    cand_spec, ref_spec, check_audio_extradata=check_a_extra
                ):
                    if not _flush_fixes():
                        return False, 0, 0
                    final_parts.append(sl_obj.src_mp4)
                    copied_chunks += 1
                else:
                    print(f"[{label}] Re-encoding {sl_obj.src_mp4.name} (avcC/stream spec mismatch)")
                    fix_buffer.append(sl_obj)

        if not _flush_fixes():
            return False, 0, 0

        ok = concat_files_copy(
            final_parts,
            out_mp4,
            meta_path=meta_path,
            timeout=300,
            register_fn=register_fn,
            unregister_fn=unregister_fn,
            label=f"{label} Stitch",
            sync_audio=(sync_audio and len(final_parts) > 1),
            audio_rate=audio_rate,
        )
        return (ok, copied_chunks, encoded_chunks) if ok else (False, 0, 0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)