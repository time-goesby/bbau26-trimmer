"""Optional YouTube live-edge & DVR capture side script feeding into trimmer.py."""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from media_utils import (
    ACTOR_TRIM_DIR,
    AD_TRIM_DIR,
    CHUNK_DIR,
    CORRUPT_DIR,
    FFMPEG_INGEST_BIN,
    MUTE_DIR,
    TRIM_DIR,
    probe_media_duration_cached,
    probe_stream_signature_cached,
    run_managed_subprocess,
)
import trimmer
from trimmer import (
    SILENCE_DURATION_REGEX,
    _close_open_pipes,
    _start_stderr_reader,
    _stop_ffmpeg_gracefully,
    _stop_process_cleanly,
    backlog_15min_worker,
    backlog_ready_event,
    recent_transcript_texts,
    register_process,
    shutdown_event,
    state_lock,
    stats,
    unregister_process,
)

STREAM_URL = os.getenv("BBAU_STREAM_URL", "").strip()
EXPIRE_REGEX = re.compile(r"(?:/expire/|[?&]expire=)(\d+)")
DVR_START_BEHIND_REGEX = re.compile(
    r"DVR start for format\s+\S+:\s+sq\s+\d+/\d+\s+\(~?(\d+)s behind live head(?:\s+[^)]*)?\)"
)
DVR_EARLIEST_HOURS_REGEX = re.compile(
    r"Earliest available segment for format\s+\S+:\s+sq\s+\d+\s+\(~?(\d+(?:\.\d+)?)h ago\)"
)
DVR_STAGE_DIR = CHUNK_DIR / ".dvr_stage"
_FFMPEG_INPUT_TQS_SUPPORTED: bool | None = None


@dataclass
class LiveFlags:
    url: str = ""
    live_from_start: bool = False
    from_start_duration: str | None = None
    to_end_duration: str | None = None
    explicit_no_live_from_start: bool = False
    backlog_only: bool = False
    cookies: str | None = None
    cookies_from_browser: str | None = None


pipeline_flags = LiveFlags()


def _ytdlp_auth_args() -> list[str]:
    if pipeline_flags.cookies:
        return ["--cookies", str(Path(pipeline_flags.cookies).resolve())]
    if pipeline_flags.cookies_from_browser:
        return ["--cookies-from-browser", pipeline_flags.cookies_from_browser]
    return []


def _normalize_pipeline_argv(argv: list[str] | None) -> list[str] | None:
    """
    Rewrites `--from-start-duration -1h` / `--to-end-duration -1h` into `--flag=value`
    before `argparse` runs so negative relative offsets are not misread as CLI options.
    """
    if argv is None:
        return None
    normalized: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("--from-start-duration", "--to-end-duration") and (i + 1) < len(argv):
            normalized.append(f"{tok}={argv[i + 1]}")
            i += 2
            continue
        normalized.append(tok)
        i += 1
    return normalized


def parse_dvr_time_spec(
    spec: str | None,
    reference_dt: datetime,
    allow_future: bool = False,
) -> tuple[datetime | None, int | None]:
    """
    Parses DVR `--from-start-duration` / `--to-end-duration` identically to yt-dlp's
    `_parse_time_arg` and returns `(resolved_local_dt, seconds_behind_reference)`.
    Returns `(None, None)` if `spec` is None or unrecognized.
    """
    if spec is None:
        return None, None
    raw = str(spec).strip()
    if not raw:
        return None, None

    if re.fullmatch(r"-?\d+", raw):
        secs = int(raw)
        if not allow_future:
            secs = max(0, secs)
        return reference_dt - timedelta(seconds=secs), secs

    m_rel = re.fullmatch(r"(?i)(-?\d+(?:\.\d+)?)\s*([smhd])", raw)
    if m_rel:
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[m_rel.group(2).lower()]
        secs = int(float(m_rel.group(1)) * mult)
        if not allow_future:
            secs = max(0, secs)
        return reference_dt - timedelta(seconds=secs), secs

    if ":" in raw and not any(c in raw for c in "/_ "):
        neg = raw.startswith("-")
        dur_str = raw[1:].strip() if neg else raw
        m_hms = re.fullmatch(r"(\d+):(\d{1,2})(?::(\d{1,2}))?", dur_str)
        if m_hms:
            parts = [int(p) for p in m_hms.groups() if p is not None]
            if len(parts) == 3:
                dur_secs = parts[0] * 3600 + parts[1] * 60 + parts[2]
            else:
                dur_secs = parts[0] * 60 + parts[1]
            secs = -dur_secs if neg else dur_secs
            if not allow_future:
                secs = max(0, secs)
            return reference_dt - timedelta(seconds=secs), secs

    if re.fullmatch(r"\d{8}_\d{4}(?:\d{2})?", raw):
        compact_fmt = "%d%m%Y_%H%M%S" if len(raw) == 15 else "%d%m%Y_%H%M"
        try:
            parsed_dt = datetime.strptime(raw, compact_fmt)
            diff_secs = int(reference_dt.timestamp() - parsed_dt.timestamp())
            if not allow_future and diff_secs < 0:
                return reference_dt, 0
            return parsed_dt, diff_secs
        except ValueError:
            return None, None

    dt_val = re.sub(r"(?i)\s+(am|pm)$", r"\1", raw).upper()
    for fmt in (
        "%d/%m/%Y %I:%M:%S%p",
        "%d/%m/%Y %I:%M%p",
        "%d/%m/%Y %I%p",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
    ):
        try:
            parsed_dt = datetime.strptime(dt_val, fmt)
            diff_secs = int(reference_dt.timestamp() - parsed_dt.timestamp())
            if not allow_future and diff_secs < 0:
                return reference_dt, 0
            return parsed_dt, diff_secs
        except ValueError:
            continue

    return None, None


def format_ytdlp_dvr_dt(dt_val: datetime) -> str:
    return dt_val.strftime("%d/%m/%Y %H:%M:%S")


class StreamURLManager:
    """Caches YouTube live-edge stream URLs, tracks token expiry, and serializes refreshes."""

    def __init__(self, youtube_url: str, cooldown_sec: int = 20, refresh_lead_sec: int = 600):
        self.youtube_url = youtube_url
        self.cooldown_sec = cooldown_sec
        self.refresh_lead_sec = refresh_lead_sec
        self._lock = threading.Lock()
        self._audio_url: str | None = None
        self._video_url: str | None = None
        self._last_refresh = 0.0
        self._expires_at_epoch: float = 0.0

    @staticmethod
    def _parse_expire_epoch(urls: tuple[str, str], fallback_seconds: int = 18000) -> float:
        expiries: list[float] = []
        for u in urls:
            m = EXPIRE_REGEX.search(u)
            if m:
                try:
                    expiries.append(float(m.group(1)))
                except ValueError:
                    continue
        if expiries:
            return min(expiries)
        # Fallback if /expire/<ts> or ?expire=<ts> is absent: ~5 hours from extraction
        return time.time() + float(fallback_seconds)

    def is_expiring_soon(self, buffer_sec: int | None = None) -> bool:
        lead = self.refresh_lead_sec if buffer_sec is None else buffer_sec
        with self._lock:
            if not self._expires_at_epoch:
                return False
            return time.time() >= (self._expires_at_epoch - lead)

    def get_urls(self, force_refresh: bool = False) -> tuple[str, str]:
        with self._lock:
            now_mono = time.monotonic()
            now_epoch = time.time()
            expiring = bool(self._expires_at_epoch) and (now_epoch >= (self._expires_at_epoch - self.refresh_lead_sec))

            if (
                not force_refresh
                and not expiring
                and self._audio_url
                and self._video_url
                and (now_mono - self._last_refresh) < 14400  # 4h soft TTL
            ):
                return self._audio_url, self._video_url

            if (
                force_refresh
                and not expiring
                and self._audio_url
                and self._video_url
                and (now_mono - self._last_refresh) < self.cooldown_sec
            ):
                return self._audio_url, self._video_url

            audio_url, video_url = self._extract_urls()
            self._audio_url = audio_url
            self._video_url = video_url
            self._last_refresh = time.monotonic()
            self._expires_at_epoch = self._parse_expire_epoch((audio_url, video_url))
            rem_min = max(0.0, (self._expires_at_epoch - time.time()) / 60.0)
            print(f"[yt-dlp] Stream token expires in ~{rem_min:.1f} min.")
            return audio_url, video_url

    def _extract_urls(self) -> tuple[str, str]:
        print("[yt-dlp] Extracting direct stream manifests (--no-live-from-start)...")
        format_specs = [
            "270+234",  # 1080p HLS (video + audio)
            "232+234",  # 720p HLS (video + audio)
            "bestvideo[ext=mp4]/bestvideo+bestaudio[ext=m4a]/bestaudio",
            "best[protocol^=m3u8]/best",  # Muxed HLS fallback
        ]

        last_err = None
        for fmt in format_specs:
            try:
                cmd = [
                    "yt-dlp",
                    *_ytdlp_auth_args(),
                    "--no-live-from-start",
                    "-f", fmt,
                    "-g",
                    self.youtube_url,
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
                lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
                if len(lines) >= 2:
                    video_url, audio_url = lines[0], lines[1]
                elif len(lines) == 1:
                    video_url = audio_url = lines[0]
                else:
                    raise RuntimeError(f"No stream URLs returned for {fmt}")
                print(f"[yt-dlp] Acquired stream URLs ({fmt}).")
                return audio_url, video_url
            except Exception as e:
                last_err = e
                print(f"[yt-dlp Warning] Format '{fmt}' failed: {e}")

        raise RuntimeError(f"All yt-dlp format extractions failed: {last_err}")


class _TcpPipeRelay:
    """
    Streams bytes from an upstream subprocess stdout (`yt-dlp -o -`) over a localhost TCP
    loopback socket so FFmpeg can ingest concurrent separate video & audio pipes cross-platform.
    """

    def __init__(self, name: str):
        self.name = name
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(1)
        self._srv.settimeout(0.5)
        self.port = self._srv.getsockname()[1]
        self.tcp_url = f"tcp://127.0.0.1:{self.port}"
        self._stop = threading.Event()
        self._conn_lock = threading.Lock()
        self._conn: socket.socket | None = None
        self._ever_connected = False
        self._thread: threading.Thread | None = None
        self.bytes_sent = 0
        self.error: str | None = None

    def start(self, src_stream) -> None:
        def _run() -> None:
            conn: socket.socket | None = None
            try:
                while not self._stop.is_set():
                    with self._conn_lock:
                        srv = self._srv
                    if srv is None:
                        break
                    try:
                        accepted, _ = srv.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    accepted.settimeout(None)
                    try:
                        accepted.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except Exception:
                        pass
                    with self._conn_lock:
                        if self._stop.is_set():
                            try:
                                accepted.close()
                            except Exception:
                                pass
                            return
                        self._conn = accepted
                        self._ever_connected = True
                        conn = accepted
                    break

                if conn is None or src_stream is None:
                    return
                while not self._stop.is_set():
                    if getattr(src_stream, "closed", False):
                        break
                    data = src_stream.read1(65536) if hasattr(src_stream, "read1") else src_stream.read(65536)
                    if not data:
                        break
                    if self._stop.is_set():
                        break
                    conn.sendall(data)
                    self.bytes_sent += len(data)
            except Exception as e:
                if not self._stop.is_set() and not getattr(src_stream, "closed", False):
                    self.error = str(e)
            finally:
                with self._conn_lock:
                    active_conn = self._conn
                    self._conn = None
                if active_conn is not None:
                    try:
                        active_conn.shutdown(socket.SHUT_WR)
                    except Exception:
                        pass
                    try:
                        active_conn.close()
                    except Exception:
                        pass
                _close_open_pipes(src_stream)
                self._close_server()

        self._thread = threading.Thread(target=_run, name=f"dvr_relay_{self.name}", daemon=True)
        self._thread.start()

    def _close_server(self) -> None:
        with self._conn_lock:
            srv = self._srv
            self._srv = None
        if srv is not None:
            try:
                srv.close()
            except Exception:
                pass

    def wait_drain(self, timeout: float = 3.0, abort_if_unconnected: bool = False) -> None:
        if self._thread is not None:
            if abort_if_unconnected:
                with self._conn_lock:
                    ever_connected = self._ever_connected
                if not ever_connected:
                    self._stop.set()
                    self._close_server()
            self._thread.join(timeout=timeout)

    def stop(self) -> None:
        self._stop.set()
        self._close_server()
        with self._conn_lock:
            active_conn = self._conn
            self._conn = None
        if active_conn is not None:
            try:
                active_conn.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                active_conn.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)


@dataclass
class DvrStreamPlan:
    dual: bool
    vid_fmt: str | None = None
    aud_fmt: str | None = None
    mux_fmt: str | None = None
    needs_adtstoasc: bool = False
    live_start_dt: datetime | None = None


def _select_dvr_formats_from_info(info: dict) -> DvrStreamPlan:
    formats = info.get("formats") or []
    ts_epoch = info.get("release_timestamp") or info.get("timestamp")
    live_start_dt = datetime.fromtimestamp(float(ts_epoch)) if ts_epoch else None

    by_id: dict[str, dict] = {}
    for f in formats:
        fid = f.get("format_id")
        if not fid:
            continue
        fid = str(fid)
        existing = by_id.get(fid)
        if existing is None or (
            f.get("protocol") == "http_dash_segments_generator"
            and existing.get("protocol") != "http_dash_segments_generator"
        ):
            by_id[fid] = f

    vid_choice = None
    for require_dvr_gen in (True, False):
        for preferred_vid in ("137", "136", "135", "134"):
            cand = by_id.get(preferred_vid)
            if not cand or cand.get("vcodec") in (None, "none"):
                continue
            if require_dvr_gen and cand.get("protocol") != "http_dash_segments_generator":
                continue
            vid_choice = cand
            break
        if vid_choice is not None:
            break
    if vid_choice is None:
        vid_cands = [
            f for f in formats
            if f.get("format_id")
            and f.get("vcodec") not in (None, "none")
            and f.get("acodec") in (None, "none")
            and (f.get("height") or 0) <= 1080
        ]
        if vid_cands:
            vid_cands.sort(
                key=lambda f: (
                    1 if f.get("protocol") == "http_dash_segments_generator" else 0,
                    1 if str(f.get("vcodec", "")).startswith("avc1") else 0,
                    f.get("height") or 0,
                    f.get("tbr") or 0,
                ),
                reverse=True,
            )
            vid_choice = vid_cands[0]

    aud_choice = None
    for require_dvr_gen in (True, False):
        for preferred_aud in ("140", "139"):
            cand = by_id.get(preferred_aud)
            if not cand or cand.get("acodec") in (None, "none"):
                continue
            if require_dvr_gen and cand.get("protocol") != "http_dash_segments_generator":
                continue
            aud_choice = cand
            break
        if aud_choice is not None:
            break
    if aud_choice is None:
        aud_cands = [
            f for f in formats
            if f.get("format_id")
            and f.get("acodec") not in (None, "none")
            and f.get("vcodec") in (None, "none")
        ]
        if aud_cands:
            aud_cands.sort(
                key=lambda f: (
                    1 if f.get("protocol") == "http_dash_segments_generator" else 0,
                    1 if f.get("ext") in ("m4a", "mp4") else 0,
                    f.get("abr") or f.get("tbr") or 0,
                ),
                reverse=True,
            )
            aud_choice = aud_cands[0]

    if vid_choice and aud_choice:
        aud_proto = str(aud_choice.get("protocol") or "")
        aud_ext = str(aud_choice.get("ext") or "")
        needs_adtstoasc = (
            "m3u8" in aud_proto
            and aud_ext not in ("m4a", "mp4")
            and aud_proto != "http_dash_segments_generator"
        )
        return DvrStreamPlan(
            dual=True,
            vid_fmt=str(vid_choice["format_id"]),
            aud_fmt=str(aud_choice["format_id"]),
            needs_adtstoasc=needs_adtstoasc,
            live_start_dt=live_start_dt,
        )

    mux_cands = [
        f for f in formats
        if f.get("format_id")
        and f.get("vcodec") not in (None, "none")
        and f.get("acodec") not in (None, "none")
    ]
    if mux_cands:
        #mux_cands.sort(key=lambda f: (f.get("height") or 0, f.get("tbr") or 0), reverse=True)
        #mux_choice = mux_cands[0]
        #mux_proto = str(mux_choice.get("protocol") or "")
        #mux_ext = str(mux_choice.get("ext") or "")
        #return DvrStreamPlan(
        #    dual=False,
        #    mux_fmt=str(mux_choice["format_id"]),
        #    needs_adtstoasc=("m3u8" in mux_proto and mux_ext not in ("m4a", "mp4")),
        #    live_start_dt=live_start_dt,
        mux_cands.sort(
            key=lambda f: (
                1 if f.get("protocol") == "http_dash_segments_generator" else 0,
                f.get("height") or 0,
                f.get("tbr") or 0,
            ),
            reverse=True,
        )
        mux_choice = mux_cands[0]
        mux_proto = str(mux_choice.get("protocol") or "")
        mux_ext = str(mux_choice.get("ext") or "")
        #    dual=True, vid_fmt="137/136/bv*[ext=mp4]/bv*", aud_fmt="140/ba[ext=m4a]/ba", needs_adtstoasc=False, live_start_dt=live_start_dt
        return DvrStreamPlan(
            dual=False, 
            mux_fmt=str(mux_choice["format_id"]),
            needs_adtstoasc=(
                "m3u8" in mux_proto
                and mux_ext not in ("m4a", "mp4")
                and mux_proto != "http_dash_segments_generator"
            ),
            live_start_dt=live_start_dt,
        )
    raise RuntimeError("No usable video/audio formats found in stream info")


def _resolve_dvr_stream_plan(youtube_url: str) -> DvrStreamPlan:
    cmd = [
        "yt-dlp",
        *_ytdlp_auth_args(),
        "--live-from-start",
        "--dump-single-json",
        "--no-warnings",
        "--skip-download",
        youtube_url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=45)
        info = json.loads(res.stdout)
        plan = _select_dvr_formats_from_info(info)
        if plan.dual:
            print(f"[Chunker DVR] Resolved dual DASH formats: video={plan.vid_fmt}, audio={plan.aud_fmt}")
        else:
            print(f"[Chunker DVR] Resolved muxed format: {plan.mux_fmt}")
        return plan
    except Exception as e:
        print(f"[Chunker DVR Warning] Metadata probe failed ({e}); defaulting to 137/136 + 140 dual pipe.")
        return DvrStreamPlan(
            dual=True,
            vid_fmt="137/136/bv*[ext=mp4]/bv*",
            aud_fmt="140/ba[ext=m4a]/ba",
            needs_adtstoasc=False,
            live_start_dt=None,
        )


def _build_ytdlp_dvr_cmd(
    fmt_spec: str,
    from_start_arg: str | None = None,
    to_end_arg: str | None = None,
    youtube_url: str | None = None,
) -> list[str]:
    target_url = youtube_url or url_manager.youtube_url or STREAM_URL
    cmd = [
        "yt-dlp",
        *_ytdlp_auth_args(),
        "--live-from-start",
        "--no-part",
        "--newline",
    ]
    if from_start_arg:
        cmd.append(f"--from-start-duration={from_start_arg}")
    if to_end_arg:
        cmd.append(f"--to-end-duration={to_end_arg}")
    cmd += [
        "-f", fmt_spec,
        "-o", "-",
        target_url,
    ]
    return cmd


def _drain_stderr_queues(
    queues: list[tuple[queue.Queue[str | None], bool]],
    stage_state: dict | None = None,
) -> list[str]:
    """
    Drains all active stderr queues non-blockingly so buffers never leak RAM.
    Calibrates `stage_state["observed_behind_sec"]` and its capture timestamp
    from yt-dlp DVR start messages, and flags YouTube bot challenges.
    Returns any raw FFmpeg lines captured from queues marked `is_ffmpeg=True`.
    """
    ffmpeg_lines: list[str] = []
    for q, is_ffmpeg in queues:
        while True:
            try:
                line = q.get_nowait()
            except queue.Empty:
                break
            if line is None:
                continue
            if is_ffmpeg:
                if "Found duplicated MOOV Atom. Skipped it" not in line:
                    ffmpeg_lines.append(line)
                continue

            if stage_state is not None:
                if "sign in to confirm" in line.lower():
                    stage_state["bot_blocked"] = True
                m_sec = DVR_START_BEHIND_REGEX.search(line)
                if m_sec:
                    stage_state["observed_behind_sec"] = float(m_sec.group(1))
                    stage_state["observed_behind_at"] = datetime.now()
                else:
                    m_hr = DVR_EARLIEST_HOURS_REGEX.search(line)
                    if m_hr and stage_state.get("observed_behind_sec") is None:
                        stage_state["observed_behind_sec"] = float(m_hr.group(1)) * 3600.0
                        stage_state["observed_behind_at"] = datetime.now()

            if not re.match(r"^\[(?:yt-dlp[^\]]*)\]\s+\[download\]\s+\d", line):
                print(line)
    return ffmpeg_lines


def _clear_dvr_stage_dir(stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for leftover in stage_dir.glob("part_*"):
        leftover.unlink(missing_ok=True)
    for sync_file in stage_dir.glob("dvr_sync.json*"):
        sync_file.unlink(missing_ok=True)


def _remux_ts_to_mp4(ts_path: Path, out_mp4: Path, timeout: float = 60.0) -> bool:
    """Remuxes a closed MPEG-TS staging segment into a faststart MP4 via lossless stream copy."""
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.stem}.remux.tmp.mp4")
    copy_cmd = [
        FFMPEG_INGEST_BIN,
        "-y",
        "-nostdin",
        "-loglevel", "error",
        "-i", str(ts_path),
        "-map", "0:v:0?",
        "-map", "0:a:0?",
        "-c", "copy",
        "-bsf:a", "aac_adtstoasc",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    fallback_cmd = [
        FFMPEG_INGEST_BIN,
        "-y",
        "-nostdin",
        "-loglevel", "error",
        "-i", str(ts_path),
        "-map", "0:v:0?",
        "-map", "0:a:0?",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    try:
        rc, err_msg = run_managed_subprocess(
            copy_cmd,
            timeout=timeout,
            register_fn=register_process,
            unregister_fn=unregister_process,
            label="DVR Remux",
        )
        if rc != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size == 0:
            tmp_mp4.unlink(missing_ok=True)
            rc, err_msg2 = run_managed_subprocess(
                fallback_cmd,
                timeout=timeout,
                register_fn=register_process,
                unregister_fn=unregister_process,
                label="DVR Remux Fallback",
            )
            if rc != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size == 0:
                msg = err_msg2 or err_msg
                if msg:
                    print(f"[Chunker DVR Remux Warning] {ts_path.name}: {msg}")
                tmp_mp4.unlink(missing_ok=True)
                return False
        tmp_mp4.replace(out_mp4)
        return True
    except Exception as e:
        print(f"[Chunker DVR Remux Error] {ts_path.name}: {e}")
        tmp_mp4.unlink(missing_ok=True)
        return False
    finally:
        tmp_mp4.unlink(missing_ok=True)


def _promote_dvr_stage(stage_dir: Path, state: dict, final_flush: bool = False) -> int:
    """
    Promotes closed sequential staging segments (`part_000000.mp4`, or `part_*.ts` via remux)
    atomically into `CHUNK_DIR / chunk_YYYYMMDD_HHMMSS.mp4`.
    """
    staged_items = sorted(
        list(stage_dir.glob("part_*.mp4")) + list(stage_dir.glob("part_*.ts")),
        key=lambda p: (p.stem, 0 if p.suffix == ".mp4" else 1),
    )
    if not staged_items:
        return 0

    ready = staged_items if final_flush else staged_items[:-1]
    promoted = 0

    for src_part in ready:
        if not src_part.exists():
            continue
        try:
            st = src_part.stat()
        except FileNotFoundError:
            continue

        if st.st_size == 0:
            src_part.unlink(missing_ok=True)
            continue

        if src_part.suffix == ".mp4":
            candidate_mp4 = stage_dir / f".promote_{src_part.name}"
            try:
                src_part.replace(candidate_mp4)
            except FileNotFoundError:
                continue
        else:
            candidate_mp4 = stage_dir / f"{src_part.stem}.mp4"
            remux_ok = _remux_ts_to_mp4(src_part, candidate_mp4)
            if not remux_ok or not candidate_mp4.exists() or candidate_mp4.stat().st_size == 0:
                candidate_mp4.unlink(missing_ok=True)
                if final_flush:
                    src_part.unlink(missing_ok=True)
                    print(f"[Chunker DVR] Dropped incomplete final stage segment {src_part.name}")
                else:
                    CORRUPT_DIR.mkdir(exist_ok=True)
                    dest_bad = CORRUPT_DIR / f"dvr_stage_{int(time.time())}_{src_part.name}"
                    try:
                        src_part.replace(dest_bad)
                        print(f"[Chunker DVR] Quarantined unremuxable stage segment -> {dest_bad.name}")
                    except Exception:
                        src_part.unlink(missing_ok=True)
                continue
            src_part.unlink(missing_ok=True)

        sig = probe_stream_signature_cached(candidate_mp4)
        if not sig or not isinstance(sig, tuple) or len(sig) < 2 or sig[0] is None or sig[1] is None:
            if final_flush:
                candidate_mp4.unlink(missing_ok=True)
                print(f"[Chunker DVR] Dropped incomplete final stage segment {candidate_mp4.name}")
            else:
                CORRUPT_DIR.mkdir(exist_ok=True)
                dest_bad = CORRUPT_DIR / f"dvr_stage_{int(time.time())}_{candidate_mp4.name}"
                try:
                    candidate_mp4.replace(dest_bad)
                    print(f"[Chunker DVR] Quarantined incomplete stage segment -> {dest_bad.name}")
                except Exception:
                    candidate_mp4.unlink(missing_ok=True)
            continue

        if not state["calibrated"]:
            behind = state.get("observed_behind_sec")
            if behind is not None:
                anchor_now = state.get("observed_behind_at") or datetime.now()
                resume_dt = state.get("resume_from_dt")
                if state["explicit_start"] and resume_dt is not None:
                    req_behind = max(0.0, (anchor_now - resume_dt).total_seconds())
                else:
                    req_behind = state.get("requested_behind_sec")
                if not state["explicit_start"] or (req_behind is not None and abs(behind - req_behind) > 30.0):
                    # `behind` is measured relative to when yt-dlp completed DVR boundary probing
                    elapsed_offset = timedelta(seconds=state.get("uncalibrated_elapsed_sec", 0.0))
                    state["cursor_dt"] = anchor_now - timedelta(seconds=behind) + elapsed_offset
                    state["last_end_dt"] = state["cursor_dt"]
                state["calibrated"] = True

        dur = probe_media_duration_cached(candidate_mp4, default=0.0)
        if dur <= 0.0:
            if final_flush:
                candidate_mp4.unlink(missing_ok=True)
                print(f"[Chunker DVR] Dropped zero-duration final stage segment {candidate_mp4.name}")
            else:
                CORRUPT_DIR.mkdir(exist_ok=True)
                dest_bad = CORRUPT_DIR / f"dvr_stage_{int(time.time())}_{candidate_mp4.name}"
                try:
                    candidate_mp4.replace(dest_bad)
                    print(f"[Chunker DVR] Quarantined zero-duration stage segment -> {dest_bad.name}")
                except Exception:
                    candidate_mp4.unlink(missing_ok=True)
            continue

        dest_dt: datetime = state["cursor_dt"]
        candidate_dt = dest_dt
        while True:
            dest_name = f"chunk_{candidate_dt.strftime('%Y%m%d_%H%M%S')}.mp4"
            if (
                not (CHUNK_DIR / dest_name).exists()
                and not (TRIM_DIR / dest_name).exists()
                and not (MUTE_DIR / dest_name).exists()
                and not (AD_TRIM_DIR / dest_name).exists()
                and not (ACTOR_TRIM_DIR / dest_name).exists()
            ):
                break
            candidate_dt += timedelta(seconds=1)

        try:
            candidate_mp4.replace(CHUNK_DIR / dest_name)
            next_cursor_dt = max(
                dest_dt + timedelta(seconds=dur),
                candidate_dt + timedelta(seconds=1),
            )
            state["cursor_dt"] = next_cursor_dt
            state["last_end_dt"] = next_cursor_dt
            if not state["calibrated"]:
                state["uncalibrated_elapsed_sec"] = state.get("uncalibrated_elapsed_sec", 0.0) + dur
            state["promoted_count"] += 1
            promoted += 1
        except Exception as e:
            print(f"[Chunker DVR Promote Error] {candidate_mp4.name}: {e}")

    return promoted


def _wait_exit_code(proc: subprocess.Popen | None, timeout: float = 5.0) -> int | None:
    if proc is None:
        return None
    if proc.poll() is not None:
        return proc.returncode
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def _reached_dvr_end_bound(
    use_dvr_pipe: bool,
    dvr_fixed_end_dt: datetime | None,
    stage_state: dict | None = None,
    grace_seconds: float = 1.0,
    end_was_future: bool = False,
) -> bool:
    """Return True once captured DVR content reaches `dvr_fixed_end_dt` (or a future live-tail stalls past it)."""
    if not use_dvr_pipe or dvr_fixed_end_dt is None:
        return False
    if stage_state:
        if not stage_state.get("calibrated") and not stage_state.get("explicit_start"):
            return False
        last_end_dt = stage_state.get("last_end_dt")
        promoted_count = stage_state.get("promoted_count", 0)
        if promoted_count > 0 and last_end_dt is not None:
            if last_end_dt >= (dvr_fixed_end_dt - timedelta(seconds=grace_seconds)):
                return True
        if end_was_future and last_end_dt is not None:
            now_dt = datetime.now()
            if (
                now_dt >= (dvr_fixed_end_dt + timedelta(seconds=max(60.0, grace_seconds)))
                and last_end_dt >= (dvr_fixed_end_dt - timedelta(seconds=90))
            ):
                return True
    return False


def _ffmpeg_supports_input_thread_queue_size() -> bool:
    """
    FFmpeg <=7.x uses `-thread_queue_size` as an input demuxer option, whereas FFmpeg 8.x+
    made `thread_queue_size` muxer-only and rejects it before `-i`.
    """
    global _FFMPEG_INPUT_TQS_SUPPORTED
    if _FFMPEG_INPUT_TQS_SUPPORTED is not None:
        return _FFMPEG_INPUT_TQS_SUPPORTED
    try:
        res = subprocess.run(
            [
                FFMPEG_INGEST_BIN,
                "-nostdin",
                "-loglevel", "error",
                "-thread_queue_size", "16",
                "-i", "pipe:0",
                "-f", "null",
                "-",
            ],
            input=b"",
            capture_output=True,
            timeout=5,
        )
        err_text = (res.stderr or b"").decode("utf-8", errors="ignore").lower()
        _FFMPEG_INPUT_TQS_SUPPORTED = ("thread_queue_size" not in err_text)
    except Exception:
        _FFMPEG_INPUT_TQS_SUPPORTED = False
    return _FFMPEG_INPUT_TQS_SUPPORTED


def _stop_dvr_pipeline(
    ytdlp_procs: list[subprocess.Popen],
    relays: list[_TcpPipeRelay],
    proc: subprocess.Popen | None,
    mux_proc: subprocess.Popen | None = None,
    drain_timeout: float = 3.0,
) -> None:
    for yp in ytdlp_procs:
        _stop_process_cleanly(yp, wait_timeout=3.0)
    for r in relays:
        r.wait_drain(timeout=drain_timeout, abort_if_unconnected=True)
    # Stop Stage 1 (`proc`) first so Stage 2 (`mux_proc`) receives clean EOF on pipe:0 and flushes moov
    if proc is not None and proc.poll() is None:
        if _wait_exit_code(proc, timeout=2.0) is None:
            _stop_ffmpeg_gracefully(proc, wait_timeout=8.0)
    if mux_proc is not None and mux_proc.poll() is None:
        if _wait_exit_code(mux_proc, timeout=8.0) is None:
            _stop_ffmpeg_gracefully(mux_proc, wait_timeout=5.0)
    for r in relays:
        r.stop()


def ffmpeg_chunker_worker():
    """
    Chunks stream into 60s MP4s:
    - Live edge (`--no-live-from-start`): resolves direct HLS URLs via `url_manager` and rotates
      cleanly before token expiry to avoid 403s.
    - DVR mode (`--live-from-start`): spawns staggered video & audio `yt-dlp --live-from-start -o -`
      processes bridged via localhost TCP loopback relays into a two-stage FFmpeg pipeline, then
      atomically promotes closed segments to broadcast-timestamped `chunk_YYYYMMDD_HHMMSS.mp4`.
    """
    while not shutdown_event.is_set() and not backlog_ready_event.wait(timeout=1.0):
        pass
    if shutdown_event.is_set():
        return
    segment_pattern = str(CHUNK_DIR / "chunk_%Y%m%d_%H%M%S.mp4")
    backoff = 2

    dvr_initialized = False
    dvr_plan: DvrStreamPlan | None = None
    dvr_resume_from_dt: datetime | None = None
    dvr_fixed_end_dt: datetime | None = None
    dvr_end_was_future = False
    dvr_explicit_start = bool(pipeline_flags.from_start_duration)

    while not shutdown_event.is_set():
        proc = None
        mux_proc = None
        ytdlp_procs: list[subprocess.Popen] = []
        relays: list[_TcpPipeRelay] = []
        stderr_queues: list[tuple[queue.Queue[str | None], bool]] = []
        vid_tmp_dir: Path | None = None
        aud_tmp_dir: Path | None = None
        mux_tmp_dir: Path | None = None
        proactive_rotate = False
        dvr_end_reached = False
        skip_sleep = False
        use_dvr_pipe = pipeline_flags.live_from_start
        stage_state: dict | None = None
        active_url = url_manager.youtube_url or STREAM_URL

        try:
            popen_kwargs: dict = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

            if use_dvr_pipe:
                launch_dt = datetime.now()
                if not dvr_initialized:
                    req_start_dt, _ = parse_dvr_time_spec(
                        pipeline_flags.from_start_duration,
                        launch_dt,
                        allow_future=False,
                    )
                    if req_start_dt is not None:
                        dvr_plan = DvrStreamPlan(
                            dual=True,
                            vid_fmt="137/136/bv*[ext=mp4]/bv*",
                            aud_fmt="140/ba[ext=m4a]/ba",
                            needs_adtstoasc=False,
                            live_start_dt=None,
                        )
                        print(
                            f"[Chunker DVR] Using dual DASH plan (skipping extra metadata probe): "
                            f"vid={dvr_plan.vid_fmt}, aud={dvr_plan.aud_fmt}"
                        )
                        dvr_resume_from_dt = min(req_start_dt, launch_dt)
                        dvr_explicit_start = True
                    else:
                        dvr_plan = _resolve_dvr_stream_plan(active_url)
                        if dvr_plan.live_start_dt is not None:
                            dvr_resume_from_dt = min(dvr_plan.live_start_dt, launch_dt)
                            dvr_explicit_start = True
                        else:
                            dvr_resume_from_dt = None
                            dvr_explicit_start = False

                    dvr_fixed_end_dt, _ = parse_dvr_time_spec(
                        pipeline_flags.to_end_duration,
                        launch_dt,
                        allow_future=True,
                    )
                    dvr_end_was_future = bool(dvr_fixed_end_dt is not None and dvr_fixed_end_dt > launch_dt)
                    dvr_initialized = True

                assert dvr_plan is not None
                if dvr_fixed_end_dt is not None and dvr_resume_from_dt is not None and dvr_explicit_start:
                    if dvr_resume_from_dt >= dvr_fixed_end_dt - timedelta(seconds=2):
                        print("[Chunker DVR] Capture window already completed; stopping DVR capture.")
                        break

                _clear_dvr_stage_dir(DVR_STAGE_DIR)
                stage_pattern = str(DVR_STAGE_DIR / "part_%06d.mp4")

                from_arg = (
                    format_ytdlp_dvr_dt(dvr_resume_from_dt)
                    if (dvr_resume_from_dt is not None and dvr_explicit_start)
                    else pipeline_flags.from_start_duration
                )
                to_arg = (
                    format_ytdlp_dvr_dt(dvr_fixed_end_dt)
                    if dvr_fixed_end_dt is not None
                    else pipeline_flags.to_end_duration
                )
                req_behind_sec = (
                    max(0.0, (launch_dt - dvr_resume_from_dt).total_seconds())
                    if dvr_resume_from_dt is not None
                    else None
                )
                stage_state = {
                    "cursor_dt": dvr_resume_from_dt or launch_dt,
                    "last_end_dt": dvr_resume_from_dt or launch_dt,
                    "resume_from_dt": dvr_resume_from_dt,
                    "calibrated": False,
                    "anchor_now": launch_dt,
                    "explicit_start": dvr_explicit_start or (from_arg is not None),
                    "requested_behind_sec": req_behind_sec,
                    "observed_behind_sec": None,
                    "observed_behind_at": None,
                    "promoted_count": 0,
                    "uncalibrated_elapsed_sec": 0.0,
                    "bot_blocked": False,
                }

                # [1] Pre-segment check BEFORE launching yt-dlp and ffmpeg
                if _reached_dvr_end_bound(
                    use_dvr_pipe, dvr_fixed_end_dt, stage_state, grace_seconds=2.0, end_was_future=dvr_end_was_future
                ):
                    print("[Chunker DVR] Reached --to-end-duration ceiling before next segment; stopping.")
                    break

                ytdlp_kwargs: dict = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE,
                }
                if sys.platform == "win32":
                    ytdlp_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

                if dvr_plan.dual and dvr_plan.vid_fmt and dvr_plan.aud_fmt:
                    vid_cmd = _build_ytdlp_dvr_cmd(
                        dvr_plan.vid_fmt,
                        from_start_arg=from_arg,
                        to_end_arg=to_arg,
                        youtube_url=active_url,
                    )
                    aud_cmd = _build_ytdlp_dvr_cmd(
                        dvr_plan.aud_fmt,
                        from_start_arg=from_arg,
                        to_end_arg=to_arg,
                        youtube_url=active_url,
                    )
                    print(f"[Chunker DVR] Starting dual yt-dlp pipes: vid={dvr_plan.vid_fmt}, aud={dvr_plan.aud_fmt}")

                    vid_tmp_dir = DVR_STAGE_DIR / "_yt_vid"
                    aud_tmp_dir = DVR_STAGE_DIR / "_yt_aud"
                    vid_tmp_dir.mkdir(parents=True, exist_ok=True)
                    aud_tmp_dir.mkdir(parents=True, exist_ok=True)

                    sync_file_path = DVR_STAGE_DIR / "dvr_sync.json"
                    vid_env = dict(os.environ, YTDLP_DVR_SYNC_FILE=str(sync_file_path), YTDLP_DVR_SYNC_ROLE="leader")
                    aud_env = dict(os.environ, YTDLP_DVR_SYNC_FILE=str(sync_file_path), YTDLP_DVR_SYNC_ROLE="follower")

                    vid_kwargs = dict(ytdlp_kwargs, cwd=str(vid_tmp_dir), env=vid_env)
                    aud_kwargs = dict(ytdlp_kwargs, cwd=str(aud_tmp_dir), env=aud_env)

                    ytdlp_vid = subprocess.Popen(vid_cmd, **vid_kwargs)
                    register_process(ytdlp_vid, is_upstream=True)
                    ytdlp_procs.append(ytdlp_vid)
                    stderr_queues.append((_start_stderr_reader(ytdlp_vid, prefix="[yt-dlp VID] "), False))

                    # Stagger follower so VID and AUD do not hit YouTube player API simultaneously
                    shutdown_event.wait(3.0)
                    _drain_stderr_queues(stderr_queues, stage_state=stage_state)
                    if shutdown_event.is_set():
                        break
                    if ytdlp_vid.poll() not in (None, 0):
                        time.sleep(0.15)
                        _drain_stderr_queues(stderr_queues, stage_state=stage_state)
                        raise RuntimeError("yt-dlp VID exited before audio pipe started")

                    ytdlp_aud = subprocess.Popen(aud_cmd, **aud_kwargs)
                    register_process(ytdlp_aud, is_upstream=True)
                    ytdlp_procs.append(ytdlp_aud)
                    stderr_queues.append((_start_stderr_reader(ytdlp_aud, prefix="[yt-dlp AUD] "), False))

                    vid_relay = _TcpPipeRelay("vid")
                    aud_relay = _TcpPipeRelay("aud")
                    relays.extend([vid_relay, aud_relay])

                    tqs_flags = ["-thread_queue_size", "4096"] if _ffmpeg_supports_input_thread_queue_size() else []
                    # Stage 1: preserve shared DASH tfdt PTS (-copyts) into Matroska pipe
                    stage1_cmd = [
                        FFMPEG_INGEST_BIN,
                        "-loglevel", "warning",
                        "-copyts",
                        "-fflags", "+discardcorrupt",
                        *tqs_flags,
                        "-probesize", "5000000",
                        "-analyzeduration", "5000000",
                        "-i", vid_relay.tcp_url,
                        "-fflags", "+discardcorrupt",
                        *tqs_flags,
                        "-probesize", "5000000",
                        "-analyzeduration", "5000000",
                        "-i", aud_relay.tcp_url,
                        "-map", "0:v:0?",
                        "-map", "1:a:0?",
                        "-c:v", "copy",
                        "-c:a", "pcm_s16le",
                        "-ar", "48000",
                        "-ac", "2",
                        "-max_interleave_delta", "10000000",
                        "-f", "matroska",
                        "pipe:1",
                    ]

                    # Stage 2: normalize timestamps, pad/resample audio once, encode AAC, segment to MP4
                    stage2_cmd = [
                        FFMPEG_INGEST_BIN,
                        "-loglevel", "warning",
                        "-i", "pipe:0",
                        "-map", "0:v:0?",
                        "-map", "0:a:0?",
                        "-c:v", "copy",
                        "-c:a", "aac",
                        "-b:a", "128k",
                        "-ar", "48000",
                        "-ac", "2",
                        "-af", "aresample=async=1000:first_pts=0",
                        "-avoid_negative_ts", "make_zero",
                        "-f", "segment",
                        "-segment_time", "60",
                        "-segment_format", "mp4",
                        "-segment_format_options", "movflags=+faststart",
                        "-reset_timestamps", "1",
                        stage_pattern,
                    ]

                    stage1_kwargs = dict(popen_kwargs, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
                    stage2_kwargs = dict(popen_kwargs, stdin=None, stdout=subprocess.DEVNULL)

                    proc = subprocess.Popen(stage1_cmd, **stage1_kwargs)
                    register_process(proc)
                    stage2_kwargs["stdin"] = proc.stdout
                    mux_proc = subprocess.Popen(stage2_cmd, **stage2_kwargs)
                    _close_open_pipes(proc.stdout)
                    register_process(mux_proc)

                    vid_relay.start(ytdlp_vid.stdout)
                    aud_relay.start(ytdlp_aud.stdout)
                else:
                    mux_fmt = dvr_plan.mux_fmt or "best"
                    mux_cmd = _build_ytdlp_dvr_cmd(
                        mux_fmt,
                        from_start_arg=from_arg,
                        to_end_arg=to_arg,
                        youtube_url=active_url,
                    )
                    print(f"[Chunker DVR] Starting single muxed yt-dlp pipe: fmt={mux_fmt}")

                    mux_tmp_dir = DVR_STAGE_DIR / "_yt_mux"
                    mux_tmp_dir.mkdir(parents=True, exist_ok=True)
                    mux_kwargs = dict(ytdlp_kwargs, cwd=str(mux_tmp_dir))

                    ytdlp_mux = subprocess.Popen(mux_cmd, **mux_kwargs)
                    register_process(ytdlp_mux, is_upstream=True)
                    ytdlp_procs.append(ytdlp_mux)
                    stderr_queues.append((_start_stderr_reader(ytdlp_mux, prefix="[yt-dlp DVR] "), False))

                    # Single muxed DVR pipe
                    cmd = [
                        FFMPEG_INGEST_BIN,
                        "-loglevel", "warning",
                        "-fflags", "+genpts",
                        "-i", "pipe:0",
                        "-map", "0:v:0",
                        "-map", "0:a:0?",
                        "-c:v", "copy",
                        "-c:a", "aac",
                        "-b:a", "128k",
                        "-ar", "48000",
                        "-ac", "2",
                        "-af", "aresample=async=1000:first_pts=0",
                        "-avoid_negative_ts", "make_zero",
                        "-f", "segment",
                        "-segment_time", "60",
                        "-segment_format", "mp4",
                        "-segment_format_options", "movflags=+faststart",
                        "-reset_timestamps", "1",
                        stage_pattern,
                    ]
                    popen_kwargs["stdin"] = ytdlp_mux.stdout
                    proc = subprocess.Popen(cmd, **popen_kwargs)
                    _close_open_pipes(ytdlp_mux.stdout)
                    register_process(proc)
            else:
                audio_url, video_url = url_manager.get_urls()
                reconnect_flags = [
                    "-reconnect", "1",
                    "-reconnect_streamed", "1",
                    "-reconnect_delay_max", "5",
                    "-rw_timeout", "15000000",
                ]
                cmd = [
                    FFMPEG_INGEST_BIN,
                    "-loglevel", "warning",
                    "-copyts",
                    *reconnect_flags,
                    "-i", video_url,
                ]
                if audio_url != video_url:
                    cmd += [*reconnect_flags, "-i", audio_url, "-map", "0:v:0", "-map", "1:a:0"]
                else:
                    cmd += ["-map", "0:v:0", "-map", "0:a:0"]

                # Live-edge pipe
                cmd += [
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-avoid_negative_ts", "make_zero",
                    "-f", "segment",
                    "-segment_time", "60",
                    "-segment_format", "mp4",
                    "-segment_format_options", "movflags=+faststart",
                    "-reset_timestamps", "1",
                    "-strftime", "1",
                    "-strftime_mkdir", "1",
                    segment_pattern,
                ]
                popen_kwargs["stdin"] = subprocess.PIPE
                proc = subprocess.Popen(cmd, **popen_kwargs)
                register_process(proc)

            backoff = 2
            ffmpeg_stderr_q = _start_stderr_reader(proc)
            stderr_queues.append((ffmpeg_stderr_q, True))
            if mux_proc is not None:
                mux_stderr_q = _start_stderr_reader(mux_proc, prefix="[Chunker DVR Mux] ")
                stderr_queues.append((mux_stderr_q, True))

            while not shutdown_event.is_set():
                if not use_dvr_pipe and url_manager.is_expiring_soon():
                    proactive_rotate = True
                    print("[Chunker] Stream token nearing expiry; rotating cleanly before 403...")
                    _stop_ffmpeg_gracefully(proc, wait_timeout=10.0)
                    break

                # [2] Active capture check WHILE `proc` is running
                if _reached_dvr_end_bound(
                    use_dvr_pipe, dvr_fixed_end_dt, stage_state, grace_seconds=0.5, end_was_future=dvr_end_was_future
                ):
                    print("[Chunker DVR] Reached --to-end-duration ceiling; stopping capture cleanly.")
                    proactive_rotate = False
                    dvr_end_reached = True
                    _stop_dvr_pipeline(ytdlp_procs, relays, proc, mux_proc=mux_proc, drain_timeout=3.0)
                    break

                ffmpeg_lines = _drain_stderr_queues(stderr_queues, stage_state=stage_state)
                for err_msg in ffmpeg_lines:
                    print(f"[Chunker FFmpeg] {err_msg}")

                if use_dvr_pipe and stage_state is not None:
                    _promote_dvr_stage(DVR_STAGE_DIR, stage_state, final_flush=False)

                if use_dvr_pipe and any(yp.poll() not in (None, 0) for yp in ytdlp_procs):
                    print("[Chunker DVR] Upstream yt-dlp process exited with error; restarting DVR pipe...")
                    _stop_dvr_pipeline(ytdlp_procs, relays, proc, mux_proc=mux_proc, drain_timeout=2.0)
                    break

                if proc.poll() is not None or (mux_proc is not None and mux_proc.poll() is not None):
                    break
                shutdown_event.wait(0.75)

            for err_msg in _drain_stderr_queues(stderr_queues, stage_state=stage_state):
                print(f"[Chunker FFmpeg] {err_msg}")

            if shutdown_event.is_set() or dvr_end_reached:
                if use_dvr_pipe:
                    if not dvr_end_reached:
                        _stop_dvr_pipeline(ytdlp_procs, relays, proc, mux_proc=mux_proc, drain_timeout=3.0)
                    if stage_state is not None:
                        _promote_dvr_stage(DVR_STAGE_DIR, stage_state, final_flush=True)
                else:
                    _stop_ffmpeg_gracefully(proc, wait_timeout=5.0)
                if dvr_end_reached:
                    print("[Chunker DVR] Capture completed cleanly (target end reached).")
                    break
            else:
                if mux_proc is not None:
                    if proc.poll() is None:
                        _stop_ffmpeg_gracefully(proc, wait_timeout=10.0)
                    if mux_proc.poll() is None:
                        if proc.returncode == 0:
                            _wait_exit_code(mux_proc, timeout=15.0)
                        if mux_proc.poll() is None:
                            _stop_ffmpeg_gracefully(mux_proc, wait_timeout=10.0)
                    rc = proc.returncode if proc.returncode not in (0, None) else mux_proc.returncode
                else:
                    if proc.poll() is None:
                        _stop_ffmpeg_gracefully(proc, wait_timeout=10.0)
                    rc = proc.returncode
                if use_dvr_pipe:
                    if rc != 0:
                        for yp in ytdlp_procs:
                            _stop_process_cleanly(yp, wait_timeout=2.0)
                    wait_lim = 5.0
                    yt_rcs = [_wait_exit_code(yp, timeout=wait_lim) for yp in ytdlp_procs]
                    for r in relays:
                        r.stop()
                    for err_msg in _drain_stderr_queues(stderr_queues, stage_state=stage_state):
                        print(f"[Chunker FFmpeg] {err_msg}")
                    if stage_state is not None:
                        _promote_dvr_stage(DVR_STAGE_DIR, stage_state, final_flush=True)
                        if stage_state["promoted_count"] > 0:
                            dvr_resume_from_dt = stage_state["last_end_dt"]
                            dvr_explicit_start = True

                    all_yt_ok = bool(yt_rcs) and all(code == 0 for code in yt_rcs)
                    has_staged_files = any(DVR_STAGE_DIR.glob("part_*.mp4")) or any(DVR_STAGE_DIR.glob("part_*.ts"))
                    empty_bounded = (
                        all_yt_ok
                        and dvr_fixed_end_dt is not None
                        and (
                            (bool(relays) and all(r.bytes_sent == 0 for r in relays))
                            or (not relays and stage_state is not None and stage_state["promoted_count"] == 0 and not has_staged_files)
                        )
                    )
                    if all_yt_ok and (rc == 0 or empty_bounded):
                        print("[Chunker DVR] Capture completed cleanly (target end reached or stream ended).")
                        break
                    if stage_state and stage_state.get("bot_blocked"):
                        backoff = max(backoff, 30)
                        print(
                            f"[Chunker DVR] YouTube bot check triggered (pass --cookies cookies.txt). "
                            f"Cooling down {backoff}s..."
                        )
                    else:
                        print(f"[Chunker DVR] Pipe exited (yt-dlp={yt_rcs}, ffmpeg={rc}). Reconnecting in {backoff}s...")
                elif proactive_rotate:
                    url_manager.get_urls(force_refresh=True)
                    backoff = 2
                    skip_sleep = True
                else:
                    print(f"[Chunker] Process exited ({rc}). Refreshing stream URLs in {backoff}s...")
                    url_manager.get_urls(force_refresh=True)
        except Exception as e:
            if not shutdown_event.is_set():
                if stage_state and stage_state.get("bot_blocked"):
                    backoff = max(backoff, 30)
                    print(
                        f"[Chunker Error] {e} (YouTube bot check; pass --cookies cookies.txt). "
                        f"Cooling down {backoff}s..."
                    )
                else:
                    print(f"[Chunker Error] {e}. Retrying in {backoff}s...")
        finally:
            for yp in ytdlp_procs:
                _stop_process_cleanly(yp, wait_timeout=3.0)
            if (proc is not None and proc.poll() is None) or (mux_proc is not None and mux_proc.poll() is None):
                for r in relays:
                    r.wait_drain(timeout=2.0, abort_if_unconnected=True)
                if proc is not None and proc.poll() is None:
                    _stop_ffmpeg_gracefully(proc, wait_timeout=5.0)
                if mux_proc is not None and mux_proc.poll() is None:
                    if proc is not None and proc.returncode == 0:
                        _wait_exit_code(mux_proc, timeout=5.0)
                    if mux_proc.poll() is None:
                        _stop_ffmpeg_gracefully(mux_proc, wait_timeout=5.0)
            for r in relays:
                r.stop()
            for p_item in (mux_proc, proc):
                if p_item is not None:
                    _close_open_pipes(p_item.stdin, p_item.stdout, p_item.stderr)
                    unregister_process(p_item)
            for yp in ytdlp_procs:
                _close_open_pipes(yp.stdout, yp.stderr)
                unregister_process(yp)
            for tmp_dir in (vid_tmp_dir, aud_tmp_dir, mux_tmp_dir):
                if tmp_dir is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            if use_dvr_pipe and stage_state is not None and stage_state["promoted_count"] > 0:
                dvr_resume_from_dt = stage_state["last_end_dt"]
                dvr_explicit_start = True

        if not shutdown_event.is_set() and not skip_sleep:
            shutdown_event.wait(max(2, backoff))
            max_backoff = 60 if (stage_state and stage_state.get("bot_blocked")) else 30
            backoff = min(backoff * 2, max_backoff)


def handle_silence_line(decoded: str):
    """Parses a single ffmpeg silencedetect stderr line and logs live/DVR mute stats."""
    if "silence_start" in decoded:
        with state_lock:
            stats["mute_count"] += 1
            stats["active_state"] = "MUTE"
            recent_lines = list(recent_transcript_texts)
        context_str = (
            " | Last transcribed: " + " ".join(recent_lines)
            if recent_lines
            else " | Last transcribed: [None yet]"
        )
        print(f"[Tracker] [CENSOR MUTE START] Production mute (10s+) triggered!{context_str}")

    elif "silence_end" in decoded:
        dur_match = SILENCE_DURATION_REGEX.search(decoded)
        dur_sec = float(dur_match.group(1)) if dur_match else 0.0
        with state_lock:
            stats["mute_seconds"] = round(stats["mute_seconds"] + dur_sec, 1)
            if stats["active_state"] == "MUTE":
                stats["active_state"] = "LIVE_HOUSE"
        print(f"[Tracker] [CENSOR MUTE END] Audio restored ({dur_sec:.1f}s).")


def ffmpeg_audio_worker():
    """Monitors live-edge OR DVR backlog audio for prolonged digital silence (10s+)."""
    while not shutdown_event.is_set() and not backlog_ready_event.wait(timeout=1.0):
        pass
    if shutdown_event.is_set():
        return
    backoff = 2
    use_dvr = pipeline_flags.live_from_start

    while not shutdown_event.is_set():
        proc = None
        ytdlp_proc = None
        proactive_rotate = False
        skip_sleep = False
        try:
            if use_dvr:
                yt_cmd = _build_ytdlp_dvr_cmd(
                    "140/ba[ext=m4a]/ba",
                    from_start_arg=pipeline_flags.from_start_duration,
                    to_end_arg=pipeline_flags.to_end_duration,
                    youtube_url=url_manager.youtube_url or STREAM_URL,
                )
                yt_kwargs: dict = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.DEVNULL,
                }
                if sys.platform == "win32":
                    yt_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                ytdlp_proc = subprocess.Popen(yt_cmd, **yt_kwargs)
                register_process(ytdlp_proc, is_upstream=True)

                cmd = [
                    FFMPEG_INGEST_BIN,
                    "-nostdin", "-nostats", "-loglevel", "info", "-threads", "1",
                    "-i", "pipe:0",
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    "-af", "silencedetect=noise=-45dB:d=10.0",
                    "-f", "null", "-",
                ]
                proc = subprocess.Popen(
                    cmd, stdin=ytdlp_proc.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0
                )
                _close_open_pipes(ytdlp_proc.stdout)
                register_process(proc)
            else:
                audio_url, _ = url_manager.get_urls()
                cmd = [
                    FFMPEG_INGEST_BIN,
                    "-nostdin", "-nostats", "-loglevel", "info", "-threads", "1",
                    "-reconnect", "1", "-reconnect_streamed", "1",
                    "-reconnect_delay_max", "5", "-rw_timeout", "15000000",
                    "-i", audio_url,
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    "-af", "silencedetect=noise=-45dB:d=10.0",
                    "-f", "null", "-",
                ]
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)
                register_process(proc)

            backoff = 2
            stderr_q = _start_stderr_reader(proc)

            while not shutdown_event.is_set():
                if not use_dvr and url_manager.is_expiring_soon():
                    proactive_rotate = True
                    print("[Audio Worker] Stream token nearing expiry; restarting cleanly...")
                    _stop_ffmpeg_gracefully(proc, wait_timeout=10.0)
                    break

                try:
                    decoded = stderr_q.get(timeout=1.0)
                except queue.Empty:
                    if proc.poll() is not None:
                        break
                    continue

                if decoded is None:
                    break
                handle_silence_line(decoded)

            if shutdown_event.is_set():
                _stop_process_cleanly(ytdlp_proc, wait_timeout=3.0)
                _stop_ffmpeg_gracefully(proc, wait_timeout=5.0)
            else:
                if proc.poll() is None:
                    _stop_ffmpeg_gracefully(proc, wait_timeout=10.0)
                rc = proc.returncode
                if use_dvr:
                    yt_rc = _wait_exit_code(ytdlp_proc, timeout=5.0)
                    if yt_rc == 0 and rc == 0:
                        print("[Audio Worker] DVR backlog silence scan completed cleanly.")
                        break
                    print(f"[Audio Worker DVR] Exited (yt-dlp={yt_rc}, ffmpeg={rc}). Retrying in {backoff}s...")
                elif proactive_rotate:
                    url_manager.get_urls(force_refresh=True)
                    backoff = 2
                    skip_sleep = True
                else:
                    print(f"[Audio Worker] Exited ({rc}). Refreshing URLs & restarting in {backoff}s...")
                    url_manager.get_urls(force_refresh=True)
        except Exception as e:
            if not shutdown_event.is_set():
                print(f"[Audio Worker Error] {e}. Retrying in {backoff}s...")
        finally:
            _stop_process_cleanly(ytdlp_proc, wait_timeout=3.0)
            if proc is not None:
                _stop_ffmpeg_gracefully(proc, wait_timeout=5.0)
                _close_open_pipes(proc.stdin, proc.stdout, proc.stderr)
                unregister_process(proc)
            if ytdlp_proc is not None:
                _close_open_pipes(ytdlp_proc.stdout, ytdlp_proc.stderr)
                unregister_process(ytdlp_proc)

        if not shutdown_event.is_set() and not skip_sleep:
            shutdown_event.wait(backoff)
            backoff = min(backoff * 2, 30)

url_manager = StreamURLManager(STREAM_URL)


def parse_live_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Optional YouTube live/DVR stream capture feeding into trimmer.py."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=STREAM_URL,
        help="YouTube live stream URL (or set BBAU_STREAM_URL env var).",
    )
    parser.add_argument(
        "--live-from-start",
        dest="live_from_start",
        action="store_true",
        default=None,
        help="Capture from the start of the DVR window instead of the live edge.",
    )
    parser.add_argument(
        "--no-live-from-start",
        dest="live_from_start",
        action="store_false",
        help="Capture from the live edge (default).",
    )
    parser.add_argument(
        "--from-start-duration",
        dest="from_start_duration",
        type=str,
        default=None,
        metavar="SPEC",
        help="DVR start offset (for DVR-patched yt-dlp builds).",
    )
    parser.add_argument(
        "--to-end-duration",
        dest="to_end_duration",
        type=str,
        default=None,
        metavar="SPEC",
        help="DVR stop offset (for DVR-patched yt-dlp builds).",
    )
    parser.add_argument(
        "--backlog-wait-process",
        dest="backlog_wait_process",
        action="store_true",
        help="Wait until backlogged chunks finish processing before starting live/DVR download.",
    )
    parser.add_argument(
        "--backlog-only",
        dest="backlog_only",
        action="store_true",
        help="Process --backlog-dir only without starting YouTube capture (same as running trimmer.py).",
    )
    parser.add_argument(
        "--cookies",
        dest="cookies",
        type=str,
        default=os.getenv("BBAU_COOKIES"),
        metavar="FILE",
        help="Path to Netscape cookies.txt passed to yt-dlp.",
    )
    parser.add_argument(
        "--cookies-from-browser",
        dest="cookies_from_browser",
        type=str,
        default=os.getenv("BBAU_COOKIES_FROM_BROWSER"),
        metavar="BROWSER",
        help="Browser spec passed to yt-dlp (e.g. firefox, chrome).",
    )
    trimmer.add_trimmer_args(parser, include_positional_input=False)
    return parser.parse_known_args(_normalize_pipeline_argv(argv))


def run_cli(argv: list[str] | None = None) -> int:
    global STREAM_URL
    args, unknown = parse_live_args(argv)
    if unknown:
        print(f"[Config Warning] Ignoring unrecognized arguments: {' '.join(unknown)}")

    from_start = args.from_start_duration.strip() if args.from_start_duration else None
    to_end = args.to_end_duration.strip() if args.to_end_duration else None
    explicit_no = args.live_from_start is False
    live_from_start = True if (args.live_from_start is None and (from_start or to_end)) else bool(args.live_from_start)

    pipeline_flags.url = (args.url or "").strip()
    pipeline_flags.live_from_start = live_from_start
    pipeline_flags.from_start_duration = from_start
    pipeline_flags.to_end_duration = to_end
    pipeline_flags.explicit_no_live_from_start = explicit_no
    pipeline_flags.backlog_only = bool(args.backlog_only)
    pipeline_flags.cookies = args.cookies.strip() if args.cookies else None
    pipeline_flags.cookies_from_browser = (
        args.cookies_from_browser.strip() if args.cookies_from_browser else None
    )

    if not pipeline_flags.backlog_only and not pipeline_flags.url:
        raise SystemExit("Error: pass --url <YOUTUBE_LIVE_URL> (or set BBAU_STREAM_URL), or use trimmer.py for offline files.")

    STREAM_URL = pipeline_flags.url
    url_manager.youtube_url = pipeline_flags.url

    trimmer.apply_pipeline_flags(args, emit_notices=True, force=True)
    trimmer.pipeline_flags.live_audio_monitor_active = (
        not pipeline_flags.backlog_only and not pipeline_flags.live_from_start
    )
    trimmer.pipeline_flags.chunk_settle_sec = (
        2.0 if pipeline_flags.backlog_only else (8.0 if pipeline_flags.live_from_start else 25.0)
    )
    if pipeline_flags.live_from_start and pipeline_flags.from_start_duration:
        cutoff_dt, _ = parse_dvr_time_spec(
            pipeline_flags.from_start_duration, datetime.now(), allow_future=False
        )
        trimmer.pipeline_flags.backlog_cutoff_dt = cutoff_dt
    else:
        trimmer.pipeline_flags.backlog_cutoff_dt = None

    if explicit_no and (from_start or to_end):
        print("[Config Warning] --no-live-from-start disables DVR capture; ignoring --from-start-duration/--to-end-duration.")
    if pipeline_flags.cookies and not Path(pipeline_flags.cookies).exists():
        print(f'[Config Warning] --cookies file not found: "{pipeline_flags.cookies}"')

    producer_threads: list[threading.Thread] = []
    extra_bg: list[threading.Thread] = []

    if trimmer.pipeline_flags.backlog_dir:
        backlog_ready_event.clear()
        producer_threads.append(
            threading.Thread(target=backlog_15min_worker, name="backlog_importer", daemon=True)
        )
    else:
        backlog_ready_event.set()

    if not pipeline_flags.backlog_only:
        producer_threads.append(
            threading.Thread(target=ffmpeg_chunker_worker, name="chunker", daemon=True)
        )
        if not pipeline_flags.live_from_start:
            extra_bg.append(
                threading.Thread(target=ffmpeg_audio_worker, name="audio_monitor", daemon=True)
            )

    return trimmer.run_pipeline(producer_threads, extra_background_threads=extra_bg)


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
