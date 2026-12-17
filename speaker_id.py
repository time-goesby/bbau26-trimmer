from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import urllib.request
import uuid
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DATA_DIR = Path(
    os.getenv("CW_DATA_DIR", str(Path.home() / ".comfort_watch"))
).expanduser()
_LOCAL_VOICEPRINTS_DIR = Path(__file__).resolve().parent / "voice"
DEFAULT_VOICEPRINTS_DIR = (
    _LOCAL_VOICEPRINTS_DIR if _LOCAL_VOICEPRINTS_DIR.is_dir() else (DEFAULT_DATA_DIR / "voiceprints")
)
DEFAULT_MODELS_DIR = DEFAULT_DATA_DIR / "models"

ACTOR_CUT_PAD_BEFORE = 0.25
ACTOR_CUT_PAD_AFTER = 0.35
MIN_EMBED_SECONDS = 0.45
MIN_MICRO_EMBED_SECONDS = 0.22
MIN_EMBED_RMS = 1e-4
MAX_EXEMPLARS_PER_PROFILE = 32

BACKCHANNEL_RE = re.compile(
    r"^(?:yeah|yep|yup|yes|no|nah|nope|mm+|mhm|uh[- ]?huh|uh[- ]?oh|oh|ah|huh|"
    r"right|true|really|okay|ok|sure|wow|hey|wait|what|literally|exactly|totally|"
    r"fair|same|nice|cool|good|great|damn|whoa|oof)[.?!,]*$",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
SENTENCE_END_RE = re.compile(r"""[.?!…]["')\]]*$""")

_HF_WESPEAKER_ALIASES: dict[str, tuple[str, str | None, str | None]] = {
    "english": ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "config.yaml", "avg_model"),
    "resnet34": ("Wespeaker/wespeaker-voxceleb-resnet34-LM", "config.yaml", "avg_model"),
    "resnet221": (
        "Wespeaker/wespeaker-voxceleb-resnet221-LM",
        "voxceleb_resnet221_LM.yaml",
        "voxceleb_resnet221_LM.pt",
    ),
    "resnet293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", None, None),
}

_EQUIVALENT_MODEL_GROUPS = (
    {"english", "resnet34", "wespeaker/wespeaker-voxceleb-resnet34-lm"},
    {"resnet221", "wespeaker/wespeaker-voxceleb-resnet221-lm"},
    {"resnet293", "wespeaker/wespeaker-voxceleb-resnet293-lm"},
)


def slugify_actor(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_") or "unknown"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).astype(np.float32) if norm > 1e-12 else arr


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _shift_hhmmss(time_str: str | None, delta_sec: float) -> str:
    if not time_str:
        return "00:00:00"
    try:
        dt = datetime.strptime(str(time_str).strip(), "%H:%M:%S")
        return (dt + timedelta(seconds=delta_sec)).strftime("%H:%M:%S")
    except ValueError:
        return str(time_str)


def _select_diverse_exemplars(
    embs: list[np.ndarray],
    max_count: int = MAX_EXEMPLARS_PER_PROFILE,
) -> list[np.ndarray]:
    """Keeps all exemplars up to max_count; above max_count, uses farthest-point sampling for acoustic diversity."""
    if len(embs) <= max_count:
        return embs
    selected_idx = [len(embs) - 1]  # Anchor on most recent sample
    mat = np.stack(embs, axis=0)
    max_sims = mat @ embs[selected_idx[0]]
    while len(selected_idx) < max_count:
        max_sims[selected_idx] = 2.0
        nxt = int(np.argmin(max_sims))
        selected_idx.append(nxt)
        max_sims = np.maximum(max_sims, mat @ embs[nxt])
    selected_idx.sort()
    return [embs[i] for i in selected_idx]


def _models_compatible(a: str, b: str) -> bool:
    na = (a or "").strip().lower()
    nb = (b or "").strip().lower()
    if not na or not nb or na == nb:
        return True
    return any(na in grp and nb in grp for grp in _EQUIVALENT_MODEL_GROUPS)


def format_speaker_srt_text(item: dict) -> str:
    text = str(item.get("text", "")).strip()
    speaker = str(item.get("speaker") or "").strip()
    return f"[{speaker}] {text}" if (speaker and text) else text


@dataclass
class SpeakerProfile:
    actor: str
    slug: str
    centroid: np.ndarray
    exemplars: list[np.ndarray]  # Per-sample embeddings from samples/*.json
    sample_count: int
    model: str = "english"


@dataclass
class CueMatch:
    speaker: str | None
    speaker_slug: str | None
    score: float
    margin: float
    runner_up: str | None


def find_keep_actor_cut_intervals(
    transcripts: list[dict],
    keep_actor_slugs: set[str],
    total_dur: float = 60.0,
    bridge_gap_sec: float = 15.0,
    pad_before: float = 2.0,
    pad_after: float = 2.5,
    min_cut_sec: float = 2.0,
    solo_only: bool = False,
    prev_ended_with_kept: bool = False,
) -> tuple[list[tuple[float, float, float]], set[int]]:
    """
    Computes intervals to CUT so only scenes featuring `keep_actor_slugs` remain:
    - Conversation mode (`solo_only=False`): bridges partner replies within `bridge_gap_sec`,
      snaps pad edges to full cue boundaries (no mid-sentence chops), and preserves an immediate
      cross-chunk partner reply when `prev_ended_with_kept=True`.
    - Solo mode (`solo_only=True`): keeps only target-actor turns.
    """
    if not keep_actor_slugs or total_dur <= 0.0:
        return [], set()

    keep_indices = {
        i
        for i, item in enumerate(transcripts)
        if item.get("speaker_slug") in keep_actor_slugs
    }
    if not keep_indices:
        if prev_ended_with_kept and not solo_only and transcripts:
            reply_end = 0.0
            prev_e = 0.0
            for item in transcripts:
                cs = max(0.0, float(item.get("start", 0.0)))
                ce = min(total_dur, float(item.get("end", 0.0)))
                if ce <= cs:
                    continue
                if reply_end == 0.0:
                    if cs > 2.5:
                        break
                    reply_end = ce
                    prev_e = ce
                elif (cs - prev_e) <= 3.0 and ce <= 10.0:
                    reply_end = ce
                    prev_e = ce
                else:
                    break
            if reply_end >= 0.5:
                keep_to = min(total_dur, reply_end + 0.5)
                if (total_dur - keep_to) < min_cut_sec:
                    return [], set()
                return [(round(keep_to, 3), round(total_dur, 3), round(total_dur - keep_to, 3))], set()
        return [(0.0, round(total_dur, 3), round(total_dur, 3))], set()

    raw_spans: list[tuple[float, float]] = []
    for i in sorted(keep_indices):
        s = max(0.0, float(transcripts[i].get("start", 0.0)))
        e = min(total_dur, float(transcripts[i].get("end", 0.0)))
        if e > s:
            raw_spans.append((s, e))
    if not raw_spans:
        return [(0.0, round(total_dur, 3), round(total_dur, 3))], keep_indices

    all_cue_spans = [
        (max(0.0, float(t.get("start", 0.0))), min(total_dur, float(t.get("end", 0.0))))
        for t in transcripts
        if float(t.get("end", 0.0)) > float(t.get("start", 0.0)) and str(t.get("text", "")).strip()
    ]

    if solo_only:
        other_spans: list[tuple[float, float]] = []
        blocker_spans: list[tuple[float, float]] = []
        for i, item in enumerate(transcripts):
            if i in keep_indices or not str(item.get("text", "")).strip():
                continue
            os_s = max(0.0, float(item.get("start", 0.0)))
            os_e = min(total_dur, float(item.get("end", 0.0)))
            if os_e <= os_s:
                continue
            other_spans.append((os_s, os_e))
            if bool(item.get("speaker_slug")) or (os_e - os_s) > 1.8:
                blocker_spans.append((os_s, os_e))

        grouped: list[tuple[float, float]] = []
        for s, e in sorted(raw_spans):
            if grouped and (s - grouped[-1][1]) <= bridge_gap_sec:
                gap_s, gap_e = grouped[-1][1], s
                if not (gap_e > gap_s and any(bs < gap_e and be > gap_s for bs, be in blocker_spans)):
                    grouped[-1] = (grouped[-1][0], max(grouped[-1][1], e))
                    continue
            grouped.append((s, e))

        kept: list[tuple[float, float]] = []
        for raw_s, raw_e in grouped:
            prev_ends = [oe for _, oe in other_spans if oe <= raw_s + 0.05]
            next_starts = [os_s for os_s, _ in other_spans if os_s >= raw_e - 0.05]
            ps = max(0.0, raw_s - ACTOR_CUT_PAD_BEFORE)
            if prev_ends:
                ps = max(ps, min(raw_s, max(prev_ends) + 0.10))
            pe = min(total_dur, raw_e + ACTOR_CUT_PAD_AFTER)
            if next_starts:
                pe = min(pe, max(raw_e, min(next_starts) - 0.10))
            if kept and ps <= kept[-1][1]:
                kept[-1] = (kept[-1][0], max(kept[-1][1], pe))
            elif pe > ps:
                kept.append((ps, pe))
    else:
        grouped = []
        for s, e in sorted(raw_spans):
            if grouped and (s - grouped[-1][1]) <= bridge_gap_sec:
                grouped[-1] = (grouped[-1][0], max(grouped[-1][1], e))
            else:
                grouped.append((s, e))

        if prev_ended_with_kept and grouped[0][0] <= bridge_gap_sec:
            grouped[0] = (0.0, grouped[0][1])

        kept = []
        for s, e in grouped:
            ps = max(0.0, s - pad_before)
            pe = min(total_dur, e + pad_after)

            # Snap ps/pe to cue boundaries so partner questions/replies aren't sliced mid-sentence
            for cs, ce in all_cue_spans:
                if cs < ps < ce:
                    ps = max(0.0, cs - 0.15) if (s - cs) <= 6.0 else min(s, ce + 0.10)
                    break
            for cs, ce in all_cue_spans:
                if cs < pe < ce:
                    pe = min(total_dur, ce + 0.15) if (ce - e) <= 6.0 else max(e, cs - 0.10)
                    break

            if kept and ps <= kept[-1][1] + min_cut_sec:
                kept[-1] = (kept[-1][0], max(kept[-1][1], pe))
            else:
                kept.append((ps, pe))

    if kept:
        if kept[0][0] < min_cut_sec:
            kept[0] = (0.0, kept[0][1])
        if (total_dur - kept[-1][1]) < min_cut_sec:
            kept[-1] = (kept[-1][0], total_dur)

    cuts: list[tuple[float, float, float]] = []
    cursor = 0.0
    for ks, ke in kept:
        if ks - cursor >= 0.25:
            cuts.append((round(cursor, 3), round(ks, 3), round(ks - cursor, 3)))
        cursor = max(cursor, ke)
    if total_dur - cursor >= 0.25:
        cuts.append((round(cursor, 3), round(total_dur, 3), round(total_dur - cursor, 3)))

    return cuts, keep_indices


def find_cut_actor_intervals(
    transcripts: list[dict],
    cut_actor_slugs: set[str],
    total_dur: float = 60.0,
    merge_gap_sec: float = 6.0,
    bridge_unassigned_max_sec: float = 1.8,
) -> tuple[list[tuple[float, float, float]], set[int]]:
    """
    Finds merged cut intervals for target speaker slugs, mirroring `find_ad_intervals()`:
    - Merges adjacent cut-actor cues when no confirmed kept speaker (or >1.8s unassigned cue)
      talks in the gap.
    - Applies small edge padding clamped away from all adjacent non-cut cues.
    """
    if not cut_actor_slugs or not transcripts or total_dur <= 0.0:
        return [], set()

    cut_indices = {
        i
        for i, item in enumerate(transcripts)
        if item.get("speaker_slug") in cut_actor_slugs
    }
    if not cut_indices:
        return [], set()

    kept_spans: list[tuple[float, float]] = []
    merge_blocker_spans: list[tuple[float, float]] = []
    for i, item in enumerate(transcripts):
        if i in cut_indices or not str(item.get("text", "")).strip():
            continue
        ks = max(0.0, float(item.get("start", 0.0)))
        ke = min(total_dur, float(item.get("end", 0.0)))
        if ke <= ks:
            continue
        kept_spans.append((ks, ke))
        is_confirmed_kept = bool(item.get("speaker_slug"))
        if is_confirmed_kept or (ke - ks) > bridge_unassigned_max_sec:
            merge_blocker_spans.append((ks, ke))

    raw_spans: list[tuple[float, float]] = []
    for i in sorted(cut_indices):
        s = max(0.0, float(transcripts[i].get("start", 0.0)))
        e = min(total_dur, float(transcripts[i].get("end", 0.0)))
        if e > s:
            raw_spans.append((s, e))

    if not raw_spans:
        return [], cut_indices

    # 1. Merge adjacent cut-actor cues when no confirmed kept speaker / long unassigned cue is in the gap
    grouped: list[tuple[float, float]] = []
    for s, e in sorted(raw_spans):
        if grouped and (s - grouped[-1][1]) <= merge_gap_sec:
            gap_s, gap_e = grouped[-1][1], s
            has_blocker_in_gap = gap_e > gap_s and any(
                bs < gap_e and be > gap_s for bs, be in merge_blocker_spans
            )
            if not has_blocker_in_gap:
                grouped[-1] = (grouped[-1][0], max(grouped[-1][1], e))
                continue
        grouped.append((s, e))

    # 2. Pad edges without clipping any adjacent non-cut cue
    padded: list[tuple[float, float]] = []
    for raw_s, raw_e in grouped:
        prev_ends = [ke for _, ke in kept_spans if ke <= raw_s + 0.05]
        next_starts = [ks for ks, _ in kept_spans if ks >= raw_e - 0.05]

        pad_s = max(0.0, raw_s - ACTOR_CUT_PAD_BEFORE)
        if prev_ends:
            pad_s = max(pad_s, min(raw_s, max(prev_ends) + 0.15))

        pad_e = min(total_dur, raw_e + ACTOR_CUT_PAD_AFTER)
        if next_starts:
            pad_e = min(pad_e, max(raw_e, min(next_starts) - 0.15))

        if padded and pad_s <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], pad_e))
        elif pad_e > pad_s:
            padded.append((pad_s, pad_e))

    return [(round(s, 3), round(e, 3), round(e - s, 3)) for s, e in padded], cut_indices


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Filename MUST end with .npy so numpy does not append a second .npy suffix
    tmp_path = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.npy")
    try:
        np.save(str(tmp_path), arr)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_wav_16k(path: Path, audio_16k: np.ndarray, sr: int = 16000) -> str:
    """Atomically writes mono 16-bit PCM WAV and returns its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(audio_16k * 32767.0, -32768, 32767).astype(np.int16)
    tmp_wav = path.with_name(f".{path.stem}.{uuid.uuid4().hex[:8]}.wav")
    try:
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        sha256 = hashlib.sha256(tmp_wav.read_bytes()).hexdigest()
        os.replace(tmp_wav, path)
        return sha256
    finally:
        tmp_wav.unlink(missing_ok=True)


class SpeakerIdentifier:
    """
    Thread-safe speaker ID engine compatible with netflix_analyzer.py's voiceprint store
    (`~/.comfort_watch/voiceprints/<actor_slug>/`).
    Defaults to CPU inference to keep GTX 1060 3GB VRAM dedicated to Faster-Whisper + NVENC.
    """

    def __init__(
        self,
        voiceprints_dir: Path = DEFAULT_VOICEPRINTS_DIR,
        model_name: str = os.getenv("CW_WESPEAKER_MODEL", "english"),
        device: str = os.getenv("BBAU_SPEAKER_DEVICE", "cpu"),
        onnx_path: str | None = os.getenv("BBAU_WESPEAKER_ONNX"),
    ):
        self.voiceprints_dir = Path(voiceprints_dir).expanduser()
        self.model_name = (model_name or "english").strip()
        self.device = (device or "cpu").strip().lower()
        self.onnx_path = (
            onnx_path.strip() if isinstance(onnx_path, str) and onnx_path.strip() else None
        )
        self._model_lock = threading.RLock()
        self._profiles_lock = threading.RLock()
        self._io_lock = threading.RLock()
        self._model: Any = None
        self._backend: str = "unloaded"
        self._profiles_sig: tuple[tuple[str, int, int], ...] | None = None
        self._profiles: dict[str, SpeakerProfile] = {}
        self._warned_model_mismatch: set[str] = set()

    def configure(
        self,
        voiceprints_dir: Path | str | None = None,
        device: str | None = None,
        model_name: str | None = None,
        onnx_path: str | None = None,
    ) -> None:
        """Updates runtime paths/device safely (drops cached model only if model config changed)."""
        if voiceprints_dir is not None:
            new_dir = Path(voiceprints_dir).expanduser()
            with self._profiles_lock:
                if new_dir != self.voiceprints_dir:
                    self.voiceprints_dir = new_dir
                    self._profiles_sig = None
                    self._profiles = {}

        reload_needed = False
        with self._model_lock:
            if device is not None:
                norm_dev = device.strip().lower()
                if norm_dev != self.device:
                    self.device = norm_dev
                    reload_needed = True
            if model_name is not None:
                norm_model = model_name.strip() or "english"
                if norm_model != self.model_name:
                    self.model_name = norm_model
                    reload_needed = True
            if onnx_path is not None:
                norm_onnx = onnx_path.strip() or None
                if norm_onnx != self.onnx_path:
                    self.onnx_path = norm_onnx
                    reload_needed = True
            if reload_needed and self._model is not None:
                self._model = None
                self._backend = "unloaded"

    def _download_hf_wespeaker_model(
        self,
        repo_id: str,
        remote_cfg: str | None = None,
        remote_pt: str | None = None,
    ) -> Path:
        """
        Shares the exact `~/.comfort_watch/models/<slug>/` layout with `netflix_analyzer.py`
        so weights downloaded by either tool are reused automatically.
        """
        slug = slugify_actor(repo_id)
        for cand_dir in (
            DEFAULT_MODELS_DIR / slug,
            self.voiceprints_dir.parent / "models" / slug,
        ):
            c_pt = cand_dir / "avg_model.pt"
            c_cfg = cand_dir / "config.yaml"
            if (
                c_pt.exists()
                and c_pt.stat().st_size > 1_000_000
                and c_cfg.exists()
                and c_cfg.stat().st_size > 100
            ):
                return cand_dir

        model_dir = DEFAULT_MODELS_DIR / slug
        pt_path = model_dir / "avg_model.pt"
        cfg_path = model_dir / "config.yaml"
        model_dir.mkdir(parents=True, exist_ok=True)

        cfg_name = remote_cfg
        pt_name = remote_pt
        if not cfg_name or not pt_name:
            api_url = f"https://huggingface.co/api/models/{repo_id}"
            with urllib.request.urlopen(api_url, timeout=30) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            siblings = [
                str(item.get("rfilename", ""))
                for item in (info.get("siblings") or [])
                if isinstance(item, dict)
            ]
            cfg_name = cfg_name or next(
                (f for f in siblings if f.lower() == "config.yaml"),
                next((f for f in siblings if f.lower().endswith((".yaml", ".yml"))), ""),
            )
            pt_name = pt_name or next(
                (f for f in siblings if f in ("avg_model.pt", "avg_model")),
                next((f for f in siblings if f.lower().endswith((".pt", ".pth"))), ""),
            )
            if not cfg_name or not pt_name:
                raise RuntimeError(f"Could not locate WeSpeaker YAML/checkpoint files in '{repo_id}'")

        base_url = f"https://huggingface.co/{repo_id}/resolve/main"
        print(f"[SpeakerID] Downloading WeSpeaker model '{repo_id}' to {model_dir}...")
        for remote_name, dst_path, min_bytes in (
            (cfg_name, cfg_path, 100),
            (pt_name, pt_path, 1_000_000),
        ):
            if dst_path.exists() and dst_path.stat().st_size > min_bytes:
                continue
            tmp_path = dst_path.with_name(f".{dst_path.name}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                with urllib.request.urlopen(f"{base_url}/{remote_name}", timeout=120) as resp:
                    with open(tmp_path, "wb") as out_f:
                        while True:
                            buf = resp.read(131072)
                            if not buf:
                                break
                            out_f.write(buf)
                if tmp_path.stat().st_size <= min_bytes:
                    raise RuntimeError(
                        f"Downloaded {remote_name} unexpectedly small ({tmp_path.stat().st_size} bytes)"
                    )
                os.replace(tmp_path, dst_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        return model_dir

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is not None:
                return

            # Explicit ONNX path requested by user -> load ONNX Runtime directly on CPU
            if self.device == "cpu" and self.onnx_path:
                import wespeakerruntime as ws_rt  # type: ignore[import-not-found]

                self._model = ws_rt.Speaker(onnx_path=self.onnx_path)
                self._backend = "onnx"
                print(f"[SpeakerID] Loaded WeSpeaker ONNX Runtime ({self.onnx_path}) on CPU.")
                return

            # Primary path: PyTorch WeSpeaker using the exact same weights as netflix_analyzer.py
            # so voiceprints enrolled in either tool share identical embedding space.
            try:
                import torch
                import wespeaker  # type: ignore[import-not-found]
            except ImportError:
                if self.device == "cpu":
                    import wespeakerruntime as ws_rt  # type: ignore[import-not-found]

                    self._model = ws_rt.Speaker(lang="en")
                    self._backend = "onnx"
                    print(
                        "[SpeakerID] Loaded WeSpeaker ONNX Runtime (lang=en) on CPU "
                        "(PyTorch wespeaker not installed; ensure voiceprints use the same model)."
                    )
                    return
                raise

            target_device = self.device
            if target_device.startswith("cuda") and not torch.cuda.is_available():
                print("[SpeakerID Warning] CUDA requested but unavailable; falling back to CPU.")
                target_device = "cpu"
            if target_device == "cpu":
                torch.set_num_threads(min(4, os.cpu_count() or 4))

            requested = self.model_name
            local_path = Path(requested).expanduser()
            model_dir: Path | None = None
            if local_path.is_dir():
                model_dir = local_path
            elif requested.lower() in _HF_WESPEAKER_ALIASES:
                repo_id, r_cfg, r_pt = _HF_WESPEAKER_ALIASES[requested.lower()]
                model_dir = self._download_hf_wespeaker_model(repo_id, r_cfg, r_pt)
            elif "/" in requested:
                model_dir = self._download_hf_wespeaker_model(requested)

            if model_dir is not None:
                if hasattr(wespeaker, "load_model_local"):
                    model = wespeaker.load_model_local(str(model_dir))
                else:
                    model = wespeaker.load_model(str(model_dir))
            else:
                model = wespeaker.load_model(requested)

            if hasattr(model, "set_device"):
                model.set_device(target_device)
            elif hasattr(model, "set_gpu"):
                model.set_gpu(-1 if target_device == "cpu" else 0)

            torch_dev = torch.device(target_device)
            if hasattr(model, "device"):
                model.device = torch_dev
            if hasattr(model, "model") and hasattr(model.model, "to"):
                model.model = model.model.to(torch_dev)
                model.model.eval()
            if hasattr(model, "set_vad"):
                model.set_vad(False)

            self.device = target_device
            self._model = model
            self._backend = "torch"
            print(f"[SpeakerID] Loaded WeSpeaker ({self.model_name}) on {self.device}.")

    def load_profiles(self) -> dict[str, SpeakerProfile]:
        """Hot-reloads enrolled voiceprints whenever voiceprint.npy, actor.json, or samples/*.json change."""
        if not self.voiceprints_dir.exists():
            with self._profiles_lock:
                self._profiles_sig = ()
                self._profiles = {}
            return {}

        sig_entries: list[tuple[str, int, int]] = []
        try:
            actor_dirs = sorted(d for d in self.voiceprints_dir.iterdir() if d.is_dir())
        except OSError:
            return {}

        for d in actor_dirs:
            candidates = [d / "voiceprint.npy", d / "actor.json"]
            samples_dir = d / "samples"
            if samples_dir.is_dir():
                try:
                    candidates.extend(sorted(samples_dir.glob("*.json")))
                except OSError:
                    pass
            for p in candidates:
                try:
                    if p.is_file():
                        st = p.stat()
                        sig_entries.append((str(p), st.st_mtime_ns, st.st_size))
                except OSError:
                    continue

        sig = tuple(sig_entries)
        with self._profiles_lock:
            if sig == self._profiles_sig:
                return dict(self._profiles)

            loaded: dict[str, SpeakerProfile] = {}
            for actor_dir in actor_dirs:
                npy_path = actor_dir / "voiceprint.npy"
                json_path = actor_dir / "actor.json"
                meta: dict[str, Any] = {}
                if json_path.exists():
                    try:
                        meta = json.loads(json_path.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}

                centroid: np.ndarray | None = None
                if npy_path.exists():
                    try:
                        cand = l2_normalize(np.load(str(npy_path)))
                        if cand.size >= 32 and np.all(np.isfinite(cand)):
                            centroid = cand
                    except Exception:
                        centroid = None
                if centroid is None and isinstance(meta.get("centroid"), list) and len(meta["centroid"]) >= 32:
                    cand = l2_normalize(np.asarray(meta["centroid"], dtype=np.float32))
                    if cand.size >= 32 and np.all(np.isfinite(cand)):
                        centroid = cand
                if centroid is None:
                    continue

                prof_model = str(meta.get("model") or self.model_name)
                slug = actor_dir.name
                if not _models_compatible(prof_model, self.model_name) and slug not in self._warned_model_mismatch:
                    self._warned_model_mismatch.add(slug)
                    print(
                        f"[SpeakerID Warning] Voiceprint '{slug}' was enrolled with model '{prof_model}' "
                        f"but runtime model is '{self.model_name}'; scores may be degraded."
                    )

                # Load diverse per-sample exemplars (preserves older quiet/diary-room/emotional mics)
                exemplars: list[np.ndarray] = []
                samples_dir = actor_dir / "samples"
                if samples_dir.is_dir():
                    for jf in sorted(samples_dir.glob("*.json")):
                        try:
                            rec = json.loads(jf.read_text(encoding="utf-8"))
                            raw = rec.get("embedding")
                            if isinstance(raw, list) and len(raw) == centroid.shape[0]:
                                ex = l2_normalize(np.asarray(raw, dtype=np.float32))
                                if np.all(np.isfinite(ex)):
                                    exemplars.append(ex)
                        except Exception:
                            continue
                if len(exemplars) > MAX_EXEMPLARS_PER_PROFILE:
                    exemplars = _select_diverse_exemplars(exemplars, MAX_EXEMPLARS_PER_PROFILE)

                loaded[slug] = SpeakerProfile(
                    actor=str(meta.get("actor") or slug),
                    slug=slug,
                    centroid=centroid,
                    exemplars=exemplars or [centroid],
                    sample_count=int(meta.get("sampleCount") or len(exemplars) or 1),
                    model=prof_model,
                )

            self._profiles_sig = sig
            self._profiles = loaded
            return dict(loaded)
    
    def _trim_active_speech(
        self,
        arr: np.ndarray,
        sr: int = 16000,
        min_seconds: float = MIN_MICRO_EMBED_SECONDS,
    ) -> np.ndarray:
        """Trims leading/trailing silence >20dB below p90 speech energy and safely lifts very quiet off-mic slices."""
        win = int(0.02 * sr)
        if len(arr) >= win * 4:
            n_frames = len(arr) // win
            frames = arr[: n_frames * win].reshape(n_frames, win)
            rms = np.sqrt(np.mean(frames * frames, axis=1))
            p90 = float(np.percentile(rms, 90))
            if p90 >= MIN_EMBED_RMS:
                active = np.where(rms >= p90 * 0.10)[0]
                if len(active) > 0:
                    s_idx = max(0, (int(active[0]) - 2) * win)
                    e_idx = min(len(arr), (int(active[-1]) + 3) * win)
                    if (e_idx - s_idx) >= int(sr * min_seconds):
                        arr = arr[s_idx:e_idx]
        rms_all = float(np.sqrt(np.mean(arr * arr)))
        if MIN_EMBED_RMS <= rms_all < 0.02:
            gain = min(10.0, 0.04 / rms_all)
            peak = float(np.max(np.abs(arr)))
            if peak * gain > 0.90:
                gain = 0.90 / max(peak, 1e-6)
            arr = (arr * gain).astype(np.float32)
        return arr

    def embed_pcm_16k(
        self,
        chunk_1d: np.ndarray,
        sr: int = 16000,
        min_seconds: float = MIN_EMBED_SECONDS,
    ) -> np.ndarray | None:
        arr = np.asarray(chunk_1d, dtype=np.float32).reshape(-1)
        if len(arr) < int(sr * min_seconds):
            return None
        # Skip pure digital silence to prevent noisy unit vectors
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms < MIN_EMBED_RMS:
            return None

        arr = self._trim_active_speech(arr, sr=sr, min_seconds=min_seconds)
        if len(arr) < int(sr * min_seconds):
            return None

        self._ensure_model()
        with self._model_lock:
            if self._backend == "onnx":
                if hasattr(self._model, "extract_embedding_from_pcm"):
                    try:
                        emb = self._model.extract_embedding_from_pcm(arr, sr)
                    except (ValueError, TypeError, IndexError):
                        emb = self._model.extract_embedding_from_pcm(arr[None, :], sr)
                else:
                    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        tmp_wav = Path(tf.name)
                    try:
                        with wave.open(str(tmp_wav), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(sr)
                            wf.writeframes(pcm16.tobytes())
                        emb = self._model.extract_embedding(str(tmp_wav))
                    finally:
                        tmp_wav.unlink(missing_ok=True)
                if emb is None:
                    return None
                vec = l2_normalize(np.asarray(emb, dtype=np.float32))
                return vec if vec.size > 0 and np.all(np.isfinite(vec)) else None

            import torch

            model = self._model
            pcm = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0)
            if hasattr(model, "model") and (
                hasattr(model, "compute_features") or hasattr(model, "compute_fbank")
            ):
                try:
                    model_dev = next(model.model.parameters()).device
                except StopIteration:
                    model_dev = torch.device(self.device)
                with torch.no_grad():
                    feats = (
                        model.compute_features(pcm, sample_rate=sr, cmn=True)
                        if hasattr(model, "compute_features")
                        else model.compute_fbank(pcm, sample_rate=sr, cmn=True)
                    )
                    if isinstance(feats, tuple):
                        feats = feats[0]
                    if feats.ndim == 2:
                        feats = feats.unsqueeze(0)
                    feats = feats.to(model_dev)
                    out = model.model(feats)
                    emb = out[-1] if isinstance(out, tuple) else out
            elif hasattr(model, "extract_embedding_from_pcm"):
                with torch.no_grad():
                    emb = model.extract_embedding_from_pcm(pcm, sr)
            else:
                pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_wav = Path(tf.name)
                try:
                    with wave.open(str(tmp_wav), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(pcm16.tobytes())
                    with torch.no_grad():
                        emb = model.extract_embedding(str(tmp_wav))
                finally:
                    tmp_wav.unlink(missing_ok=True)

            if emb is None:
                return None
            raw_vec = emb.detach().cpu().numpy() if hasattr(emb, "detach") else np.asarray(emb)
            vec = l2_normalize(raw_vec)
            return vec if vec.size > 0 and np.all(np.isfinite(vec)) else None

    def _score_against_profile(self, emb: np.ndarray, prof: SpeakerProfile) -> float:
        """
        Blends global centroid with top-K exemplars, with a strong-exemplar boost so a single
        enrolled whispered/emotional/diary-room sample isn't drowned out by normal-volume samples.
        """
        if emb.shape != prof.centroid.shape:
            return -1.0
        c_sim = float(np.dot(emb, prof.centroid))
        ex_sims = sorted((float(np.dot(emb, ex)) for ex in prof.exemplars), reverse=True)
        top_k = 1 if len(ex_sims) < 6 else 2
        base = 0.65 * c_sim + 0.35 * float(np.mean(ex_sims[:top_k]))
        if ex_sims and ex_sims[0] >= 0.58:
            base = max(base, 0.45 * c_sim + 0.55 * ex_sims[0])
        return base

    def _score_embedding(
        self,
        emb: np.ndarray,
        profiles: dict[str, SpeakerProfile],
        min_sim: float,
        margin: float,
    ) -> CueMatch:
        scored = sorted(
            ((self._score_against_profile(emb, p), p) for p in profiles.values()),
            key=lambda x: x[0],
            reverse=True,
        )
        if not scored:
            return CueMatch(None, None, 0.0, 0.0, None)
        top_score, top_prof = scored[0]
        second_score, second_prof = scored[1] if len(scored) > 1 else (-1.0, None)
        gap = top_score - second_score

        standard_match = top_score >= min_sim and (second_prof is None or gap >= margin)
        # Recover short/excited utterances dipping below min_sim when one enrolled speaker
        # clearly dominates all competitors (requires >= 2 enrolled profiles).
        high_margin_floor = max(0.35, min_sim - 0.10)
        high_margin_gap = max(0.10, margin * 2.5)
        high_margin_match = (
            second_prof is not None
            and top_score >= high_margin_floor
            and gap >= high_margin_gap
        )

        if standard_match or high_margin_match:
            return CueMatch(
                speaker=top_prof.actor,
                speaker_slug=top_prof.slug,
                score=round(top_score, 3),
                margin=round(gap, 3),
                runner_up=second_prof.actor if second_prof else None,
            )
        return CueMatch(None, None, round(top_score, 3), round(gap, 3), top_prof.actor)

    def _extract_subwindow_embeddings(
        self,
        audio_16k: np.ndarray,
        start_sec: float,
        end_sec: float,
        sr: int = 16000,
    ) -> list[np.ndarray]:
        dur = end_sec - start_sec
        sub_embs: list[np.ndarray] = []
        if dur <= 2.2:
            emb = self.embed_pcm_16k(
                audio_16k[int(round(start_sec * sr)) : int(round(end_sec * sr))],
                sr=sr,
            )
            if emb is not None:
                sub_embs.append(emb)
            return sub_embs

        t = start_sec
        while t < end_sec - 0.45:
            w_end = min(end_sec, t + 1.4)
            emb = self.embed_pcm_16k(
                audio_16k[int(round(t * sr)) : int(round(w_end * sr))],
                sr=sr,
            )
            if emb is not None:
                sub_embs.append(emb)
            if w_end >= end_sec:
                break
            t += 0.6
        return sub_embs

    def _try_split_merged_cue(
        self,
        audio_arr: np.ndarray,
        item: dict,
        profiles: dict[str, SpeakerProfile],
        whole_score: float,
        sr: int,
        min_sim: float,
        margin: float,
        depth: int = 0,
    ) -> list[dict] | None:
        """Splits a multi-speaker merged cue at a word boundary (or sentence boundary fallback)."""
        if depth >= 2 or len(profiles) < 2:
            return None
        total_audio_sec = len(audio_arr) / float(sr)
        s = max(0.0, float(item.get("start", 0.0)))
        e = min(total_audio_sec, float(item.get("end", 0.0)))
        if (e - s) < 1.6:
            return None

        split_min_sim = max(0.35, min_sim - 0.08)
        words = item.get("_words")

        # Mode A: Exact word-boundary split when _words are available
        if isinstance(words, list) and len(words) >= 4:
            cands: list[tuple[float, int]] = []
            for k in range(len(words) - 1):
                l_end = min(e, float(words[k][1]))
                r_start = max(s, float(words[k + 1][0]))
                if (l_end - s) < 0.50 or (e - r_start) < 0.50:
                    continue
                gap = max(0.0, r_start - l_end)
                w_txt = str(words[k][2]).strip()
                punct_bonus = (
                    0.6 if SENTENCE_END_RE.search(w_txt)
                    else (0.25 if w_txt.endswith(",") else 0.0)
                )
                cands.append((gap + punct_bonus, k))
            if not cands:
                return None
            cands.sort(reverse=True)

            best_split = None
            best_gain = 0.04
            for _, k in cands[:6]:
                l_end = min(e, float(words[k][1]))
                r_start = max(s, float(words[k + 1][0]))
                emb_l = self.embed_pcm_16k(
                    audio_arr[int(round(s * sr)) : int(round(l_end * sr))],
                    sr=sr,
                    min_seconds=0.45,
                )
                emb_r = self.embed_pcm_16k(
                    audio_arr[int(round(r_start * sr)) : int(round(e * sr))],
                    sr=sr,
                    min_seconds=0.45,
                )
                if emb_l is None or emb_r is None or float(np.dot(emb_l, emb_r)) > 0.55:
                    continue
                m_l = self._score_embedding(emb_l, profiles, min_sim=split_min_sim, margin=margin)
                m_r = self._score_embedding(emb_r, profiles, min_sim=split_min_sim, margin=margin)
                if not m_l.speaker_slug or not m_r.speaker_slug or m_l.speaker_slug == m_r.speaker_slug:
                    continue
                gain = 0.5 * (m_l.score + m_r.score) - whole_score
                if gain > best_gain:
                    best_gain = gain
                    best_split = (k, l_end, r_start, m_l, m_r, emb_l, emb_r)

            if best_split is None:
                return None

            k, l_end, r_start, m_l, m_r, emb_l, emb_r = best_split
            left_words, right_words = words[: k + 1], words[k + 1 :]
            left_text = "".join(str(w[2]) for w in left_words).strip()
            right_text = "".join(str(w[2]) for w in right_words).strip()
            if not left_text or not right_text:
                return None

            left_cue = {
                **item,
                "start": round(s, 2),
                "end": round(l_end, 2),
                "text": left_text,
                "_words": left_words,
                "speaker": m_l.speaker,
                "speaker_slug": m_l.speaker_slug,
                "speaker_sim": m_l.score,
                "speaker_source": "split",
                "_emb": emb_l,
            }
            right_cue = {
                **item,
                "time": _shift_hhmmss(item.get("time"), r_start - s),
                "start": round(r_start, 2),
                "end": round(e, 2),
                "text": right_text,
                "_words": right_words,
                "speaker": m_r.speaker,
                "speaker_slug": m_r.speaker_slug,
                "speaker_sim": m_r.score,
                "speaker_source": "split",
                "_emb": emb_r,
            }
            out: list[dict] = []
            for part, part_score in ((left_cue, m_l.score), (right_cue, m_r.score)):
                sub = self._try_split_merged_cue(
                    audio_arr, part, profiles, part_score, sr, min_sim, margin, depth=depth + 1
                )
                out.extend(sub if sub is not None else [part])
            return out

        # Mode B: Sentence-boundary fallback when _words is absent (e.g. speakers_cli verify)
        text = str(item.get("text", "")).strip()
        sentences = [sent.strip() for sent in SENTENCE_SPLIT_RE.split(text) if sent.strip()]
        if len(sentences) < 2 or (e - s) < 2.2:
            return None

        total_chars = sum(len(sent) for sent in sentences)
        if total_chars <= 0:
            return None

        best_sent_split = None
        best_gain = 0.09
        char_acc = 0
        for k in range(len(sentences) - 1):
            char_acc += len(sentences[k])
            split_t = s + (e - s) * (char_acc / float(total_chars))
            if (split_t - s) < 0.65 or (e - split_t) < 0.65:
                continue
            emb_l = self.embed_pcm_16k(
                audio_arr[int(round(s * sr)) : int(round(split_t * sr))],
                sr=sr,
                min_seconds=0.45,
            )
            emb_r = self.embed_pcm_16k(
                audio_arr[int(round(split_t * sr)) : int(round(e * sr))],
                sr=sr,
                min_seconds=0.45,
            )
            if emb_l is None or emb_r is None or float(np.dot(emb_l, emb_r)) > 0.52:
                continue
            m_l = self._score_embedding(emb_l, profiles, min_sim=split_min_sim, margin=margin)
            m_r = self._score_embedding(emb_r, profiles, min_sim=split_min_sim, margin=margin)
            if not m_l.speaker_slug or not m_r.speaker_slug or m_l.speaker_slug == m_r.speaker_slug:
                continue
            gain = 0.5 * (m_l.score + m_r.score) - whole_score
            if gain > best_gain:
                best_gain = gain
                best_sent_split = (k, split_t, m_l, m_r, emb_l, emb_r)

        if best_sent_split is None:
            return None
        k, split_t, m_l, m_r, emb_l, emb_r = best_sent_split
        left_cue = {
            **item,
            "start": round(s, 2),
            "end": round(split_t, 2),
            "text": " ".join(sentences[: k + 1]),
            "speaker": m_l.speaker,
            "speaker_slug": m_l.speaker_slug,
            "speaker_sim": m_l.score,
            "speaker_source": "split",
            "_emb": emb_l,
        }
        right_cue = {
            **item,
            "time": _shift_hhmmss(item.get("time"), split_t - s),
            "start": round(split_t, 2),
            "end": round(e, 2),
            "text": " ".join(sentences[k + 1 :]),
            "speaker": m_r.speaker,
            "speaker_slug": m_r.speaker_slug,
            "speaker_sim": m_r.score,
            "speaker_source": "split",
            "_emb": emb_r,
        }
        return [left_cue, right_cue]

    def _windowed_local_slugs(
        self,
        cues: list[dict],
        idx: int,
        profiles: dict[str, SpeakerProfile],
        prev_active_slugs: set[str] | None,
        prev_tail_slug: str | None,
        window_sec: float = 20.0,
        scene_gap_sec: float = 6.0,
    ) -> set[str]:
        """Builds the active speaker cast within +-window_sec of cue `idx`, stopping at scene gaps."""
        s = float(cues[idx].get("start", 0.0))
        e = float(cues[idx].get("end", s))
        local: set[str] = set()

        prev_s = s
        reached_chunk_start = True
        for j in range(idx - 1, -1, -1):
            ce = float(cues[j].get("end", 0.0))
            cs = float(cues[j].get("start", ce))
            if (prev_s - ce) >= scene_gap_sec or (s - ce) > window_sec:
                reached_chunk_start = False
                break
            prev_s = cs
            sl = cues[j].get("speaker_slug")
            if sl in profiles:
                local.add(str(sl))

        prev_e = e
        for j in range(idx + 1, len(cues)):
            cs = float(cues[j].get("start", 0.0))
            ce = float(cues[j].get("end", cs))
            if (cs - prev_e) >= scene_gap_sec or (cs - e) > window_sec:
                break
            prev_e = ce
            sl = cues[j].get("speaker_slug")
            if sl in profiles:
                local.add(str(sl))

        if reached_chunk_start and prev_s < scene_gap_sec and s <= window_sec:
            if prev_active_slugs:
                valid_prev = {sl for sl in prev_active_slugs if sl in profiles}
                if valid_prev and (not local or (local & valid_prev)):
                    local.update(valid_prev)
            if prev_tail_slug and prev_tail_slug in profiles and s <= 4.0:
                if not local or prev_tail_slug in local:
                    local.add(prev_tail_slug)

        return local

    def _extract_clamped_micro_embedding(
        self,
        audio_arr: np.ndarray,
        cues: list[dict],
        idx: int,
        sr: int,
        min_seconds: float = MIN_MICRO_EMBED_SECONDS,
        pad_sec: float = 0.12,
    ) -> np.ndarray | None:
        total_audio_sec = len(audio_arr) / float(sr)
        s = max(0.0, float(cues[idx].get("start", 0.0)))
        e = min(total_audio_sec, float(cues[idx].get("end", 0.0)))
        if (e - s) < 0.15:
            return None

        prev_bound = 0.0
        if idx > 0:
            prev_e = float(cues[idx - 1].get("end", 0.0))
            prev_bound = (prev_e + s) / 2.0 if s >= prev_e else s

        next_bound = total_audio_sec
        if (idx + 1) < len(cues):
            next_s = float(cues[idx + 1].get("start", total_audio_sec))
            next_bound = (e + next_s) / 2.0 if next_s >= e else e

        es = max(prev_bound, s - pad_sec) if (e - s) < 0.65 else s
        ee = min(next_bound, e + pad_sec) if (e - s) < 0.65 else e
        if (ee - es) < min_seconds:
            return None
        return self.embed_pcm_16k(
            audio_arr[int(round(es * sr)) : int(round(ee * sr))],
            sr=sr,
            min_seconds=min_seconds,
        )

    def identify_cues(
        self,
        audio_16k: np.ndarray,
        transcripts: list[dict],
        sr: int = 16000,
        min_sim: float = 0.45,
        margin: float = 0.03,
        prev_tail_speaker: str | None = None,
        prev_tail_slug: str | None = None,
        prev_active_slugs: set[str] | None = None,
        prev_session_centroids: dict[str, np.ndarray] | None = None,
        out_session_centroids: dict[str, np.ndarray] | None = None,
        local_rescue: bool = True,
    ) -> list[dict]:
        """
        Multi-pass speaker identification (mutates `transcripts` in place and returns it):
        - Pass 1: Strict global voiceprint scoring (>= 0.55s).
        - Pass 1b: Word/sentence split for multi-speaker merged cues (>= 1.6s).
        - Pass 2: Time-windowed local cast + in-scene session-centroid rescue (>= 0.35s)
          for quiet, whispered, emotional, or off-mic lines.
        - Pass 3: Micro-cue (0.15-0.65s) 2-way acoustic & backchannel-safe turn rescue.
        """
        if not transcripts:
            return transcripts

        for item in transcripts:
            item.pop("speaker", None)
            item.pop("speaker_slug", None)
            item.pop("speaker_sim", None)
            item.pop("speaker_source", None)

        profiles = self.load_profiles()
        if not profiles or audio_16k is None or len(audio_16k) == 0:
            return transcripts

        audio_arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        total_audio_sec = len(audio_arr) / float(sr)
        expanded: list[dict] = []

        try:
            # Pass 1 + Pass 1b: strict global scoring + multi-speaker merged cue splitting
            for item in transcripts:
                s = max(0.0, float(item.get("start", 0.0)))
                e = min(total_audio_sec, float(item.get("end", 0.0)))
                dur = e - s
                if dur < 0.55:
                    expanded.append(item)
                    continue

                sub_embs = self._extract_subwindow_embeddings(audio_arr, s, e, sr=sr)
                if not sub_embs:
                    expanded.append(item)
                    continue

                mean_emb = l2_normalize(np.mean(sub_embs, axis=0))
                best = self._score_embedding(mean_emb, profiles, min_sim=min_sim, margin=margin)
                sub_disagree = False
                if len(sub_embs) > 1:
                    sub_matches = [
                        self._score_embedding(em, profiles, min_sim=max(0.38, min_sim - 0.05), margin=margin)
                        for em in sub_embs
                    ]
                    sub_slugs = {m.speaker_slug for m in sub_matches if m.speaker_slug is not None}
                    sub_disagree = len(sub_slugs) >= 2
                    if best.speaker is None and not sub_disagree:
                        strict_hits = [
                            self._score_embedding(em, profiles, min_sim=min_sim, margin=margin)
                            for em in sub_embs
                        ]
                        hits = [c for c in strict_hits if c.speaker_slug is not None]
                        if hits:
                            vote_counts = Counter(c.speaker_slug for c in hits)
                            min_votes = max(2, (len(sub_embs) + 1) // 2)
                            top_votes = max(vote_counts.values())
                            top_slugs = [slug for slug, cnt in vote_counts.items() if cnt == top_votes]
                            if top_votes >= min_votes and len(top_slugs) == 1:
                                winner_slug = top_slugs[0]
                                best = max(
                                    (c for c in hits if c.speaker_slug == winner_slug),
                                    key=lambda c: c.score,
                                )

                should_try_split = dur >= 1.6 and (
                    sub_disagree
                    or best.speaker is None
                    or best.score < (min_sim + 0.10)
                )
                if should_try_split:
                    split_parts = self._try_split_merged_cue(
                        audio_arr,
                        item,
                        profiles,
                        whole_score=best.score,
                        sr=sr,
                        min_sim=min_sim,
                        margin=margin,
                    )
                    if split_parts is not None:
                        expanded.extend(split_parts)
                        continue

                item["_emb"] = mean_emb
                if best.speaker and best.speaker_slug:
                    item["speaker"] = best.speaker
                    item["speaker_slug"] = best.speaker_slug
                    item["speaker_sim"] = best.score
                    item["speaker_source"] = "global"
                expanded.append(item)

            transcripts[:] = expanded

            # Build in-scene session centroids from confirmed Pass 1 / Split cues (+ decayed prev chunk)
            session_embs: dict[str, list[np.ndarray]] = defaultdict(list)
            if prev_session_centroids:
                for sl, vec in prev_session_centroids.items():
                    if sl in profiles and vec is not None:
                        session_embs[sl].append(l2_normalize(vec) * 0.70)
            for item in transcripts:
                sl = item.get("speaker_slug")
                emb = item.get("_emb")
                if sl in profiles and emb is not None:
                    session_embs[str(sl)].append(emb)

            session_centroids: dict[str, np.ndarray] = {
                sl: l2_normalize(np.mean(vecs, axis=0))
                for sl, vecs in session_embs.items()
                if vecs
            }

            if not local_rescue:
                if out_session_centroids is not None:
                    out_session_centroids.clear()
                    out_session_centroids.update(session_centroids)
                return transcripts

            # Pass 2: Time-windowed local cast + in-scene session-centroid rescue (>= 0.35s)
            local_min_sim = max(0.26, min_sim - 0.17)
            local_margin = max(0.05, margin)
            outsider_floor = max(0.38, min_sim - 0.06)

            for idx, item in enumerate(transcripts):
                if item.get("speaker_slug"):
                    continue
                s = max(0.0, float(item.get("start", 0.0)))
                e = min(total_audio_sec, float(item.get("end", 0.0)))
                if (e - s) < 0.35:
                    continue

                local_slugs = self._windowed_local_slugs(
                    transcripts, idx, profiles, prev_active_slugs, prev_tail_slug
                )
                if not (1 <= len(local_slugs) <= 5):
                    continue

                emb = item.get("_emb")
                if emb is None:
                    emb = self._extract_clamped_micro_embedding(
                        audio_arr, transcripts, idx, sr=sr, min_seconds=0.35
                    )
                if emb is None:
                    continue
                item["_emb"] = emb

                static_scores = {
                    slug: self._score_against_profile(emb, p) for slug, p in profiles.items()
                }

                def _blended_local(sl: str) -> float:
                    st = static_scores[sl]
                    sc = session_centroids.get(sl)
                    if sc is not None and sc.shape == emb.shape:
                        return 0.55 * st + 0.45 * float(np.dot(emb, sc))
                    return st

                local_ranked = sorted(
                    ((_blended_local(sl), static_scores[sl], profiles[sl]) for sl in local_slugs),
                    key=lambda x: x[0],
                    reverse=True,
                )
                top_blend, top_static, top_prof = local_ranked[0]
                outside_scores = [sc for sl, sc in static_scores.items() if sl not in local_slugs]
                outside_top = max(outside_scores) if outside_scores else -1.0

                if len(local_ranked) == 1:
                    if (
                        top_blend >= local_min_sim
                        and top_static >= outside_top
                        and (top_static - outside_top) >= local_margin
                    ):
                        item["speaker"] = top_prof.actor
                        item["speaker_slug"] = top_prof.slug
                        item["speaker_sim"] = round(top_blend, 3)
                        item["speaker_source"] = "local"
                else:
                    second_blend = local_ranked[1][0]
                    genuine_outsider = (
                        outside_top >= outsider_floor
                        and (outside_top - top_static) > 0.05
                    )
                    if (
                        top_blend >= local_min_sim
                        and (top_blend - second_blend) >= local_margin
                        and not genuine_outsider
                    ):
                        item["speaker"] = top_prof.actor
                        item["speaker_slug"] = top_prof.slug
                        item["speaker_sim"] = round(top_blend, 3)
                        item["speaker_source"] = "local"

            # Pass 3: Tiny < 0.55s backchannels & conversational turn-context rescue
            for idx, item in enumerate(transcripts):
                if item.get("speaker_slug"):
                    continue
                s = max(0.0, float(item.get("start", 0.0)))
                e = min(total_audio_sec, float(item.get("end", 0.0)))
                dur = e - s
                if dur > 1.2:
                    continue

                local_slugs = self._windowed_local_slugs(
                    transcripts, idx, profiles, prev_active_slugs, prev_tail_slug
                )
                if not (1 <= len(local_slugs) <= 2):
                    continue

                emb = item.get("_emb")
                if emb is None and dur >= 0.15:
                    emb = self._extract_clamped_micro_embedding(
                        audio_arr, transcripts, idx, sr=sr, min_seconds=MIN_MICRO_EMBED_SECONDS
                    )

                text = str(item.get("text", "")).strip()
                is_backchannel = bool(BACKCHANNEL_RE.match(text))

                prev_slug = transcripts[idx - 1].get("speaker_slug") if idx > 0 else prev_tail_slug
                prev_gap = (s - float(transcripts[idx - 1].get("end", 0.0))) if idx > 0 else s
                next_slug = transcripts[idx + 1].get("speaker_slug") if (idx + 1) < len(transcripts) else None
                next_gap = (
                    float(transcripts[idx + 1].get("start", total_audio_sec)) - e
                    if (idx + 1) < len(transcripts)
                    else 99.0
                )

                if emb is not None:
                    static_scores = {
                        slug: self._score_against_profile(emb, p) for slug, p in profiles.items()
                    }
                    outside_scores = [sc for sl, sc in static_scores.items() if sl not in local_slugs]
                    outside_top = max(outside_scores) if outside_scores else -1.0

                    def _micro_score(sl: str) -> float:
                        st = static_scores[sl]
                        sc = session_centroids.get(sl)
                        if sc is not None and sc.shape == emb.shape:
                            return 0.50 * st + 0.50 * float(np.dot(emb, sc))
                        return st

                    if len(local_slugs) == 2:
                        ranked = sorted(
                            ((_micro_score(sl), profiles[sl]) for sl in local_slugs),
                            key=lambda x: x[0],
                            reverse=True,
                        )
                        (top_sc, top_p), (sec_sc, _) = ranked[0], ranked[1]
                        if top_sc >= 0.22 and (top_sc - sec_sc) >= 0.05 and outside_top < 0.42:
                            item["speaker"] = top_p.actor
                            item["speaker_slug"] = top_p.slug
                            item["speaker_sim"] = round(top_sc, 3)
                            item["speaker_source"] = "micro"
                            continue
                        # Backchannel sandwiched by A: mild acoustic lead for B confirms B's backchannel
                        if (
                            is_backchannel
                            and prev_slug in local_slugs
                            and prev_slug == next_slug
                            and prev_gap <= 1.2
                            and next_gap <= 1.2
                        ):
                            other_slug = next(sl for sl in local_slugs if sl != prev_slug)
                            sc_other = _micro_score(other_slug)
                            sc_same = _micro_score(str(prev_slug))
                            if sc_other >= 0.18 and (sc_other - sc_same) >= 0.03 and outside_top < 0.42:
                                other_p = profiles[other_slug]
                                item["speaker"] = other_p.actor
                                item["speaker_slug"] = other_p.slug
                                item["speaker_sim"] = round(sc_other, 3)
                                item["speaker_source"] = "micro"
                                continue

                # Contextual fallback for unembeddable/tiny (<0.22s) monologue continuations
                if (
                    prev_slug in local_slugs
                    and prev_slug == next_slug
                    and prev_gap <= (1.5 if len(local_slugs) == 1 else 0.8)
                    and next_gap <= (1.5 if len(local_slugs) == 1 else 0.8)
                    and (len(local_slugs) == 1 or not is_backchannel)
                ):
                    contradicted = False
                    if emb is not None:
                        same_sc = self._score_against_profile(emb, profiles[str(prev_slug)])
                        best_other = max(
                            (self._score_against_profile(emb, p) for sl, p in profiles.items() if sl != prev_slug),
                            default=-1.0,
                        )
                        if best_other >= 0.35 and (best_other - same_sc) >= 0.06:
                            contradicted = True
                    if not contradicted:
                        prof = profiles[str(prev_slug)]
                        item["speaker"] = prof.actor
                        item["speaker_slug"] = prof.slug
                        item["speaker_sim"] = None
                        item["speaker_source"] = "context"

            if out_session_centroids is not None:
                tail_embs: dict[str, list[np.ndarray]] = defaultdict(list)
                for item in transcripts:
                    sl = item.get("speaker_slug")
                    emb = item.get("_emb")
                    if (
                        sl in profiles
                        and emb is not None
                        and (
                            item.get("speaker_source") in ("global", "split")
                            or (item.get("speaker_source") == "local" and float(item.get("speaker_sim") or 0.0) >= 0.40)
                        )
                        and float(item.get("end", 0.0)) >= max(0.0, total_audio_sec - 25.0)
                    ):
                        tail_embs[str(sl)].append(emb)
                out_session_centroids.clear()
                for sl, vecs in tail_embs.items():
                    out_session_centroids[sl] = l2_normalize(np.mean(vecs, axis=0))
        finally:
            for item in transcripts:
                item.pop("_emb", None)
            for item in expanded:
                item.pop("_emb", None)

        return transcripts

    def enroll_from_pcm(
        self,
        actor: str,
        audio_16k: np.ndarray,
        start_sec: float,
        end_sec: float,
        chunk_name: str,
        text: str = "",
        sr: int = 16000,
        series_title: str = "BBAU Livestream",
        reassigned_from: str | None = None,
    ) -> dict[str, Any]:
        """
        Atomically saves a WAV + JSON sample into `~/.comfort_watch/voiceprints/<actor_slug>/`
        and rebuilds `voiceprint.npy` + `actor.json` while preserving cross-show metadata.
        """
        clean_actor = actor.strip()
        if not clean_actor:
            raise ValueError("Actor name must not be empty.")
        if end_sec <= start_sec:
            raise ValueError("end_sec must be greater than start_sec.")

        audio_arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        total_sec = len(audio_arr) / float(sr)
        s0 = max(0.0, min(total_sec, float(start_sec)))
        s1 = max(s0, min(total_sec, float(end_sec)))
        if (s1 - s0) < MIN_EMBED_SECONDS:
            raise ValueError(f"Selected audio range is shorter than {MIN_EMBED_SECONDS:.2f}s.")

        i0 = max(0, int(round(s0 * sr)))
        i1 = min(len(audio_arr), int(round(s1 * sr)))
        sl = audio_arr[i0:i1]

        # Multi-window inlier averaging for >3s selections (handles brief pauses/crosstalk)
        sub_embs = self._extract_subwindow_embeddings(audio_arr, s0, s1, sr=sr)
        if not sub_embs:
            raise ValueError("Could not extract valid speaker embedding from selection (silence or too short).")

        prelim_seg = l2_normalize(np.mean(sub_embs, axis=0))
        seg_inliers = [e for e in sub_embs if float(np.dot(e, prelim_seg)) >= 0.40] or sub_embs
        emb = l2_normalize(np.mean(seg_inliers, axis=0))
        seg_consistency = float(np.mean([float(np.dot(e, emb)) for e in seg_inliers]))

        a_slug = slugify_actor(clean_actor)
        actor_dir = self.voiceprints_dir / a_slug
        samples_dir = actor_dir / "samples"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(chunk_name).stem) or "chunk"
        sample_id = f"{stamp}_{safe_stem}_{s0:.2f}_{s1:.2f}_{uuid.uuid4().hex[:6]}"
        wav_path = samples_dir / f"{sample_id}.wav"
        json_path = samples_dir / f"{sample_id}.json"
        now_iso = _utc_now_iso()

        with self._io_lock:
            existing_shows: list[str] = []
            existing_shows_lower: set[str] = set()
            actor_json_path = actor_dir / "actor.json"
            if actor_json_path.exists():
                try:
                    prev_meta = json.loads(actor_json_path.read_text(encoding="utf-8"))
                    for sh in prev_meta.get("shows") or []:
                        sh_clean = str(sh).strip()
                        if sh_clean and sh_clean.lower() not in existing_shows_lower:
                            existing_shows_lower.add(sh_clean.lower())
                            existing_shows.append(sh_clean)
                except Exception:
                    pass

            sha256 = _atomic_write_wav_16k(wav_path, sl, sr=sr)
            dur_sec = round((i1 - i0) / float(sr), 2)
            rec: dict[str, Any] = {
                "sampleId": sample_id,
                "actor": clean_actor,
                "actorSlug": a_slug,
                "seriesTitle": series_title,
                "episodeId": chunk_name,
                "startSec": round(s0, 2),
                "endSec": round(s1, 2),
                "durationSec": dur_sec,
                "text": (text or "").strip(),
                "sampleRate": sr,
                "speechSecUsed": dur_sec,
                "windowCount": len(seg_inliers),
                "consistencyScore": round(seg_consistency, 4),
                "model": self.model_name,
                "source": "stream_parser_enroll",
                "audioFile": f"samples/{sample_id}.wav",
                "audioSha256": sha256,
                "createdAt": now_iso,
                "embedding": [round(float(x), 6) for x in emb.tolist()],
            }
            if reassigned_from and reassigned_from.strip():
                rec["reassignedFrom"] = reassigned_from.strip()
            _atomic_write_text(json_path, json.dumps(rec, indent=2, ensure_ascii=False))

            # Rebuild voiceprint.npy + actor.json (matches netflix_analyzer.py schemaVersion=1)
            embs: list[np.ndarray] = []
            sample_summaries: list[dict[str, Any]] = []
            total_speech = 0.0
            total_windows = 0
            shows_list = list(existing_shows)
            shows_lower = set(existing_shows_lower)

            for jf in sorted(samples_dir.glob("*.json")):
                try:
                    d = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                raw = d.get("embedding")
                if not isinstance(raw, list) or len(raw) != emb.shape[0]:
                    continue
                vec = l2_normalize(np.asarray(raw, dtype=np.float32))
                if not np.all(np.isfinite(vec)):
                    continue
                embs.append(vec)
                total_speech += float(d.get("speechSecUsed") or 0.0)
                total_windows += int(d.get("windowCount") or 1)
                sh_title = str(d.get("seriesTitle") or "").strip()
                if sh_title and sh_title.lower() not in shows_lower:
                    shows_lower.add(sh_title.lower())
                    shows_list.append(sh_title)
                sample_summaries.append({k: v for k, v in d.items() if k != "embedding"})

            if series_title and series_title.lower() not in shows_lower:
                shows_list.append(series_title)

            prelim = l2_normalize(np.mean(embs, axis=0))
            inliers = [e for e in embs if float(np.dot(e, prelim)) >= 0.35] or embs
            centroid = l2_normalize(np.mean(inliers, axis=0))
            consistency = float(np.mean([float(np.dot(e, centroid)) for e in inliers]))

            _atomic_save_npy(actor_dir / "voiceprint.npy", centroid)

            manifest = {
                "schemaVersion": 1,
                "actor": clean_actor,
                "actorSlug": a_slug,
                "model": self.model_name,
                "embeddingDim": int(centroid.shape[0]),
                "sampleCount": len(sample_summaries),
                "embeddingWindows": int(total_windows),
                "speechSecUsed": round(total_speech, 2),
                "consistencyScore": round(consistency, 4),
                "shows": shows_list,
                "centroid": [round(float(x), 6) for x in centroid.tolist()],
                "samples": sample_summaries,
                "updatedAt": now_iso,
            }
            _atomic_write_text(actor_json_path, json.dumps(manifest, indent=2, ensure_ascii=False))

            with self._profiles_lock:
                self._profiles_sig = None

        return manifest