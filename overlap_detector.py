from __future__ import annotations

import os
import threading
import urllib.request
import uuid
from pathlib import Path
from typing import Sequence

import numpy as np

from speaker_id import DEFAULT_MODELS_DIR

OVERLAP_MODEL_URL = (
    "https://huggingface.co/onnx-community/pyannote-segmentation-3.0"
    "/resolve/main/onnx/model.onnx"
)
OVERLAP_MODEL_PATH = DEFAULT_MODELS_DIR / "pyannote_segmentation_3_0" / "model.onnx"


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _normalize_cue_spans(cues: Sequence | None, total_dur: float) -> list[tuple[float, float]]:
    """Normalizes Whisper dict cues or (start, end, text) SRT tuples into sorted (start, end) spans."""
    if not cues:
        return []
    spans: list[tuple[float, float]] = []
    for item in cues:
        if isinstance(item, dict):
            cs = float(item.get("start", 0.0))
            ce = float(item.get("end", 0.0))
        else:
            cs = float(item[0])
            ce = float(item[1])
        cs = max(0.0, min(total_dur, cs))
        ce = max(0.0, min(total_dur, ce))
        if ce > cs:
            spans.append((cs, ce))
    spans.sort()
    return spans


def _snap_cuts_to_cues(
    items: list[tuple[float, float, float, float]],
    cue_spans: list[tuple[float, float]],
    total_dur: float,
    max_snap_sec: float = 2.5,
) -> list[tuple[float, float]]:
    """
    Snaps padded cut boundaries `(raw_s, raw_e, ps, pe)` to Whisper/SRT cue edges:
    - If only padding clipped a clean neighboring cue, retreats the pad so the clean sentence stays intact.
    - If actual overlap fell inside a cue within `max_snap_sec` of its boundary, expands outward to cut the whole cue cleanly.
    """
    snapped: list[tuple[float, float]] = []
    for raw_s, raw_e, ps, pe in items:
        for i, (cs, ce) in enumerate(cue_spans):
            if cs < ps < ce:
                if ce <= raw_s + 0.05:
                    ps = min(raw_s, ce + 0.05)
                elif (raw_s - cs) <= max_snap_sec:
                    prev_ce = cue_spans[i - 1][1] if i > 0 else 0.0
                    margin = min(0.10, max(0.0, (cs - prev_ce) * 0.5)) if i > 0 else 0.10
                    ps = max(0.0, cs - margin)
                break

        for i, (cs, ce) in enumerate(cue_spans):
            if cs < pe < ce:
                if cs >= raw_e - 0.05:
                    pe = max(raw_e, cs - 0.05)
                elif (ce - raw_e) <= max_snap_sec:
                    next_cs = cue_spans[i + 1][0] if (i + 1) < len(cue_spans) else total_dur
                    margin = min(0.10, max(0.0, (next_cs - ce) * 0.5)) if (i + 1) < len(cue_spans) else 0.10
                    pe = min(total_dur, ce + margin)
                break

        if pe > ps:
            snapped.append((ps, pe))
    return snapped


def _merge_and_filter_solo_islands(
    spans: list[tuple[float, float]],
    total_dur: float,
    min_solo_sec: float = 4.0,
) -> list[tuple[float, float, float]]:
    """Merges overlapping cuts and absorbs any surviving solo gaps shorter than `min_solo_sec`."""
    if not spans:
        return []

    ordered = sorted(spans, key=lambda x: x[0])
    merged: list[tuple[float, float]] = []
    gap_lim = max(0.0, min_solo_sec)

    for s, e in ordered:
        s = max(0.0, min(total_dur, s))
        e = max(0.0, min(total_dur, e))
        if e <= s:
            continue
        if merged and (s - merged[-1][1]) < gap_lim:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        elif merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    if merged and gap_lim > 0.0:
        if 0.0 < merged[0][0] < gap_lim:
            merged[0] = (0.0, merged[0][1])
        if merged[-1][1] < total_dur and (total_dur - merged[-1][1]) < gap_lim:
            merged[-1] = (merged[-1][0], total_dur)

    return [(round(s, 3), round(e, 3), round(e - s, 3)) for s, e in merged if e > s]


class OverlapDetector:
    """CPU ONNX overlapped-speech detector using pyannote/segmentation-3.0 powerset classes 4, 5, 6."""

    def __init__(self, model_path: Path = OVERLAP_MODEL_PATH):
        self.model_path = Path(model_path).expanduser()
        self._lock = threading.RLock()
        self._session = None
        self._input_name: str = ""

    def _ensure_model_file(self) -> Path:
        if self.model_path.exists() and self.model_path.stat().st_size > 1_000_000:
            return self.model_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.model_path.with_name(f".{self.model_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            print(f"[Overlap] Downloading pyannote-segmentation-3.0 ONNX (~6 MB) to {self.model_path}...")
            with urllib.request.urlopen(OVERLAP_MODEL_URL, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            os.replace(tmp, self.model_path)
        finally:
            tmp.unlink(missing_ok=True)
        return self.model_path

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort

            model_file = self._ensure_model_file()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
            self._session = ort.InferenceSession(
                str(model_file),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name

    def detect_overlaps(
        self,
        audio_16k: np.ndarray | None,
        total_dur: float = 60.0,
        sr: int = 16000,
        prob_threshold: float = 0.50,
        min_overlap_sec: float = 0.6,
        merge_gap_sec: float = 2.5,
        pad_before: float = 0.15,
        pad_after: float = 0.20,
        cues: Sequence | None = None,
        min_solo_sec: float = 4.0,
        max_chunk_ratio: float = 0.25,
        chaos_window_sec: float = 60.0,
        max_snap_sec: float = 2.5,
    ) -> list[tuple[float, float, float]]:
        """
        Returns merged `(start, end, dur)` intervals where 2+ speakers talk simultaneously:
        - Drops ultra-brief frame blips (`< 0.20s`), bridges nearby bursts, and requires `min_overlap_sec`
          of actual simultaneous speech.
        - Applies a chunk-level chaos ceiling (`max_chunk_ratio` per `chaos_window_sec` window) to
          cut overcrowded rooms cleanly instead of keeping fragmented scraps.
        - Optionally snaps cut edges to Whisper/SRT `cues` and absorbs surviving solo islands `< min_solo_sec`.
        """
        if audio_16k is None or len(audio_16k) < sr:
            return []
        self._ensure_session()

        arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        win_sec, hop_sec = 10.0, 5.0
        win_samples = int(win_sec * sr)
        hop_samples = int(hop_sec * sr)

        # Accumulate frame overlap probabilities onto a 20 ms timeline grid
        grid_step = 0.02
        n_bins = max(1, int(np.ceil(total_dur / grid_step)))
        prob_sum = np.zeros(n_bins, dtype=np.float32)
        prob_cnt = np.zeros(n_bins, dtype=np.float32)

        starts = list(range(0, max(1, len(arr) - win_samples + 1), hop_samples))
        if len(arr) > win_samples and starts[-1] + win_samples < len(arr):
            starts.append(len(arr) - win_samples)

        with self._lock:
            for s_idx in starts:
                chunk = arr[s_idx : s_idx + win_samples]
                actual_dur = len(chunk) / float(sr)
                if len(chunk) < win_samples:
                    chunk = np.pad(chunk, (0, win_samples - len(chunk)))

                logits = self._session.run(
                    None, {self._input_name: chunk[None, None, :]}
                )[0][0]  # shape: (num_frames, 7)
                probs = _softmax(logits)
                overlap_p = probs[:, 4] + probs[:, 5] + probs[:, 6]

                frame_times = (s_idx / float(sr)) + (
                    (np.arange(len(overlap_p)) + 0.5) * (win_sec / float(len(overlap_p)))
                )
                valid_lim = min(total_dur, (s_idx / float(sr)) + actual_dur)
                for t_sec, p_val in zip(frame_times, overlap_p):
                    if t_sec > valid_lim:
                        break
                    b = min(n_bins - 1, int(t_sec / grid_step))
                    prob_sum[b] += float(p_val)
                    prob_cnt[b] += 1.0

        avg_prob = np.divide(prob_sum, np.maximum(prob_cnt, 1.0))
        active = avg_prob >= prob_threshold

        # 1. Extract raw overlap runs, dropping tiny <0.20s frame blips
        min_blip_sec = min(0.20, min_overlap_sec)
        raw_spans: list[tuple[float, float]] = []
        run_start: float | None = None
        for idx, is_ov in enumerate(active):
            if is_ov and run_start is None:
                run_start = idx * grid_step
            elif not is_ov and run_start is not None:
                run_end = min(total_dur, idx * grid_step)
                if (run_end - run_start) >= min_blip_sec:
                    raw_spans.append((run_start, run_end))
                run_start = None
        if run_start is not None and (total_dur - run_start) >= min_blip_sec:
            raw_spans.append((run_start, total_dur))

        if not raw_spans:
            return []

        # 2. Chunk-level chaos ceiling (whole chunk when <= 1.25x window, else per 60s window)
        chaos_spans: list[tuple[float, float]] = []
        if max_chunk_ratio > 0.0:
            if total_dur <= chaos_window_sec * 1.25:
                total_ov = sum(e - s for s, e in raw_spans)
                if total_dur > 0.0 and (total_ov / total_dur) >= max_chunk_ratio:
                    return [(0.0, round(total_dur, 3), round(total_dur, 3))]
            else:
                w_start = 0.0
                while w_start < total_dur:
                    w_end = min(total_dur, w_start + chaos_window_sec)
                    w_dur = w_end - w_start
                    if w_dur >= 10.0:
                        w_ov = sum(
                            max(0.0, min(e, w_end) - max(s, w_start))
                            for s, e in raw_spans
                            if e > w_start and s < w_end
                        )
                        if (w_ov / w_dur) >= max_chunk_ratio:
                            chaos_spans.append((w_start, w_end))
                    w_start = w_end

        # 3. Bridge nearby overlap bursts while tracking actual summed overlap duration
        merged: list[tuple[float, float, float]] = []  # (start, end, actual_ov_sec)
        for s, e in raw_spans:
            dur = e - s
            if merged and (s - merged[-1][1]) <= merge_gap_sec:
                ps, pe, prev_ov = merged[-1]
                merged[-1] = (ps, max(pe, e), prev_ov + dur)
            else:
                merged.append((s, e, dur))

        # 4. Build padded candidate cuts + chaos windows
        cut_items: list[tuple[float, float, float, float]] = []
        for s, e, actual_ov in merged:
            if actual_ov < min_overlap_sec:
                continue
            cut_items.append((s, e, max(0.0, s - pad_before), min(total_dur, e + pad_after)))
        for ws, we in chaos_spans:
            cut_items.append((ws, we, ws, we))

        if not cut_items:
            return []

        # 5. Snap padded edges to Whisper/SRT cue boundaries (when provided)
        cue_spans = _normalize_cue_spans(cues, total_dur)
        if cue_spans:
            snapped = _snap_cuts_to_cues(cut_items, cue_spans, total_dur, max_snap_sec=max_snap_sec)
        else:
            snapped = [(ps, pe) for _, _, ps, pe in cut_items]

        # 6. Merge overlapping spans and absorb surviving solo islands < min_solo_sec
        return _merge_and_filter_solo_islands(snapped, total_dur, min_solo_sec=min_solo_sec)


if __name__ == "__main__":
    import argparse
    from media_utils import parse_srt_cues
    from speakers_cli import decode_pcm_16k

    ap = argparse.ArgumentParser(description="Preview overlapped-speech cuts on any video/audio file.")
    ap.add_argument("media", type=Path, help="Path to .mp4/.mkv/.wav file.")
    ap.add_argument("--threshold", type=float, default=0.50, help="Overlap prob threshold (default: 0.50).")
    ap.add_argument("--min-sec", type=float, default=0.6, help="Min actual overlap seconds per cut (default: 0.6).")
    ap.add_argument("--gap", type=float, default=2.5, help="Max gap seconds to bridge bursts (default: 2.5).")
    ap.add_argument("--min-solo", type=float, default=4.0, help="Absorb solo islands shorter than N sec (default: 4.0).")
    ap.add_argument(
        "--max-chunk-ratio",
        type=float,
        default=0.25,
        help="Cut full 60s window when actual overlap ratio >= R (default: 0.25; 0 disables).",
    )
    ap.add_argument("--no-snap", action="store_true", help="Disable SRT cue-boundary snapping.")
    ap.add_argument("--limit", type=int, default=40, help="Max spans to print (0 = all).")
    args = ap.parse_args()

    pcm = decode_pcm_16k(args.media)
    dur = len(pcm) / 16000.0
    srt_path = args.media.with_suffix(".srt")
    cues = parse_srt_cues(srt_path) if srt_path.exists() else []

    cuts = OverlapDetector().detect_overlaps(
        pcm,
        total_dur=dur,
        prob_threshold=args.threshold,
        min_overlap_sec=args.min_sec,
        merge_gap_sec=args.gap,
        cues=(None if args.no_snap else cues),
        min_solo_sec=args.min_solo,
        max_chunk_ratio=args.max_chunk_ratio,
    )

    # Compute surviving solo segments for jump-cut comfort stats
    solos: list[float] = []
    cursor = 0.0
    for s, e, _ in cuts:
        if s > cursor + 0.05:
            solos.append(s - cursor)
        cursor = max(cursor, e)
    if dur > cursor + 0.05:
        solos.append(dur - cursor)

    total_cut = sum(d for _, _, d in cuts)
    pct = 100.0 * total_cut / max(dur, 1.0)
    solo_summary = (
        f"surviving solo spans={len(solos)} (min={min(solos):.1f}s, avg={sum(solos)/len(solos):.1f}s)"
        if solos
        else "surviving solo spans=0"
    )
    print(f"{len(cuts)} overlap cut(s) ({total_cut:.1f}s / {dur:.1f}s = {pct:.1f}%) | {solo_summary}:")
    shown = cuts if args.limit <= 0 else cuts[: args.limit]
    for s, e, d in shown:
        preview = " / ".join(" ".join(t.split()) for cs, ce, t in cues if ce > s and cs < e)[:120]
        print(f"  {int(s // 60):02d}:{s % 60:05.2f}-{int(e // 60):02d}:{e % 60:05.2f} ({d:5.1f}s) | {preview}")