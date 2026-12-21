from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speaker_id import DEFAULT_VOICEPRINTS_DIR, SpeakerIdentifier, l2_normalize, slugify_actor
from speakers_cli import decode_pcm_16k

SR = 16000
FRAME_WIN = int(0.020 * SR)  # 20ms = 320 samples
FREQS = np.fft.rfftfreq(FRAME_WIN, d=1.0 / SR)
HANN = np.hanning(FRAME_WIN).astype(np.float32)
TOTAL_MASK = FREQS >= 100.0
HF_MASK = FREQS >= 3500.0
FLAT_MASK = (FREQS >= 500.0) & (FREQS <= 7500.0)

BB_PA_RE = re.compile(
    r"\b(this is big brother|housemates|free to roam|diary room|storage room|"
    r"microphone|to the bedroom|to the garden|change your batter)\b",
    re.I,
)
_BAT_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_BAT_METACHAR_RE = re.compile(r"[&|<>^!]")


def _sanitize_bat_arg(
    value: str,
    *,
    strip_metachars: bool = True,
    max_len: int | None = None,
) -> str:
    """Flattens whitespace/newlines, neutralizes quotes/%, and strips cmd.exe metacharacters."""
    cleaned = _BAT_CONTROL_RE.sub(" ", str(value))
    cleaned = " ".join(cleaned.split())
    cleaned = cleaned.replace('"', "'")
    if strip_metachars:
        cleaned = _BAT_METACHAR_RE.sub(" ", cleaned)
        cleaned = " ".join(cleaned.split())
    if max_len is not None:
        cleaned = cleaned[:max_len].rstrip()
    if not re.fullmatch(r"[A-Za-z]:\\", cleaned):
        cleaned = cleaned.rstrip("\\")
    return cleaned.replace("%", "%%")


def _sanitize_bat_rem(value: str) -> str:
    """Flattens control chars/newlines and neutralizes % and line-continuing ^ in rem comments."""
    cleaned = _BAT_CONTROL_RE.sub(" ", str(value))
    return " ".join(cleaned.split()).replace("%", "%%").rstrip("^").rstrip()


@dataclass
class RawCandidate:
    speaker: str
    speaker_slug: str
    mp4_path: Path
    start: float
    end: float
    text: str
    tag: str  # "global" or "PA-text"
    json_sim: float
    cue_gaps: list[tuple[float, float]]
    prev_diff_gap: float
    next_diff_gap: float


@dataclass
class AuditedCandidate:
    raw: RawCandidate
    score: float
    p90_db: float
    snr_db: float
    active_ratio: float
    hf_median: float
    clanks: int
    full_sim: float
    min_target_sim: float
    min_margin: float
    internal_consist: float
    worst_rival: str


def _frame_rms_db(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_frames = len(audio) // FRAME_WIN
    if n_frames == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    frames = audio[: n_frames * FRAME_WIN].reshape(n_frames, FRAME_WIN)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    return frames, db


def _longest_true_run(mask: np.ndarray) -> int:
    best = cur = 0
    for val in mask:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _count_events(mask: np.ndarray, merge_gap_frames: int = 3) -> int:
    events = 0
    gap = merge_gap_frames + 1
    for val in mask:
        if val:
            if gap > merge_gap_frames:
                events += 1
            gap = 0
        else:
            gap += 1
    return events


def _chunk_noise_floor_db(chunk_pcm: np.ndarray) -> float:
    _, db = _frame_rms_db(chunk_pcm)
    if len(db) == 0:
        return -60.0
    valid = db[db > -80.0]
    if len(valid) < 10:
        return -60.0
    return float(np.percentile(valid, 10))


def _audit_dsp(
    chunk_pcm: np.ndarray,
    cand: RawCandidate,
    floor_db: float,
    is_bb: bool = False,
) -> tuple[dict | None, str | None]:
    total_sec = len(chunk_pcm) / float(SR)
    s = max(0.0, cand.start)
    e = min(total_sec, cand.end)
    min_dur = 2.0 if is_bb else 2.4
    if (e - s) < min_dur:
        return None, "too_short"

    seg = chunk_pcm[int(round(s * SR)) : int(round(e * SR))]
    frames, frame_db = _frame_rms_db(seg)
    if len(frames) < 25:
        return None, "too_few_frames"

    rms = np.power(10.0, frame_db / 20.0)
    p90_db = float(np.percentile(frame_db, 90))
    if p90_db < -36.0:
        return None, f"too_quiet({p90_db:.1f}dB)"

    snr_db = p90_db - floor_db
    if snr_db < 10.0:
        return None, f"low_snr({snr_db:.1f}dB)"

    clip_ratio = float(np.mean(np.abs(seg) >= 0.98))
    if clip_ratio > 0.005:
        return None, f"clipped({clip_ratio * 100:.2f}%)"

    active_thresh_db = max(-45.0, p90_db - 16.5)
    active_mask = frame_db >= active_thresh_db
    active_ratio = float(np.mean(active_mask))
    min_active = 0.40 if is_bb else 0.55
    if active_ratio < min_active:
        return None, f"sparse_speech({active_ratio * 100:.0f}%)"

    act_idx = np.where(active_mask)[0]
    if len(act_idx) < 20:
        return None, "no_active_core"
    core_quiet = ~active_mask[act_idx[0] : act_idx[-1] + 1]
    max_gap_sec = _longest_true_run(core_quiet) * 0.02
    max_allowed_gap = 1.40 if is_bb else 0.95
    if max_gap_sec > max_allowed_gap:
        return None, f"long_pause({max_gap_sec:.2f}s)"

    # FFT spectral analysis on 20ms frames
    spec = np.abs(np.fft.rfft(frames * HANN[None, :], axis=1)) ** 2
    total_pow = np.sum(spec[:, TOTAL_MASK], axis=1) + 1e-12
    hf_pow = np.sum(spec[:, HF_MASK], axis=1)
    hf_ratio = hf_pow / total_pow

    flat_band = spec[:, FLAT_MASK] + 1e-12
    sfm = np.exp(np.mean(np.log(flat_band), axis=1)) / np.mean(flat_band, axis=1)

    # 1. Sustained hiss / aerosol spray / mic rub / running water
    hiss_mask = active_mask & (sfm >= 0.28) & (hf_ratio >= 0.35)
    longest_hiss_sec = _longest_true_run(hiss_mask) * 0.02
    hiss_frac = float(np.sum(hiss_mask)) / max(1, int(np.sum(active_mask)))
    if longest_hiss_sec >= 0.36 or hiss_frac > 0.18:
        return None, f"hiss_spray(max={longest_hiss_sec:.2f}s,{hiss_frac * 100:.0f}%)"

    # 2. Impulsive dish clatter / metallic bangs / mic thumps
    onset_db = np.diff(frame_db, prepend=frame_db[0])
    crest = np.max(np.abs(frames), axis=1) / np.maximum(rms, 1e-7)
    clank_mask = (
        (frame_db >= (p90_db - 6.0))
        & (hf_ratio >= 0.42)
        & ((onset_db >= 11.0) | (crest >= 6.5))
    )
    severe_clank = (
        (frame_db >= (p90_db - 2.0))
        & (hf_ratio >= 0.58)
        & ((onset_db >= 13.0) | (crest >= 7.0))
    )
    clanks = _count_events(clank_mask, merge_gap_frames=3)
    if clanks >= 2 or bool(np.any(severe_clank)):
        return None, f"clatter_bang(hits={max(clanks, 1)})"

    # 3. Untranscribed interjection sitting inside a stitched inter-cue gap
    for gs, ge in cand.cue_gaps:
        if (ge - gs) < 0.28:
            continue
        mid = chunk_pcm[int(round((gs + 0.06) * SR)) : int(round((ge - 0.06) * SR))]
        _, g_db = _frame_rms_db(mid)
        if len(g_db) >= 4:
            gap_loud = g_db >= max(-35.0, p90_db - 10.0)
            if _longest_true_run(gap_loud) * 0.02 >= 0.12:
                return None, f"gap_interjection({gs:.2f}-{ge:.2f}s)"

    # 4. Outer boundary bleed: ONLY check when a different-speaker cue sits within 0.45s
    if cand.prev_diff_gap < 0.45:
        a = max(0.0, s - min(0.24, cand.prev_diff_gap))
        b = max(0.0, s - 0.05)
        if (b - a) >= 0.10:
            _, e_db = _frame_rms_db(chunk_pcm[int(round(a * SR)) : int(round(b * SR))])
            if len(e_db) >= 4 and float(np.percentile(e_db, 80)) > max(-32.0, p90_db - 6.0):
                return None, f"lead_edge_bleed({float(np.percentile(e_db, 80)):.1f}dB)"

    if cand.next_diff_gap < 0.45:
        a = min(total_sec, e + 0.05)
        b = min(total_sec, e + min(0.24, cand.next_diff_gap))
        if (b - a) >= 0.10:
            _, e_db = _frame_rms_db(chunk_pcm[int(round(a * SR)) : int(round(b * SR))])
            if len(e_db) >= 4 and float(np.percentile(e_db, 80)) > max(-32.0, p90_db - 6.0):
                return None, f"tail_edge_bleed({float(np.percentile(e_db, 80)):.1f}dB)"

    hf_median = float(np.median(hf_ratio[active_mask]))
    return {
        "p90_db": p90_db,
        "snr_db": snr_db,
        "active_ratio": active_ratio,
        "hf_median": hf_median,
        "clanks": clanks,
    }, None


def _score_all(sid: SpeakerIdentifier, profiles: dict, emb: np.ndarray, target_slug: str) -> tuple[float, float, str]:
    t_score = sid._score_against_profile(emb, profiles[target_slug])
    best_other_score = -1.0
    best_other_name = "-"
    for slg, prof in profiles.items():
        if slg == target_slug:
            continue
        sc = sid._score_against_profile(emb, prof)
        if sc > best_other_score:
            best_other_score = sc
            best_other_name = prof.actor
    return t_score, best_other_score, best_other_name


def _audit_subwindows(
    sid: SpeakerIdentifier,
    profiles: dict,
    chunk_pcm: np.ndarray,
    cand: RawCandidate,
    is_bb: bool = False,
    min_win_sim: float = 0.35,
    min_full_sim: float = 0.45,
    min_rival_margin: float = 0.03,
    min_internal_consist: float = 0.56,
) -> tuple[dict | None, str | None]:
    target_slug = cand.speaker_slug
    if target_slug not in profiles:
        return None, "profile_missing"

    s, e = cand.start, cand.end
    full_seg = chunk_pcm[int(round(s * SR)) : int(round(e * SR))]
    full_emb = sid.embed_pcm_16k(full_seg, sr=SR, min_seconds=1.2)
    if full_emb is None:
        return None, "full_embed_failed"

    full_sim, full_rival_sim, full_rival_name = _score_all(sid, profiles, full_emb, target_slug)
    full_margin = full_sim - full_rival_sim

    eff_full_min = 0.38 if is_bb else min_full_sim
    eff_win_min = 0.30 if is_bb else min_win_sim
    eff_consist = 0.48 if is_bb else min_internal_consist

    if full_sim < eff_full_min:
        return None, f"weak_full({full_sim:.2f})"
    if full_margin < (0.04 if is_bb else 0.05):
        return None, f"full_rival({full_rival_name}:{full_rival_sim:.2f} vs {full_sim:.2f})"

    win_sec, hop_sec = 1.2, 0.5
    spans: list[tuple[float, float]] = []
    t = s
    while t + 0.70 <= e:
        w_end = min(e, t + win_sec)
        if (w_end - t) >= 0.70:
            spans.append((t, w_end))
        if w_end >= e:
            break
        t += hop_sec
    if spans and (e - spans[-1][1]) > 0.15 and (e - win_sec) > s:
        spans.append((max(s, e - win_sec), e))

    win_embs: list[np.ndarray] = []
    min_target = 1.0
    min_margin = 1.0
    worst_rival = full_rival_name

    for ws, we in spans:
        sl = chunk_pcm[int(round(ws * SR)) : int(round(we * SR))]
        emb = sid.embed_pcm_16k(sl, sr=SR, min_seconds=0.45)
        if emb is None:
            continue
        win_embs.append(emb)

        t_score, best_other_score, best_other_name = _score_all(sid, profiles, emb, target_slug)
        margin = t_score - best_other_score
        if t_score < min_target:
            min_target = t_score
        if margin < min_margin:
            min_margin = margin
            worst_rival = best_other_name

        if margin < min_rival_margin:
            return None, f"crosstalk({best_other_name}:{best_other_score:.2f} vs {t_score:.2f}@{ws - s:.1f}s)"
        if t_score < eff_win_min:
            return None, f"weak_window({t_score:.2f}@{ws - s:.1f}s)"

    if len(win_embs) < 2:
        return None, "insufficient_voiced_windows"

    mean_emb = l2_normalize(np.mean(win_embs, axis=0))
    internal_consist = min(float(np.dot(w, mean_emb)) for w in win_embs)
    if internal_consist < eff_consist:
        return None, f"unstable_voice(consist={internal_consist:.2f})"

    return {
        "full_sim": full_sim,
        "min_target_sim": min_target,
        "min_margin": min_margin,
        "internal_consist": internal_consist,
        "worst_rival": worst_rival,
    }, None


def _diff_speaker_gaps(cues: list[dict], start_idx: int, end_idx: int, spk_slug: str) -> tuple[float, float]:
    s = float(cues[start_idx]["start"])
    e = float(cues[end_idx]["end"])
    prev_diff = 9.9
    if start_idx > 0 and cues[start_idx - 1].get("speaker_slug") != spk_slug:
        prev_diff = max(0.0, s - float(cues[start_idx - 1]["end"]))
    next_diff = 9.9
    if end_idx + 1 < len(cues) and cues[end_idx + 1].get("speaker_slug") != spk_slug:
        next_diff = max(0.0, float(cues[end_idx + 1]["start"]) - e)
    return prev_diff, next_diff


def collect_raw_candidates(
    seg_dir: Path,
    target_names: dict[str, str],
) -> dict[str, list[RawCandidate]]:
    cands: dict[str, list[RawCandidate]] = {slug: [] for slug in target_names}
    bb_slug = slugify_actor("Big Brother")

    for jf in sorted(seg_dir.glob("chunk_*.json")):
        mp4 = jf.with_suffix(".mp4")
        if not mp4.exists() or mp4.stat().st_size == 0:
            continue
        try:
            cues = json.loads(jf.read_text(encoding="utf-8")).get("transcripts", [])
        except Exception:
            continue
        if not cues:
            continue

        seen_spans: set[tuple[str, float, float]] = set()

        def _add(c: RawCandidate) -> None:
            key = (c.speaker_slug, round(c.start, 2), round(c.end, 2))
            if key not in seen_spans:
                seen_spans.add(key)
                cands[c.speaker_slug].append(c)

        for i, c in enumerate(cues):
            spk_slug = str(c.get("speaker_slug") or "")
            src = str(c.get("speaker_source") or "")
            text = str(c.get("text", "")).strip()
            s0, e0 = float(c["start"]), float(c["end"])

            # 1. Big Brother PA phrase scan (catches PA lines even if unlabeled or split)
            if bb_slug in target_names and (spk_slug == bb_slug or BB_PA_RE.search(text)):
                j = i
                texts = [text]
                gaps: list[tuple[float, float]] = []
                while j + 1 < len(cues):
                    gap = float(cues[j + 1]["start"]) - float(cues[j]["end"])
                    nxt_sl = cues[j + 1].get("speaker_slug")
                    if gap <= 1.35 and nxt_sl in (None, "", bb_slug) and (float(cues[j + 1]["end"]) - s0) <= 12.0:
                        gaps.append((float(cues[j]["end"]), float(cues[j + 1]["start"])))
                        j += 1
                        texts.append(str(cues[j].get("text", "")).strip())
                    else:
                        break
                e_bb = float(cues[j]["end"])
                tag = "global" if spk_slug == bb_slug else "PA-text"
                p_diff, n_diff = _diff_speaker_gaps(cues, i, j, bb_slug)
                if 2.0 <= (e_bb - s0) <= 12.0:
                    base_sim = float(c.get("speaker_sim") or 0.55)
                    _add(
                        RawCandidate(
                            speaker=target_names[bb_slug],
                            speaker_slug=bb_slug,
                            mp4_path=mp4,
                            start=s0,
                            end=e_bb,
                            text=" ".join(texts),
                            tag=tag,
                            json_sim=base_sim,
                            cue_gaps=gaps,
                            prev_diff_gap=p_diff,
                            next_diff_gap=n_diff,
                        )
                    )
                    # Also test opening/closing 4.5s sub-crops on long PA lines to dodge housemate reactions
                    if (e_bb - s0) >= 5.5:
                        _add(
                            RawCandidate(
                                speaker=target_names[bb_slug],
                                speaker_slug=bb_slug,
                                mp4_path=mp4,
                                start=s0,
                                end=min(e_bb, s0 + 4.5),
                                text=" ".join(texts) + " [head]",
                                tag=tag,
                                json_sim=base_sim,
                                cue_gaps=[],
                                prev_diff_gap=p_diff,
                                next_diff_gap=9.9,
                            )
                        )
                        _add(
                            RawCandidate(
                                speaker=target_names[bb_slug],
                                speaker_slug=bb_slug,
                                mp4_path=mp4,
                                start=max(s0, e_bb - 4.5),
                                end=e_bb,
                                text=" ".join(texts) + " [tail]",
                                tag=tag,
                                json_sim=base_sim,
                                cue_gaps=[],
                                prev_diff_gap=9.9,
                                next_diff_gap=n_diff,
                            )
                        )

            # 2. Normal target speakers: start from global/split/local, stitch consecutive same-speaker cues
            if spk_slug not in target_names or src not in ("global", "split", "local"):
                continue

            min_dur = 2.0 if spk_slug == bb_slug else 2.5
            max_stitch_gap = 1.2 if spk_slug == bb_slug else 0.85

            # Emit standalone cue if >= min_dur and grounded (global/split)
            p_diff0, n_diff0 = _diff_speaker_gaps(cues, i, i, spk_slug)
            if src in ("global", "split") and min_dur <= (e0 - s0) <= 10.0 and p_diff0 >= 0.15 and n_diff0 >= 0.15:
                _add(
                    RawCandidate(
                        speaker=target_names[spk_slug],
                        speaker_slug=spk_slug,
                        mp4_path=mp4,
                        start=s0,
                        end=e0,
                        text=text,
                        tag=src,
                        json_sim=float(c.get("speaker_sim") or 0.0),
                        cue_gaps=[],
                        prev_diff_gap=p_diff0,
                        next_diff_gap=n_diff0,
                    )
                )

            # Stitch consecutive same-speaker cues (global/split/local), emitting clean prefixes too
            j = i
            has_anchor = src in ("global", "split")
            sims = [float(c.get("speaker_sim") or 0.0)]
            texts = [text]
            gaps: list[tuple[float, float]] = []
            while j + 1 < len(cues):
                nxt = cues[j + 1]
                nxt_src = str(nxt.get("speaker_source") or "")
                gap = float(nxt["start"]) - float(cues[j]["end"])
                if (
                    nxt.get("speaker_slug") == spk_slug
                    and nxt_src in ("global", "split", "local")
                    and gap <= max_stitch_gap
                    and (float(nxt["end"]) - s0) <= 10.0
                ):
                    gaps.append((float(cues[j]["end"]), float(nxt["start"])))
                    j += 1
                    if nxt_src in ("global", "split"):
                        has_anchor = True
                    sims.append(float(nxt.get("speaker_sim") or 0.0))
                    texts.append(str(nxt.get("text", "")).strip())
                    e_cur = float(cues[j]["end"])
                    p_diff, n_diff = _diff_speaker_gaps(cues, i, j, spk_slug)
                    if has_anchor and min_dur <= (e_cur - s0) <= 10.0 and p_diff >= 0.15 and n_diff >= 0.15:
                        _add(
                            RawCandidate(
                                speaker=target_names[spk_slug],
                                speaker_slug=spk_slug,
                                mp4_path=mp4,
                                start=s0,
                                end=e_cur,
                                text=" ".join(texts),
                                tag="global",
                                json_sim=sum(sims) / len(sims),
                                cue_gaps=list(gaps),
                                prev_diff_gap=p_diff,
                                next_diff_gap=n_diff,
                            )
                        )
                else:
                    break

    return cands


def main() -> int:
    ap = argparse.ArgumentParser(description="Find clean, crosstalk-free enrollment candidates from segments/.")
    ap.add_argument("--segments-dir", default="segments", help="Folder with chunk_*.mp4 and .json sidecars.")
    ap.add_argument("--voiceprints-dir", default=str(DEFAULT_VOICEPRINTS_DIR), help="Voiceprints directory (default: ./voice).")
    ap.add_argument("--targets", default="", help="Comma-separated speaker names (default: all enrolled speakers).")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--top", type=int, default=6, help="Max verified candidates to print per speaker.")
    ap.add_argument("--max-audit", type=int, default=80, help="Pre-filtered candidates to audio-audit per speaker.")
    ap.add_argument("--show-rejected", action="store_true", help="Show why candidates were rejected.")
    ap.add_argument("--check-overlap", action="store_true", help="Reject candidates containing overlapping speech via OverlapDetector.")
    ap.add_argument("--write-bat", default=None, help="Optional .bat output path with ready-to-edit enroll commands.")
    args = ap.parse_args()

    sid = SpeakerIdentifier(voiceprints_dir=Path(args.voiceprints_dir), device=args.device)
    profiles = sid.load_profiles()
    if not profiles:
        raise SystemExit(f"No voiceprints found in {args.voiceprints_dir}")

    bb_slug = slugify_actor("Big Brother")
    target_names: dict[str, str] = {}
    if args.targets.strip():
        for raw_name in args.targets.split(","):
            cleaned = raw_name.strip()
            if not cleaned:
                continue
            sl = slugify_actor(cleaned)
            display = profiles[sl].actor if sl in profiles else cleaned
            target_names[sl] = display
    else:
        target_names = {sl: prof.actor for sl, prof in profiles.items()}

    raw_by_speaker = collect_raw_candidates(Path(args.segments_dir), target_names)
    pcm_cache: dict[Path, tuple[np.ndarray, float]] = {}
    ov_detector = None
    ov_cache: dict[Path, list[tuple[float, float, float]]] = {}
    if args.check_overlap:
        from overlap_detector import OverlapDetector
        ov_detector = OverlapDetector()

    def _get_pcm(mp4: Path) -> tuple[np.ndarray, float]:
        if mp4 not in pcm_cache:
            pcm = decode_pcm_16k(mp4)
            pcm_cache[mp4] = (pcm, _chunk_noise_floor_db(pcm))
        return pcm_cache[mp4]

    safe_vp = _sanitize_bat_arg(str(args.voiceprints_dir), strip_metachars=False)
    bat_lines = [
        "@echo off",
        "setlocal",
        f'set "VP={safe_vp}"',
        'set "CLI=python speakers_cli.py --device cpu"',
        "",
    ]

    for sl, display in sorted(target_names.items(), key=lambda x: x[1]):
        is_bb = sl == bb_slug
        pool = sorted(
            raw_by_speaker.get(sl, []),
            key=lambda c: (c.json_sim, min(c.end - c.start, 7.0)),
            reverse=True,
        )[: args.max_audit]

        passed: list[AuditedCandidate] = []
        rejected: list[tuple[RawCandidate, str]] = []

        for cand in pool:
            try:
                pcm, floor_db = _get_pcm(cand.mp4_path)
            except Exception as e:
                rejected.append((cand, f"decode_err({e})"))
                continue

            dsp, dsp_err = _audit_dsp(pcm, cand, floor_db, is_bb=is_bb)
            if dsp_err or dsp is None:
                rejected.append((cand, dsp_err or "dsp_fail"))
                continue

            if ov_detector is not None:
                if cand.mp4_path not in ov_cache:
                    ov_cache[cand.mp4_path] = ov_detector.detect_overlaps(
                        pcm,
                        total_dur=len(pcm) / float(SR),
                        prob_threshold=0.50,
                        min_overlap_sec=0.25,
                        merge_gap_sec=0.5,
                        pad_before=0.0,
                        pad_after=0.0,
                        min_solo_sec=0.0,
                        max_chunk_ratio=0.0,
                    )
                ov_sec = sum(
                    max(0.0, min(cand.end, oe) - max(cand.start, os_s))
                    for os_s, oe, _ in ov_cache[cand.mp4_path]
                )
                if ov_sec >= 0.25:
                    rejected.append((cand, f"overlap_speech({ov_sec:.2f}s)"))
                    continue

            emb_stats, emb_err = _audit_subwindows(sid, profiles, pcm, cand, is_bb=is_bb)
            if emb_err or emb_stats is None:
                rejected.append((cand, emb_err or "embed_fail"))
                continue

            dur = cand.end - cand.start
            dur_bonus = 1.0 - abs(min(dur, 9.0) - 5.5) / 5.5
            score = (
                2.0 * emb_stats["full_sim"]
                + 1.5 * emb_stats["min_target_sim"]
                + 1.5 * min(0.25, emb_stats["min_margin"])
                + 1.2 * emb_stats["internal_consist"]
                + 0.015 * min(30.0, dsp["snr_db"])
                + 0.4 * dsp["active_ratio"]
                + 0.25 * dur_bonus
                - 0.3 * dsp["clanks"]
            )
            passed.append(
                AuditedCandidate(
                    raw=cand,
                    score=score,
                    p90_db=dsp["p90_db"],
                    snr_db=dsp["snr_db"],
                    active_ratio=dsp["active_ratio"],
                    hf_median=dsp["hf_median"],
                    clanks=dsp["clanks"],
                    full_sim=emb_stats["full_sim"],
                    min_target_sim=emb_stats["min_target_sim"],
                    min_margin=emb_stats["min_margin"],
                    internal_consist=emb_stats["internal_consist"],
                    worst_rival=emb_stats["worst_rival"],
                )
            )

        passed.sort(key=lambda x: x.score, reverse=True)
        final: list[AuditedCandidate] = []
        per_chunk: dict[str, int] = {}
        for item in passed:
            cname = item.raw.mp4_path.name
            if per_chunk.get(cname, 0) >= 2:
                continue
            overlaps = any(
                f.raw.mp4_path == item.raw.mp4_path
                and min(f.raw.end, item.raw.end) > max(f.raw.start, item.raw.start)
                for f in final
            )
            if overlaps:
                continue
            final.append(item)
            per_chunk[cname] = per_chunk.get(cname, 0) + 1
            if len(final) >= args.top:
                break

        print(f"\n=== {display} ({len(final)} clean / {len(pool)} audited, {len(rejected)} rejected) ===", flush=True)
        bat_lines.append(f"rem === {_sanitize_bat_rem(display)} ===")
        safe_display_bat = _sanitize_bat_arg(display, strip_metachars=True)
        for item in final:
            r = item.raw
            dur = r.end - r.start
            safe_txt = " ".join(_BAT_CONTROL_RE.sub(" ", r.text).split()).replace('"', "'")
            safe_mp4_bat = _sanitize_bat_arg(r.mp4_path.name, strip_metachars=False)
            safe_txt_bat = _sanitize_bat_arg(r.text, strip_metachars=True, max_len=120)
            print(
                f"  [{r.tag:<7} full={item.full_sim:.3f} minSim={item.min_target_sim:.3f} "
                f"margin={item.min_margin:+.3f}({item.worst_rival}) cons={item.internal_consist:.3f} "
                f"snr={item.snr_db:4.1f}dB act={item.active_ratio * 100:2.0f}% p90={item.p90_db:5.1f}dB] "
                f"{r.mp4_path.name} {r.start:.2f}-{r.end:.2f}s ({dur:.1f}s)"
            )
            print(f'    "{safe_txt[:100]}"')
            cmd = (
                f'python speakers_cli.py --device cpu --voiceprints-dir "{args.voiceprints_dir}" '
                f'enroll "{r.mp4_path.name}" "{display}" {r.start:.2f} {r.end:.2f} --text "{safe_txt[:120]}"'
            )
            print(f"    {cmd}")
            bat_lines.append(
                f"rem {_sanitize_bat_rem(r.mp4_path.name)} {r.start:.2f}-{r.end:.2f}s (full={item.full_sim:.3f}, minSim={item.min_target_sim:.3f}, cons={item.internal_consist:.3f})"
            )
            bat_lines.append(
                f'%CLI% --voiceprints-dir "%VP%" enroll "{safe_mp4_bat}" "{safe_display_bat}" {r.start:.2f} {r.end:.2f} --text "{safe_txt_bat}"'
            )
        bat_lines.append("")

        if args.show_rejected and rejected:
            print(f"  -- Rejected ({len(rejected)}):")
            for r, why in rejected[:12]:
                print(f"     {r.mp4_path.name} {r.start:.2f}-{r.end:.2f}s  [{why}]  {r.text[:65]}")

    if args.write_bat:
        bat_lines.append('%CLI% --voiceprints-dir "%VP%" list')
        Path(args.write_bat).write_text("\n".join(bat_lines) + "\n", encoding="utf-8")
        print(f"\n[Saved] Wrote enrollment batch to {args.write_bat} (spot-check before running).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())