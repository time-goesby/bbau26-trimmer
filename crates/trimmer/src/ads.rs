use std::collections::HashSet;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use media_core::resolve_ffmpeg_ingest_bin;
use regex::Regex;
use speaker_id::TranscriptCue;

use crate::filler::{
    FILLER_CAM_FRAME_BYTES, FILLER_CAM_H, FILLER_CAM_W, linear_percentile_f32,
};

pub const AD_LEADIN_MAX_GAP_SECONDS: f64 = 3.5;
pub const AD_TRAILING_STUB_MAX_CHARS: usize = 8;
pub const AD_TRAILING_STUB_MAX_DUR: f64 = 1.5;
pub const AD_TRAILING_STUB_MAX_GAP_BEFORE: f64 = 0.5;
pub const AD_TRAILING_STUB_MIN_GAP_AFTER: f64 = 2.5;
pub const AD_MERGE_GAP_SECONDS: f64 = 4.0;
pub const AD_PAD_SECONDS: f64 = 0.5;
pub const AD_LEAD_PAD_SECONDS: f64 = 2.2;
pub const AD_TAIL_PAD_SECONDS: f64 = 1.2;
pub const AD_BLACK_MAX_EXTEND_SECONDS: f64 = 8.0;
pub const AD_BLACK_BRIDGE_SECONDS: f64 = 1.8;
pub const AD_BLACK_MEAN_THRESHOLD: f64 = 8.0;
pub const AD_BLACK_P95_THRESHOLD: f64 = 18.0;
pub const AD_BLACK_TOP_SKIP_ROWS: usize = 12;
pub const AD_BLACK_BOTTOM_SKIP_ROWS: usize = 6;
pub const AD_TRIM_POST_BLACK_FREEZE: bool = true;
pub const AD_FROZEN_MAX_EXTEND_SECONDS: f64 = 2.5;
pub const AD_FROZEN_MIN_SECONDS: f64 = 0.75;
pub const AD_FROZEN_MAD_THRESHOLD: f64 = 0.05;
pub const AD_FROZEN_P99_THRESHOLD: f64 = 0.5;
pub const AD_FROZEN_IDR_MAD_THRESHOLD: f64 = 1.0;
pub const AD_FROZEN_IDR_P99_THRESHOLD: f64 = 4.0;

pub const UNTRANSCRIBED_AD_MIN_GAP_SECONDS: f64 = 9.0;
pub const UNTRANSCRIBED_AD_ACTIVE_DB: f64 = -42.0;
pub const UNTRANSCRIBED_AD_MIN_ACTIVE_SEC: usize = 5;
pub const UNTRANSCRIBED_AD_FALLBACK_LEAD_SEC: f64 = 15.5;

const RAW_AD_PHRASES: &[&str] = &[
    "is on sunday monday",
    "sunday monday tuesday",
    "wednesday thursday and even friday",
    "thursday and even friday",
    "sunday to friday on 10",
    "sunday to friday on ten",
    "monday tuesday wednesday thursday",
    "friday on 10",
    "friday on ten",
    "live stream 24 7",
    "livestream 24 7",
    "stream 24 7",
    "stream 24 10",
    "24 7 on 10",
    "24 7 on ten",
    "ooh juicy",
    "oh juicy",
    "i'm always watching",
];

const RAW_AD_LEADIN_PHRASES: &[&str] = &[
    "this is big brother",
    "watch it live",
    "watch it",
    "big brother is on",
    "big brother's on",
];

const STRONG_ANCHOR_LEAD_FROM_END: &[(&str, f64)] = &[
    ("thursday and even friday", 9.0),
    ("sunday to friday on 10", 7.7),
    ("sunday to friday on ten", 7.7),
    ("24 7 on 10", 12.9),
    ("24 7 on ten", 12.9),
];

const TAGLINE_ANCHOR_LEAD_FROM_END: &[(&str, f64)] = &[
    ("ooh juicy", 9.2),
    ("oh juicy", 9.2),
    ("i'm always watching", 14.8),
];

fn apos_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"['’]").unwrap())
}

fn non_alnum_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^a-z0-9\s]").unwrap())
}

fn norm_ad_phrases() -> &'static Vec<String> {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| RAW_AD_PHRASES.iter().map(|p| normalize_ad_text(p)).collect())
}

fn norm_leadin_phrases() -> &'static Vec<String> {
    static V: OnceLock<Vec<String>> = OnceLock::new();
    V.get_or_init(|| {
        RAW_AD_LEADIN_PHRASES
            .iter()
            .map(|p| normalize_ad_text(p))
            .collect()
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn apply_hidden_flags(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

pub fn normalize_ad_text(text: &str) -> String {
    let lower = text.to_lowercase();
    let no_apos = apos_re().replace_all(&lower, "");
    let cleaned = non_alnum_re().replace_all(&no_apos, " ");
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn find_ad_cue_indices(transcripts: &[TranscriptCue]) -> HashSet<usize> {
    let mut matched = HashSet::new();
    let norms: Vec<String> = transcripts
        .iter()
        .map(|item| normalize_ad_text(&item.text))
        .collect();
    let phrases = norm_ad_phrases();

    for i in 0..norms.len() {
        let norm = &norms[i];
        if phrases.iter().any(|p| norm.contains(p.as_str())) {
            matched.insert(i);
        }
        if i + 1 < norms.len() {
            let nxt = &norms[i + 1];
            let pair = format!("{norm} {nxt}");
            let pair = pair.trim();
            if phrases
                .iter()
                .any(|p| pair.contains(p.as_str()) && !norm.contains(p.as_str()) && !nxt.contains(p.as_str()))
            {
                matched.insert(i);
                matched.insert(i + 1);
            }
        }
        if i + 2 < norms.len() {
            let n1 = &norms[i + 1];
            let n2 = &norms[i + 2];
            let pair01 = format!("{norm} {n1}");
            let pair12 = format!("{n1} {n2}");
            let triple = format!("{norm} {n1} {n2}");
            let (p01, p12, tri) = (pair01.trim(), pair12.trim(), triple.trim());
            if phrases.iter().any(|p| {
                let ps = p.as_str();
                tri.contains(ps)
                    && !norm.contains(ps)
                    && !n1.contains(ps)
                    && !n2.contains(ps)
                    && !p01.contains(ps)
                    && !p12.contains(ps)
            }) {
                matched.insert(i);
                matched.insert(i + 1);
                matched.insert(i + 2);
            }
        }
    }

    // Absorb promo lead-ins right before a matched ad cue
    let leadins = norm_leadin_phrases();
    let mut changed = true;
    while changed {
        changed = false;
        for (i, norm) in norms.iter().enumerate() {
            if matched.contains(&i) || !matched.contains(&(i + 1)) {
                continue;
            }
            let is_leadin = leadins.iter().any(|p| {
                if p.split_whitespace().count() <= 2 {
                    norm == p || norm.ends_with(&format!(" {p}"))
                } else {
                    norm.contains(p.as_str())
                }
            });
            if is_leadin {
                let gap = transcripts[i + 1].start - transcripts[i].end;
                if gap <= AD_LEADIN_MAX_GAP_SECONDS {
                    matched.insert(i);
                    changed = true;
                }
            }
        }
    }

    // Absorb 1-word end-card SFX hallucinations touching an ad cue before a long gap
    let mut trailing_stubs = Vec::new();
    for (i, norm) in norms.iter().enumerate() {
        if matched.contains(&i) || i == 0 || !matched.contains(&(i - 1)) || i + 1 >= transcripts.len()
        {
            continue;
        }
        if norm.is_empty()
            || norm.chars().count() > AD_TRAILING_STUB_MAX_CHARS
            || norm.split_whitespace().count() != 1
        {
            continue;
        }
        let cur = &transcripts[i];
        let prev = &transcripts[i - 1];
        let next = &transcripts[i + 1];
        if (cur.end - cur.start) <= AD_TRAILING_STUB_MAX_DUR
            && (cur.start - prev.end) <= AD_TRAILING_STUB_MAX_GAP_BEFORE
            && (next.start - cur.end) >= AD_TRAILING_STUB_MIN_GAP_AFTER
        {
            trailing_stubs.push(i);
        }
    }
    matched.extend(trailing_stubs);
    matched
}

pub fn find_ad_intervals(
    transcripts: &[TranscriptCue],
    total_dur: f64,
) -> (Vec<(f64, f64, f64)>, HashSet<usize>) {
    let ad_indices = find_ad_cue_indices(transcripts);
    let mut sorted_idx: Vec<usize> = ad_indices.iter().copied().collect();
    sorted_idx.sort_unstable();

    let mut raw_spans: Vec<(f64, f64)> = Vec::new();
    for i in sorted_idx {
        let s = transcripts[i].start.max(0.0);
        let e = transcripts[i].end.max(s).min(total_dur);
        if e > s {
            raw_spans.push((s, e));
        }
    }
    raw_spans.sort_by(|a, b| a.0.total_cmp(&b.0));

    let non_ad_spans: Vec<(f64, f64)> = transcripts
        .iter()
        .enumerate()
        .filter(|(i, item)| !ad_indices.contains(i) && !item.text.trim().is_empty())
        .map(|(_, item)| (item.start, item.end))
        .collect();

    let mut grouped: Vec<(f64, f64)> = Vec::new();
    for (s, e) in raw_spans {
        if let Some(last) = grouped.last_mut()
            && (s - last.1) <= AD_MERGE_GAP_SECONDS
        {
            let (gap_s, gap_e) = (last.1, s);
            let blocked = gap_e > gap_s
                && non_ad_spans
                    .iter()
                    .any(|&(ns, ne)| ns < gap_e && ne > gap_s);
            if !blocked {
                last.1 = last.1.max(e);
                continue;
            }
        }
        grouped.push((s, e));
    }

    let mut padded: Vec<(f64, f64)> = Vec::new();
    for (raw_s, raw_e) in grouped {
        let prev_max_end = non_ad_spans
            .iter()
            .filter(|&&(_, ne)| ne <= raw_s + 0.05)
            .map(|&(_, ne)| ne)
            .reduce(f64::max);
        let next_min_start = non_ad_spans
            .iter()
            .filter(|&&(ns, _)| ns >= raw_e - 0.05)
            .map(|&(ns, _)| ns)
            .reduce(f64::min);

        let mut pad_s = (raw_s - AD_LEAD_PAD_SECONDS).max(0.0);
        if let Some(pe) = prev_max_end {
            pad_s = pad_s.max(raw_s.min(pe + 0.15));
        }

        let mut pad_e = (raw_e + AD_TAIL_PAD_SECONDS).min(total_dur);
        if let Some(ns) = next_min_start {
            pad_e = pad_e.min(raw_e.max(ns - 0.15));
        }

        if let Some(last) = padded.last_mut()
            && pad_s <= last.1
        {
            last.1 = last.1.max(pad_e);
        } else if pad_e > pad_s {
            padded.push((pad_s, pad_e));
        }
    }

    let merged = padded
        .into_iter()
        .map(|(s, e)| (round3(s), round3(e), round3(e - s)))
        .collect();
    (merged, ad_indices)
}

pub fn is_ad_transcript(
    transcripts: &[TranscriptCue],
    ad_indices: Option<&HashSet<usize>>,
    max_lines: usize,
) -> bool {
    if transcripts.is_empty() {
        return false;
    }
    let owned_idx;
    let idx_set = match ad_indices {
        Some(s) => s,
        None => {
            owned_idx = find_ad_cue_indices(transcripts);
            &owned_idx
        }
    };
    let has_non_ad_text = transcripts
        .iter()
        .enumerate()
        .any(|(i, item)| !idx_set.contains(&i) && !item.text.trim().is_empty());
    if !idx_set.is_empty() && !has_non_ad_text {
        return true;
    }
    if idx_set.is_empty() && transcripts.len() <= max_lines {
        let combined = transcripts
            .iter()
            .map(|item| normalize_ad_text(&item.text))
            .collect::<Vec<_>>()
            .join(" ");
        return norm_ad_phrases()
            .iter()
            .any(|p| combined.contains(p.as_str()));
    }
    false
}

fn decode_rgb_4fps(mp4_path: &Path, start_sec: f64, dur_sec: f64) -> Vec<u8> {
    if dur_sec < 0.25 {
        return Vec::new();
    }
    let mut cmd = Command::new(resolve_ffmpeg_ingest_bin());
    apply_hidden_flags(&mut cmd);
    cmd.args([
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-ss",
        &format!("{start_sec:.3}"),
        "-t",
        &format!("{dur_sec:.3}"),
        "-i",
    ])
    .arg(mp4_path)
    .args([
        "-an",
        "-vf",
        &format!("fps=4,scale={FILLER_CAM_W}:{FILLER_CAM_H}"),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ])
    .stdin(Stdio::null());
    cmd.output().map(|o| o.stdout).unwrap_or_default()
}

fn frame_is_black(frame: &[u8]) -> bool {
    // Ignore top 12 rows (top-right channel bug) and bottom 6 rows
    // (bottom-left promo text + bottom-right burned-in date/time clock)
    let start = AD_BLACK_TOP_SKIP_ROWS * FILLER_CAM_W * 3;
    let end = ((FILLER_CAM_H - AD_BLACK_BOTTOM_SKIP_ROWS) * FILLER_CAM_W * 3).min(frame.len());
    if end <= start {
        return false;
    }
    let roi = &frame[start..end];
    let sum: u64 = roi.iter().map(|&b| b as u64).sum();
    let mean = sum as f64 / roi.len() as f64;
    if mean >= AD_BLACK_MEAN_THRESHOLD {
        return false;
    }
    let mut vals: Vec<f32> = roi.iter().map(|&b| b as f32).collect();
    vals.sort_by(f32::total_cmp);
    linear_percentile_f32(&vals, 95.0) < AD_BLACK_P95_THRESHOLD
}

fn is_frozen_pair(a: &[u8], b: &[u8], mad_lim: f64, p99_lim: f64) -> bool {
    let n_pix = FILLER_CAM_W * FILLER_CAM_H;
    let mut diffs = Vec::with_capacity(n_pix);
    let mut sum = 0.0_f64;
    for px in 0..n_pix {
        let i = px * 3;
        let d = ((a[i] as f32 - b[i] as f32).abs()
            + (a[i + 1] as f32 - b[i + 1] as f32).abs()
            + (a[i + 2] as f32 - b[i + 2] as f32).abs())
            / 3.0;
        sum += d as f64;
        diffs.push(d);
    }
    if (sum / n_pix as f64) >= mad_lim {
        return false;
    }
    diffs.sort_by(f32::total_cmp);
    linear_percentile_f32(&diffs, 99.0) < p99_lim
}

/// Scans `[start_sec, end_sec]` at 4 fps for the last `>= min_black_sec` return-from-ad black slate.
pub fn find_black_slate_in_span(
    mp4_path: &Path,
    start_sec: f64,
    end_sec: f64,
    min_black_sec: f64,
) -> Option<(f64, f64)> {
    if (end_sec - start_sec) < min_black_sec {
        return None;
    }
    let step = 0.25_f64;
    let min_frames = ((min_black_sec * 4.0).round() as usize).max(2);
    let raw = decode_rgb_4fps(mp4_path, start_sec, end_sec - start_sec);
    let n_frames = raw.len() / FILLER_CAM_FRAME_BYTES;
    if n_frames < min_frames {
        return None;
    }

    let mut best_run: Option<(f64, f64)> = None;
    let mut run_start: Option<usize> = None;
    for idx in 0..n_frames {
        let frame = &raw[idx * FILLER_CAM_FRAME_BYTES..(idx + 1) * FILLER_CAM_FRAME_BYTES];
        if frame_is_black(frame) {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(rs) = run_start {
            if (idx - rs) >= min_frames {
                best_run = Some((
                    start_sec + rs as f64 * step,
                    (start_sec + idx as f64 * step).min(end_sec),
                ));
            }
            run_start = None;
        }
    }
    if let Some(rs) = run_start
        && (n_frames - rs) >= min_frames
    {
        best_run = Some((
            start_sec + rs as f64 * step,
            (start_sec + n_frames as f64 * step).min(end_sec),
        ));
    }
    best_run
}

/// Extends ad intervals across trailing black slates & frozen playout holds, and backfills
/// fixed promo starts when Whisper dropped opening lines.
pub fn expand_ad_intervals_over_black_frames(
    mp4_path: &Path,
    ad_intervals: &[(f64, f64, f64)],
    non_ad_transcripts: &[TranscriptCue],
    total_dur: f64,
    ad_transcripts: &[TranscriptCue],
) -> Vec<(f64, f64, f64)> {
    if ad_intervals.is_empty() {
        return Vec::new();
    }
    let step = 0.25_f64;
    let bridge_frames = (AD_BLACK_BRIDGE_SECONDS * 4.0).round() as usize;

    let non_ad_spans: Vec<(f64, f64)> = non_ad_transcripts
        .iter()
        .filter(|t| !t.text.trim().is_empty())
        .map(|t| (t.start, t.end))
        .collect();
    let mut next_speech_starts: Vec<f64> = non_ad_spans.iter().map(|&(s, _)| s).collect();
    next_speech_starts.sort_by(f64::total_cmp);

    let mut expanded: Vec<(f64, f64, f64)> = Vec::new();
    for &(a_start, a_end, _) in ad_intervals {
        let mut limit_end = (a_end + AD_BLACK_MAX_EXTEND_SECONDS).min(total_dur);
        if let Some(&sp_s) = next_speech_starts.iter().find(|&&s| s >= a_end - 0.05) {
            limit_end = limit_end.min(a_end.max(sp_s - 0.15));
        }

        let scan_dur = limit_end - a_end;
        let mut new_start = a_start;
        let mut new_end = a_end;
        let mut black_found = false;

        if scan_dur >= 0.5 {
            let raw = decode_rgb_4fps(mp4_path, a_end, scan_dur);
            let n_frames = raw.len() / FILLER_CAM_FRAME_BYTES;
            if n_frames >= 2 {
                let frame_at = |i: usize| -> &[u8] {
                    &raw[i * FILLER_CAM_FRAME_BYTES..(i + 1) * FILLER_CAM_FRAME_BYTES]
                };
                let is_black: Vec<bool> = (0..n_frames).map(|i| frame_is_black(frame_at(i))).collect();
                let search_cap = (n_frames - 1).min(bridge_frames + 1);
                let black_start_idx = (0..search_cap).find(|&i| is_black[i] && is_black[i + 1]);

                if let Some(bs) = black_start_idx {
                    black_found = true;
                    let mut last_black = bs;
                    while (last_black + 1) < n_frames && is_black[last_black + 1] {
                        last_black += 1;
                    }
                    new_end = (a_end + (last_black + 1) as f64 * step).min(limit_end);

                    if AD_TRIM_POST_BLACK_FREEZE && (last_black + 2) < n_frames {
                        let mut anchor_idx = last_black + 1;
                        if (anchor_idx + 2) < n_frames
                            && !is_frozen_pair(
                                frame_at(anchor_idx + 1),
                                frame_at(anchor_idx),
                                AD_FROZEN_IDR_MAD_THRESHOLD,
                                AD_FROZEN_IDR_P99_THRESHOLD,
                            )
                            && is_frozen_pair(
                                frame_at(anchor_idx + 2),
                                frame_at(anchor_idx + 1),
                                AD_FROZEN_MAD_THRESHOLD,
                                AD_FROZEN_P99_THRESHOLD,
                            )
                        {
                            anchor_idx += 1;
                        }

                        let max_frozen_idx = (n_frames - 1)
                            .min(anchor_idx + (AD_FROZEN_MAX_EXTEND_SECONDS * 4.0).round() as usize);
                        let mut last_frozen = anchor_idx;
                        let first_anchor = frame_at(anchor_idx);
                        let mut anchor_frame = first_anchor;

                        for j in (anchor_idx + 1)..=max_frozen_idx {
                            let fj = frame_at(j);
                            if is_frozen_pair(
                                fj,
                                frame_at(j - 1),
                                AD_FROZEN_MAD_THRESHOLD,
                                AD_FROZEN_P99_THRESHOLD,
                            ) && is_frozen_pair(
                                fj,
                                anchor_frame,
                                AD_FROZEN_MAD_THRESHOLD * 2.0,
                                AD_FROZEN_P99_THRESHOLD * 2.0,
                            ) {
                                last_frozen = j;
                                continue;
                            }
                            if (j + 1) <= max_frozen_idx
                                && is_frozen_pair(
                                    fj,
                                    frame_at(j - 1),
                                    AD_FROZEN_IDR_MAD_THRESHOLD,
                                    AD_FROZEN_IDR_P99_THRESHOLD,
                                )
                                && is_frozen_pair(
                                    fj,
                                    first_anchor,
                                    AD_FROZEN_IDR_MAD_THRESHOLD * 1.5,
                                    AD_FROZEN_IDR_P99_THRESHOLD * 1.5,
                                )
                                && is_frozen_pair(
                                    frame_at(j + 1),
                                    fj,
                                    AD_FROZEN_MAD_THRESHOLD,
                                    AD_FROZEN_P99_THRESHOLD,
                                )
                            {
                                anchor_frame = fj;
                                last_frozen = j;
                                continue;
                            }
                            break;
                        }

                        if (last_frozen - anchor_idx) as f64 * step >= AD_FROZEN_MIN_SECONDS {
                            let end_idx = if last_frozen == n_frames - 1 {
                                last_frozen + 1
                            } else {
                                last_frozen
                            };
                            new_end = (a_end + end_idx as f64 * step).min(limit_end);
                        }
                    }
                }
            }
        }

        // Backfill known fixed promo length when Whisper missed opening lines
        if !ad_transcripts.is_empty() {
            let mut anchors: Vec<(String, f64)> = STRONG_ANCHOR_LEAD_FROM_END
                .iter()
                .map(|&(k, v)| (normalize_ad_text(k), v))
                .collect();
            if black_found {
                anchors.extend(
                    TAGLINE_ANCHOR_LEAD_FROM_END
                        .iter()
                        .map(|&(k, v)| (normalize_ad_text(k), v)),
                );
            }
            let mut target_start = a_start;
            for item in ad_transcripts {
                if item.end < (a_start - 0.1) || item.start > (a_end + 0.1) {
                    continue;
                }
                let norm = normalize_ad_text(&item.text);
                for (phrase, lead_sec) in &anchors {
                    if norm.contains(phrase.as_str()) {
                        target_start = target_start.min((item.end - lead_sec).max(0.0));
                    }
                }
            }
            if target_start < a_start {
                if let Some(prev_max) = non_ad_spans
                    .iter()
                    .filter(|&&(_, ne)| ne <= a_start + 0.05)
                    .map(|&(_, ne)| ne)
                    .reduce(f64::max)
                {
                    target_start = target_start.max(a_start.min(prev_max + 0.15));
                }
                new_start = a_start.min(target_start);
            }
        }

        if let Some(last) = expanded.last_mut()
            && new_start <= last.1
        {
            let ms = last.0.min(new_start);
            let me = last.1.max(new_end);
            *last = (round3(ms), round3(me), round3(me - ms));
        } else {
            expanded.push((round3(new_start), round3(new_end), round3(new_end - new_start)));
        }
    }

    expanded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_is_black_ignores_top_logo_and_bottom_clock_overlays() {
        let mut frame = vec![0u8; FILLER_CAM_FRAME_BYTES];
        // Bright white top-right bug (rows 0..12) and bottom overlays (rows 30..36)
        for row in (0..AD_BLACK_TOP_SKIP_ROWS).chain((FILLER_CAM_H - AD_BLACK_BOTTOM_SKIP_ROWS)..FILLER_CAM_H) {
            let row_start = row * FILLER_CAM_W * 3;
            frame[row_start..row_start + FILLER_CAM_W * 3].fill(255);
        }
        assert!(frame_is_black(&frame));

        // Bright pixels inside the center band (rows 12..30) must reject as non-black
        let mid_start = 18 * FILLER_CAM_W * 3;
        frame[mid_start..mid_start + FILLER_CAM_W * 3].fill(200);
        assert!(!frame_is_black(&frame));
    }
}