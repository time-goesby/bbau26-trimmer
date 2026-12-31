use std::collections::HashSet;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use media_core::probe::probe_media_duration_cached;
use media_core::resolve_ffmpeg_ingest_bin;
use regex::Regex;
use speaker_id::TranscriptCue;

pub const SILENCE_NOISE_DB: f64 = -45.0;
pub const SILENCE_BRIDGE_GAP_SECONDS: f64 = 0.35;
pub const MUTE_SINGLE_CUT_SECONDS: f64 = 15.0;
pub const MUTE_MULTI_MIN_GAP_SECONDS: f64 = 10.0;
pub const MUTE_MULTI_TOTAL_SECONDS: f64 = 30.0;
pub const NO_MUTE_MIN_SILENCE_SECONDS: f64 = 4.0;
pub const MIN_KEPT_AUDIO_SECONDS: f64 = 2.0;
pub const KEEP_SPEECH_PAD_SECONDS: f64 = 0.30;
pub const MIN_REMAPPED_CUE_SECONDS: f64 = 0.40;

pub const DEAD_RMS_P90_CEILING_DB: f64 = -48.0;
pub const DEAD_RMS_MAX_ACTIVE_SECONDS: usize = 1;
pub const DEAD_SRT_MIN_CHARS: usize = 20;
pub const DEAD_SRT_STRETCHED_CUE_SECONDS: f64 = 20.0;
pub const DEAD_MIN_CHARS_PER_SEC: f64 = 1.5;

pub const MUTE_ONSET_KEEP_SECONDS: f64 = 3.0;
pub const MUTE_RESUME_KEEP_SECONDS: f64 = 0.5;

fn silence_start_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)").unwrap())
}

fn silence_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?).*?silence_duration:\s*([0-9]+(?:\.[0-9]+)?)")
            .unwrap()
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

#[derive(Debug, Clone)]
pub struct AudioMetrics {
    pub silences: Vec<(f64, f64, f64)>,
    pub all_silences: Vec<(f64, f64, f64)>,
    pub rms_p90_db: f64,
    pub active_sec: usize,
    pub rms_windows: usize,
    pub rms_sec_db: Vec<f64>,
    pub audio_16k: Option<Vec<f32>>,
}

fn mean_sq_to_db(mean_sq: f64) -> f64 {
    let rms = mean_sq.max(0.0).sqrt() / 32_768.0;
    20.0 * rms.max(1e-6).log10()
}

pub fn compute_1s_rms_db(pcm_s16le: &[u8], sample_rate: usize, noise_db: f64) -> (Vec<f64>, usize) {
    if sample_rate == 0 {
        return (Vec::new(), 0);
    }
    let (pairs, _) = pcm_s16le.as_chunks::<2>();
    if pairs.is_empty() {
        return (Vec::new(), 0);
    }
    let min_samples = (sample_rate / 4).max(1);
    let mut rms_values_db = Vec::new();
    let mut active_sec = 0usize;

    for block in pairs.chunks(sample_rate) {
        if block.len() < min_samples {
            continue;
        }
        let sum_sq: f64 = block
            .iter()
            .map(|&p| {
                let s = i16::from_le_bytes(p) as f64;
                s * s
            })
            .sum();
        let db = mean_sq_to_db(sum_sq / block.len() as f64);
        rms_values_db.push(db);
        if db > noise_db {
            active_sec += 1;
        }
    }
    (rms_values_db, active_sec)
}

/// Single-pass zero-drift audio probe: FFmpeg `silencedetect` on stderr + 16 kHz PCM on stdout.
pub fn analyze_chunk_audio(
    mp4_path: &Path,
    noise_db: f64,
    min_dur: f64,
    return_pcm: bool,
) -> AudioMetrics {
    let sample_rate = 16_000usize;
    let probe_min_dur = min_dur.min(2.0);
    let mut cmd = Command::new(resolve_ffmpeg_ingest_bin());
    apply_hidden_flags(&mut cmd);
    cmd.args([
        "-nostdin",
        "-nostats",
        "-loglevel",
        "info",
        "-threads",
        "1",
        "-i",
    ])
    .arg(mp4_path)
    .args([
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-af",
        &format!("silencedetect=noise={noise_db:.1}dB:d={probe_min_dur:.1}"),
        "-f",
        "s16le",
        "pipe:1",
    ])
    .stdin(Stdio::null());

    let mut intervals: Vec<(f64, f64, f64)> = Vec::new();
    let mut rms_values_db = Vec::new();
    let mut active_sec = 0usize;
    let mut audio_16k = None;

    if let Ok(out) = cmd.output() {
        if !out.stdout.is_empty() {
            let (rms, act) = compute_1s_rms_db(&out.stdout, sample_rate, noise_db);
            rms_values_db = rms;
            active_sec = act;
            if return_pcm {
                let (pairs, _) = out.stdout.as_chunks::<2>();
                let mut pcm = Vec::with_capacity(pairs.len());
                for &p in pairs {
                    pcm.push(i16::from_le_bytes(p) as f32 / 32_768.0);
                }
                audio_16k = Some(pcm);
            }
        }

        let mut cached_dur: Option<f64> = None;
        let mut get_dur = || -> f64 {
            *cached_dur.get_or_insert_with(|| probe_media_duration_cached(mp4_path, 0.0))
        };

        let mut open_start: Option<f64> = None;
        let stderr_text = String::from_utf8_lossy(&out.stderr);
        let rx_start = silence_start_re();
        let rx_end = silence_end_re();

        for line in stderr_text.lines() {
            if let Some(caps) = rx_start.captures(line)
                && let Ok(v) = caps[1].parse::<f64>()
            {
                open_start = Some(v.max(0.0));
                continue;
            }
            if let Some(caps) = rx_end.captures(line)
                && let (Ok(raw_end), Ok(dur_sec)) =
                    (caps[1].parse::<f64>(), caps[2].parse::<f64>())
            {
                let dur_limit = get_dur();
                let end_sec = if dur_limit > 0.0 {
                    raw_end.min(dur_limit)
                } else {
                    raw_end
                };
                let start_sec = open_start.unwrap_or_else(|| (end_sec - dur_sec).max(0.0));
                if end_sec > start_sec {
                    intervals.push((
                        round3(start_sec),
                        round3(end_sec),
                        round3(end_sec - start_sec),
                    ));
                }
                open_start = None;
            }
        }

        if let Some(os) = open_start {
            let dur_limit = get_dur();
            if dur_limit > os {
                intervals.push((round3(os), round3(dur_limit), round3(dur_limit - os)));
            }
        }
    }

    let mut merged_intervals: Vec<(f64, f64, f64)> = Vec::new();
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (s_start, s_end, _) in intervals {
        if let Some(last) = merged_intervals.last_mut()
            && (s_start - last.1) <= SILENCE_BRIDGE_GAP_SECONDS
        {
            let new_e = last.1.max(s_end);
            *last = (round3(last.0), round3(new_e), round3(new_e - last.0));
        } else {
            merged_intervals.push((round3(s_start), round3(s_end), round3(s_end - s_start)));
        }
    }
    let filtered: Vec<(f64, f64, f64)> = merged_intervals
        .iter()
        .copied()
        .filter(|span| span.2 >= min_dur)
        .collect();

    let rms_p90_db = if rms_values_db.is_empty() {
        -90.0
    } else {
        let mut sorted = rms_values_db.clone();
        sorted.sort_by(f64::total_cmp);
        let p90_idx = ((0.90 * sorted.len() as f64).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        (sorted[p90_idx] * 100.0).round() / 100.0
    };

    AudioMetrics {
        silences: filtered,
        all_silences: merged_intervals,
        rms_p90_db,
        active_sec,
        rms_windows: rms_values_db.len(),
        rms_sec_db: rms_values_db,
        audio_16k,
    }
}

/// Leaves a short visual margin at mute onset/recovery so physical comedy isn't hard-cut.
pub fn shrink_mute_cuts_for_reactions(
    silences: &[(f64, f64, f64)],
    total_dur: f64,
    onset_keep: f64,
    resume_keep: f64,
    prev_ended_active: bool,
) -> Vec<(f64, f64, f64)> {
    let mut shrunk = Vec::new();
    for &(s_start, s_end, _) in silences {
        let keep_onset = s_start > 0.5 || prev_ended_active;
        let cut_a = if keep_onset {
            s_start + onset_keep
        } else {
            s_start
        };
        let cut_b = if s_end < (total_dur - 0.5) {
            s_end - resume_keep
        } else {
            s_end
        };
        if (cut_b - cut_a) >= 1.0 {
            shrunk.push((round3(cut_a), round3(cut_b), round3(cut_b - cut_a)));
        }
    }
    shrunk
}

pub fn cue_overlaps_silence(
    start_sec: f64,
    end_sec: f64,
    silences: &[(f64, f64, f64)],
    min_overlap: f64,
) -> bool {
    if end_sec <= start_sec {
        return false;
    }
    silences
        .iter()
        .any(|&(s_start, s_end, _)| end_sec.min(s_end) - start_sec.max(s_start) >= min_overlap)
}

pub fn estimate_active_speech_seconds(
    transcripts: &[TranscriptCue],
    rms_sec_db: &[f64],
    silences: &[(f64, f64, f64)],
    floor_db: f64,
) -> f64 {
    if transcripts.is_empty() || rms_sec_db.is_empty() {
        return 0.0;
    }
    let n_bins = rms_sec_db.len();
    let mut active_bins: HashSet<usize> = HashSet::new();

    for item in transcripts {
        let seg_start = item.start.max(0.0);
        let seg_end = item.end.max(seg_start);
        if seg_end <= seg_start {
            continue;
        }
        let start_bin = (seg_start as usize).min(n_bins - 1);
        let end_bin = (seg_end.ceil() as usize).clamp(start_bin + 1, n_bins);
        for (b, &db) in rms_sec_db.iter().enumerate().take(end_bin).skip(start_bin) {
            if db <= floor_db {
                continue;
            }
            let bin_mid = b as f64 + 0.5;
            let in_silence = silences
                .iter()
                .any(|&(s_start, s_end, _)| s_start <= bin_mid && bin_mid <= s_end);
            if !in_silence {
                active_bins.insert(b);
            }
        }
    }
    active_bins.len() as f64
}

pub fn is_dead_or_hallucinated_chunk(
    transcripts: &[TranscriptCue],
    metrics: &AudioMetrics,
) -> (bool, String) {
    if transcripts.is_empty() || metrics.rms_windows == 0 {
        return (false, String::new());
    }
    if metrics.active_sec > DEAD_RMS_MAX_ACTIVE_SECONDS
        || metrics.rms_p90_db > DEAD_RMS_P90_CEILING_DB
    {
        return (false, String::new());
    }

    let speech_sec = estimate_active_speech_seconds(
        transcripts,
        &metrics.rms_sec_db,
        &metrics.silences,
        SILENCE_NOISE_DB,
    );
    let total_chars: usize = transcripts
        .iter()
        .map(|t| t.text.trim().chars().count())
        .sum();
    if total_chars < DEAD_SRT_MIN_CHARS && speech_sec <= 1.0 {
        return (
            true,
            format!(
                "low 1s RMS (active={}s, speech~={speech_sec:.0}s, p90={:.1}dB) + sparse text ({total_chars} chars)",
                metrics.active_sec, metrics.rms_p90_db
            ),
        );
    }

    let max_cue_dur = transcripts
        .iter()
        .map(|t| (t.end - t.start).max(0.0))
        .fold(0.0_f64, f64::max);
    let total_cue_dur: f64 = transcripts.iter().map(|t| (t.end - t.start).max(0.0)).sum();
    let overall_cps = total_chars as f64 / total_cue_dur.max(0.1);
    let any_overlaps_gap = transcripts
        .iter()
        .any(|t| cue_overlaps_silence(t.start, t.end, &metrics.silences, 2.0));
    if max_cue_dur >= DEAD_SRT_STRETCHED_CUE_SECONDS
        && overall_cps < DEAD_MIN_CHARS_PER_SEC
        && (any_overlaps_gap || speech_sec <= 1.0)
    {
        return (
            true,
            format!(
                "low 1s RMS (p90={:.1}dB, speech~={speech_sec:.0}s) + sparse stretched cues ({total_cue_dur:.1}s, {overall_cps:.2}c/s)",
                metrics.rms_p90_db
            ),
        );
    }

    (false, String::new())
}

pub fn should_trim_mute_intervals(silences: &[(f64, f64, f64)]) -> (bool, String) {
    if silences.is_empty() {
        return (false, String::new());
    }
    let mut reasons = Vec::new();
    let max_single = silences.iter().map(|s| s.2).fold(0.0_f64, f64::max);
    if max_single >= MUTE_SINGLE_CUT_SECONDS {
        reasons.push(format!(
            "Rule A: continuous mute {max_single:.1}s >= {MUTE_SINGLE_CUT_SECONDS:.0}s"
        ));
    }
    let qualifying_sum: f64 = silences
        .iter()
        .filter(|s| s.2 >= MUTE_MULTI_MIN_GAP_SECONDS)
        .map(|s| s.2)
        .sum();
    if qualifying_sum >= MUTE_MULTI_TOTAL_SECONDS {
        reasons.push(format!(
            "Rule B: mutes >={MUTE_MULTI_MIN_GAP_SECONDS:.0}s sum {qualifying_sum:.1}s >= {MUTE_MULTI_TOTAL_SECONDS:.0}s"
        ));
    }
    if reasons.is_empty() {
        (false, String::new())
    } else {
        (true, reasons.join(" & "))
    }
}

/// Inverts silence/cut intervals into kept `[start, end]` spans inside `[0, total_dur]`.
pub fn compute_kept_segments(
    cuts: &[(f64, f64, f64)],
    total_dur: f64,
) -> Vec<(f64, f64)> {
    if total_dur <= 0.0 {
        return Vec::new();
    }
    let mut clamped: Vec<(f64, f64)> = cuts
        .iter()
        .filter_map(|&(s, e, _)| {
            let a = s.clamp(0.0, total_dur);
            let b = e.clamp(0.0, total_dur);
            (b > a).then_some((a, b))
        })
        .collect();
    clamped.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut kept = Vec::new();
    let mut cursor = 0.0_f64;
    for (s_start, s_end) in clamped {
        if s_start > cursor + 0.05 {
            kept.push((round3(cursor), round3(s_start)));
        }
        cursor = cursor.max(s_end);
    }
    if total_dur > cursor + 0.05 {
        kept.push((round3(cursor), round3(total_dur)));
    }
    kept
}