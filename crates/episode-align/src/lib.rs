pub mod align;
pub mod merge;
pub mod redbee;
pub mod unseen;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use anyhow::{Context, Result};
use chrono::{NaiveDateTime, TimeDelta};
use regex::Regex;
use serde::{Deserialize, Serialize};
use text_match::normalize_text;

pub const STOP_SHINGLE_WORDS: &[&str] = &[
    "oh", "my", "god", "yeah", "no", "yes", "like", "just", "im", "i", "you", "it", "is", "the",
    "a", "to", "and", "that", "so", "ok", "okay", "um", "uh",
];

pub const STOP_AFFINITY_WORDS: &[&str] = &[
    "oh", "my", "god", "yeah", "no", "yes", "like", "just", "im", "i", "you", "it", "is", "the",
    "a", "to", "and", "that", "so", "ok", "okay", "um", "uh", "this", "with", "have", "from",
    "they", "them", "their", "there", "what", "when", "where", "which", "would", "could",
    "should", "about", "going", "gonna", "really", "think", "know", "want", "need", "make",
    "made", "been", "were", "will", "here", "then", "than", "into", "over", "back", "good",
    "well", "very", "much", "more", "some", "your", "dont", "cant", "thats", "youre", "theyre",
    "ive", "hes", "shes", "brother", "house", "housemates", "guys", "everyone", "people", "thing",
    "things", "time", "right", "actually", "literally", "basically", "sorry", "thank",
];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodeCue {
    pub idx: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub speaker: Option<String>,
    #[serde(default)]
    pub redbee_speaker: Option<String>,
    #[serde(default)]
    pub sdh_tags: Vec<String>,
    #[serde(default)]
    pub is_sdh_only: bool,
    #[serde(default)]
    pub is_narrator: bool,
    #[serde(default)]
    pub is_big_brother: bool,
    #[serde(default)]
    pub is_recap: bool,
    #[serde(default)]
    pub is_outro: bool,
    #[serde(default)]
    pub is_ad_replay: bool,
    #[serde(default)]
    pub is_stage_hint: bool,
    #[serde(default)]
    pub is_day_marker: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodeScene {
    pub scene_id: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub kind: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub cue_indices: Vec<usize>,
    #[serde(default)]
    pub speech_sec: f64,
    #[serde(default)]
    pub day_hint: Option<String>,
    #[serde(default)]
    pub speakers: Vec<String>,
    #[serde(default)]
    pub preview: String,
    #[serde(default)]
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodeSidecar {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub episode_id: String,
    #[serde(default)]
    pub generated_at: String,
    #[serde(default)]
    pub video_path: Option<String>,
    #[serde(default)]
    pub srt_path: Option<String>,
    #[serde(default)]
    pub duration_sec: f64,
    #[serde(default)]
    pub srt_only: bool,
    #[serde(default)]
    pub black_breaks: Vec<[f64; 2]>,
    #[serde(default)]
    pub sdh_spans: Vec<[f64; 2]>,
    #[serde(default)]
    pub cues: Vec<EpisodeCue>,
    #[serde(default)]
    pub scenes: Vec<EpisodeScene>,
}

#[derive(Debug, Clone)]
pub struct LiveCue {
    pub idx: usize,
    pub chunk_name: String,
    pub chunk_path: String,
    pub chunk_start: f64,
    pub chunk_end: f64,
    pub wall_dt: NaiveDateTime,
    pub end_dt: NaiveDateTime,
    pub speaker: Option<String>,
    pub text: String,
    pub norm_text: String,
    pub tokens: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct LiveChunkInfo {
    pub name: String,
    pub path: PathBuf,
    pub start_dt: NaiveDateTime,
    pub end_dt: NaiveDateTime,
    pub duration_sec: f64,
}

#[derive(Debug, Clone)]
pub struct MuteGap {
    pub start_dt: NaiveDateTime,
    pub end_dt: NaiveDateTime,
    pub duration_sec: f64,
    pub source: String,
    pub claimed: bool,
    pub cursor_dt: Option<NaiveDateTime>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedCueSpan {
    pub chunk: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub wall_iso: String,
    pub end_iso: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ep_start_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ep_end_sec: Option<f64>,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneMatch {
    pub live_start_iso: String,
    pub live_end_iso: String,
    pub live_span_sec: f64,
    pub live_speech_sec: f64,
    pub live_coverage_ratio: f64,
    pub matched_cue_count: usize,
    pub confidence: f64,
    #[serde(default)]
    pub max_internal_live_gap_sec: f64,
    #[serde(default)]
    pub has_wide_live_gap: bool,
    #[serde(default)]
    pub pa_boundary_trimmed: usize,
    #[serde(default)]
    pub matched_cue_spans: Vec<MatchedCueSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusiveSpan {
    pub ep_start_sec: f64,
    pub ep_end_sec: f64,
    pub ep_duration_sec: f64,
    pub cue_count: usize,
    pub kind: String,
    #[serde(default)]
    pub speakers: Vec<String>,
    #[serde(default)]
    pub preview: String,
    pub insert_dt_iso: String,
    pub placement_reason: String,
    pub target_chunk_name: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AlignedScene {
    pub scene_id: usize,
    pub ep_start_sec: f64,
    pub ep_end_sec: f64,
    pub ep_duration_sec: f64,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub day_hint: Option<String>,
    #[serde(default)]
    pub flags: Vec<String>,
    #[serde(default)]
    pub speakers: Vec<String>,
    #[serde(default)]
    pub preview: String,
    pub status: String,
    #[serde(rename = "match", default)]
    pub matched: Option<SceneMatch>,
    #[serde(default)]
    pub insert_dt_iso: Option<String>,
    #[serde(default)]
    pub placement_reason: Option<String>,
    #[serde(default)]
    pub out_of_order: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_chunk_name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusive_spans: Vec<ExclusiveSpan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiredLiveSpan {
    pub scene_id: usize,
    pub live_start_iso: String,
    pub live_end_iso: String,
    #[serde(default = "default_one")]
    pub live_coverage_ratio: f64,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub matched_cue_spans: Vec<MatchedCueSpan>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AlignmentSummary {
    pub total_scenes: usize,
    pub matched_live: usize,
    pub episode_only: usize,
    pub skipped_wrappers: usize,
    #[serde(default)]
    pub exclusive_spans: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AlignmentPlan {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub episode_id: String,
    #[serde(default)]
    pub generated_at: String,
    #[serde(default)]
    pub video_path: Option<String>,
    #[serde(default)]
    pub srt_path: Option<String>,
    #[serde(default)]
    pub sidecar_path: Option<String>,
    #[serde(default)]
    pub exclusive_cues: bool,
    #[serde(default)]
    pub summary: AlignmentSummary,
    #[serde(default)]
    pub aired_live_spans: Vec<AiredLiveSpan>,
    #[serde(default)]
    pub scenes: Vec<AlignedScene>,
}

fn default_schema_version() -> u32 {
    1
}

fn default_one() -> f64 {
    1.0
}

pub fn ext_chunk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^chunk_(\d{8}_\d{6})(?:_(ep\d+)(?:_(?:\d+|head|tail|keep\d+))?)?\.mp4$")
            .unwrap()
    })
}

pub fn episode_scene_chunk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)_ep\d+_\d+\.mp4$").unwrap())
}

pub fn srt_time_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
            .unwrap()
    })
}

pub fn welcome_back_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bwelcome back(?:\s+to\s+(?:the\s+launch\s+of\s+)?big brother)?\b")
            .unwrap()
    })
}

pub fn boilerplate_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(?:this is big brother|housemates)\b[\s,.:;-]*").unwrap())
}

pub fn weak_hint_boilerplate_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:three two one|3 2 1|on the sound of the klaxon|your time starts now|the game will begin in|you may begin|please come to the diary room|good morning housemates|goodnight housemates|this is big brother)\b",
        )
        .unwrap()
    })
}

fn boilerplate_anchor_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:this is big brother|it'?s big brother|housemates|all housemates to the \w+|thank you(?:,?\s*big brother)?|that is all|please leave the big brother house|it'?s time to go)$",
        )
        .unwrap()
    })
}

fn word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9]+").unwrap())
}

pub fn strip_boilerplate_prefix(norm: &str) -> String {
    boilerplate_prefix_re().replace(norm, "").trim().to_string()
}

pub fn is_boilerplate_anchor(norm: &str) -> bool {
    boilerplate_anchor_re().is_match(norm.trim())
}

pub fn tokenize(text: &str) -> Vec<String> {
    let norm = normalize_text(text);
    word_re()
        .find_iter(&norm)
        .map(|m| m.as_str().to_string())
        .collect()
}

pub fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn td_secs(sec: f64) -> TimeDelta {
    TimeDelta::milliseconds((sec * 1000.0).round() as i64)
}

pub fn diff_secs(a: NaiveDateTime, b: NaiveDateTime) -> f64 {
    (a - b).num_milliseconds() as f64 / 1000.0
}

pub fn fmt_iso_ms(dt: NaiveDateTime) -> String {
    dt.format("%Y-%m-%dT%H:%M:%S%.3f").to_string()
}

pub fn fmt_iso_sec(dt: NaiveDateTime) -> String {
    dt.format("%Y-%m-%dT%H:%M:%S").to_string()
}

pub fn parse_iso_dt(raw: &str) -> Result<NaiveDateTime> {
    NaiveDateTime::parse_from_str(raw.trim(), "%Y-%m-%dT%H:%M:%S%.f")
        .or_else(|_| NaiveDateTime::parse_from_str(raw.trim(), "%Y-%m-%d %H:%M:%S%.f"))
        .with_context(|| format!("invalid ISO datetime '{raw}'"))
}

pub fn fmt_hms(sec: f64) -> String {
    let sec_i = sec.round().max(0.0) as u64;
    let h = sec_i / 3600;
    let m = (sec_i % 3600) / 60;
    let s = sec_i % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

pub fn fmt_srt_ts(sec: f64) -> String {
    let ms_total = (sec * 1000.0).round().max(0.0) as u64;
    let h = ms_total / 3_600_000;
    let rem = ms_total % 3_600_000;
    let m = rem / 60_000;
    let rem = rem % 60_000;
    let s = rem / 1_000;
    let ms = rem % 1_000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

pub fn fmt_sec_compact(val: f64) -> String {
    let formatted = format!("{val:.2}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Canonicalizes `path` and strips the Windows `\\?\` verbatim prefix so JSON paths match Python.
pub fn clean_abs_path(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let s = resolved.display().to_string();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

pub fn normalize_ep_id(raw: &str) -> String {
    static NUM_RE: OnceLock<Regex> = OnceLock::new();
    let num_re = NUM_RE.get_or_init(|| Regex::new(r"(\d+)").unwrap());
    if let Some(caps) = num_re.captures(raw)
        && let Ok(n) = caps[1].parse::<u32>()
    {
        return format!("ep{n:02}");
    }
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_lowercase();
    if clean.starts_with("ep") {
        clean
    } else {
        format!("ep{clean}")
    }
}

pub fn parse_chunk_dt_safe(path: &Path) -> Option<NaiveDateTime> {
    let name = path.file_name()?.to_str()?;
    let caps = ext_chunk_re().captures(name)?;
    NaiveDateTime::parse_from_str(&caps[1], "%Y%m%d_%H%M%S").ok()
}

pub fn resolve_ffmpeg_bin() -> String {
    std::env::var("FFMPEG_BIN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "ffmpeg".to_string())
}

pub fn resolve_ffmpeg_ingest_bin() -> String {
    std::env::var("FFMPEG_INGEST_BIN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "ffmpeg".to_string())
}

pub fn probe_duration_safe(path: &Path) -> f64 {
    let Ok(out) = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
    else {
        return 0.0;
    };
    if !out.status.success() {
        return 0.0;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .unwrap_or(0.0)
}

pub fn parse_srt_file(srt_path: &Path) -> Result<Vec<(f64, f64, String)>> {
    let raw = fs::read_to_string(srt_path)
        .with_context(|| format!("failed to read SRT {}", srt_path.display()))?;
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    static BLOCK_RE: OnceLock<Regex> = OnceLock::new();
    let block_re = BLOCK_RE.get_or_init(|| Regex::new(r"\r?\n\s*\r?\n").unwrap());

    let mut out = Vec::new();
    for blk in block_re.split(trimmed) {
        let lines: Vec<&str> = blk
            .lines()
            .map(|l| l.trim_end_matches('\r'))
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.len() < 2 {
            continue;
        }
        let t_idx = if srt_time_re().is_match(lines[1]) { 1 } else { 0 };
        let Some(caps) = srt_time_re().captures(lines[t_idx]) else {
            continue;
        };
        let p = |i: usize| -> f64 { caps[i].parse().unwrap_or(0.0) };
        let s = p(1) * 3600.0 + p(2) * 60.0 + p(3) + p(4) / 1000.0;
        let e = p(5) * 3600.0 + p(6) * 60.0 + p(7) + p(8) / 1000.0;
        let txt = lines[t_idx + 1..].join("\n").trim().to_string();
        if !txt.is_empty() && e > s {
            out.push((s, e, txt));
        }
    }
    Ok(out)
}

fn parse_kept_segments_json(json_path: &Path) -> Option<Vec<(f64, f64)>> {
    if !json_path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(json_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let arr = val.get("kept_segments")?.as_array()?;
    let mut segs: Vec<(f64, f64)> = arr
        .iter()
        .filter_map(|item| {
            let pair = item.as_array()?;
            if pair.len() != 2 {
                return None;
            }
            let s = pair[0].as_f64()?;
            let e = pair[1].as_f64()?;
            (s.is_finite() && e.is_finite() && e > s).then_some((s.max(0.0), e))
        })
        .collect();
    if segs.is_empty() {
        return None;
    }
    segs.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(segs)
}

/// Loads `kept_segments` for a partially trimmed livestream chunk from its sidecar JSON
/// or sibling `ad_trim/`, `trim/`, `actor_trim/` archive JSONs.
pub fn load_chunk_kept_segments(mp4_path: &Path) -> Vec<(f64, f64)> {
    if let Some(segs) = parse_kept_segments_json(&mp4_path.with_extension("json")) {
        return segs;
    }
    let Some(parent) = mp4_path.parent() else {
        return Vec::new();
    };
    let Some(stem) = mp4_path.file_stem().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let json_name = format!("{stem}.json");
    for sub in ["ad_trim", "trim", "actor_trim"] {
        if let Some(segs) = parse_kept_segments_json(&parent.join(sub).join(&json_name)) {
            return segs;
        }
    }
    Vec::new()
}

/// Maps a timestamp on a trimmed chunk's media timeline (`[0, duration_sec]`) back to the
/// original untrimmed chunk offset (seconds from the chunk filename's `start_dt`).
pub fn trimmed_to_orig_sec(trimmed_sec: f64, kept_segments: &[(f64, f64)], is_end: bool) -> f64 {
    if kept_segments.is_empty() {
        return trimmed_sec.max(0.0);
    }
    let t = trimmed_sec.max(0.0);
    let mut cursor = 0.0_f64;
    for (idx, &(ks, ke)) in kept_segments.iter().enumerate() {
        let len = (ke - ks).max(0.0);
        if len <= 0.0 {
            continue;
        }
        let seg_end = cursor + len;
        let is_last = idx + 1 == kept_segments.len();
        let inside = if is_end {
            t <= seg_end + 1e-6 || is_last
        } else {
            t < seg_end - 1e-6 || is_last
        };
        if inside {
            let local = (t - cursor).clamp(0.0, len);
            return ks + local;
        }
        cursor = seg_end;
    }
    kept_segments.last().map_or(t, |&(_, ke)| ke)
}

/// Maps a wall-clock window `[wall_s, wall_e]` onto the trimmed chunk's local media timeline
/// `[0, duration_sec]`. Returns 0, 1, or more `(trimmed_start, trimmed_end)` overlap spans.
pub fn wall_span_to_trimmed_spans(
    wall_s: NaiveDateTime,
    wall_e: NaiveDateTime,
    chunk_start_dt: NaiveDateTime,
    duration_sec: f64,
    kept_segments: &[(f64, f64)],
) -> Vec<(f64, f64)> {
    if wall_e <= wall_s || duration_sec <= 0.0 {
        return Vec::new();
    }
    let rel_orig_s = diff_secs(wall_s, chunk_start_dt);
    let rel_orig_e = diff_secs(wall_e, chunk_start_dt);
    if kept_segments.is_empty() {
        let a = rel_orig_s.max(0.0);
        let b = rel_orig_e.min(duration_sec);
        return if b > a { vec![(a, b)] } else { Vec::new() };
    }

    let mut out: Vec<(f64, f64)> = Vec::new();
    let mut cursor = 0.0_f64;
    for &(ks, ke) in kept_segments {
        let len = (ke - ks).max(0.0);
        if len <= 0.0 {
            continue;
        }
        let ov_s = rel_orig_s.max(ks);
        let ov_e = rel_orig_e.min(ke);
        if ov_e > ov_s {
            let ts = (cursor + (ov_s - ks)).clamp(0.0, duration_sec);
            let te = (cursor + (ov_e - ks)).clamp(0.0, duration_sec);
            if te > ts {
                if let Some(last) = out.last_mut()
                    && (ts - last.1).abs() <= 1e-6
                {
                    last.1 = last.1.max(te);
                } else {
                    out.push((ts, te));
                }
            }
        }
        cursor += len;
    }
    out
}