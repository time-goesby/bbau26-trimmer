pub mod gemini;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use chrono::{Duration, Local, NaiveDate, NaiveDateTime, NaiveTime};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const SAMPLE_RATE: u32 = 32_000;

pub const GEMINI_VALID_CATEGORIES: &[&str] = &[
    "Comedy",
    "Heartfelt",
    "StoryBeat",
    "MaskSlip",
    "Confrontation",
    "Shocking",
];

pub fn episode_scene_chunk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)_(ep\d+)_\d+\.mp4$").unwrap())
}

fn chunk_ts_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"chunk_(\d{8})_(\d{6})").unwrap())
}

fn srt_ts_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
            .unwrap()
    })
}

fn comedy_lexical_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(kidding|joke|joking|hilarious|ridiculous|no way|seriously|stop it|cracking up|funny|laughing)\b",
        )
        .unwrap()
    })
}

fn drama_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(shut up|idiot|stupid|moron|worst|hate you|you always|you never|calm down|nominate|nomination|eviction|fight|liar|fake|snake)\b|!{2,}",
        )
        .unwrap()
    })
}

fn heartfelt_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(crying|start crying|tears|tear up|miss (?:my|them|home)|family photo\w*|growing up|childhood|diagnos\w*|blind(?:ness)?|representation|feel(?:s|ing)? (?:terrible|guilty|alone|betrayed|hurt)|(?:didn'?t )?have (?:his|her|my|your) back|(?:got|have) a crush|open(?:ed|ing)? up|vulnerable|heartbreak|proud of)\b",
        )
        .unwrap()
    })
}

fn story_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(friday night games?|head of house|save power|double eviction|alliance|blindside|set[- ]?up|gaslight\w*|manipulat\w*|hypocri\w*|double standard|would have (?:saved|dropped)|punishment|trophy|final round|clinched?)\b",
        )
        .unwrap()
    })
}

fn swear_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(fuck\w*|shit\w*|bullshit|asshole|bloody)\b").unwrap()
    })
}

fn sanitize_comment_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\r\n#]+").unwrap())
}

fn signal_base_weight(sig_type: &str) -> f64 {
    match sig_type {
        "laughter" => 3.0,
        "banter" => 2.5,
        "heartfelt_cue" => 1.75,
        "rms_spike" => 1.5,
        "comedy_cue" | "drama_cue" | "story_cue" => 1.25,
        "swear_cue" => 0.75,
        "comedic_beat" => 0.5,
        _ => 1.0,
    }
}

fn is_weak_only_signal(sig_type: &str) -> bool {
    matches!(sig_type, "comedic_beat" | "swear_cue" | "rms_spike")
}

#[derive(Debug, Clone)]
pub struct ChunkSegment {
    pub src_path: PathBuf,
    pub start_dt: Option<NaiveDateTime>,
    pub timeline_start: f64,
    pub timeline_end: f64,
    pub srt_path: Option<PathBuf>,
    pub cues: Vec<(f64, f64, String)>,
}

impl ChunkSegment {
    pub fn duration(&self) -> f64 {
        (self.timeline_end - self.timeline_start).max(0.0)
    }
}

#[derive(Debug, Clone)]
pub struct AudioBlock {
    pub block_index: usize,
    pub duration_sec: f64,
    pub segments: Vec<ChunkSegment>,
    pub audio: Option<Vec<f32>>,
    pub is_chunk_mode: bool,
}

#[derive(Debug, Clone)]
pub struct RawTrigger {
    pub start_sec: f64,
    pub end_sec: f64,
    pub raw_start_sec: f64,
    pub raw_end_sec: f64,
    pub signal_type: String,
    pub tag: String,
    pub strength: f64,
}

#[derive(Debug, Clone)]
pub struct BlockCue {
    pub block_start: f64,
    pub block_end: f64,
    pub chunk: String,
    pub chunk_start: f64,
    pub chunk_end: f64,
    pub time: String,
    pub wall_iso: Option<String>,
    pub end_iso: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkSliceRef {
    pub chunk: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub spec: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineAffected {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_id: Option<usize>,
    pub time: String,
    pub chunk: String,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateItem {
    pub block_index: usize,
    pub is_candidate: bool,
    pub review_status: String,
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter_header: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rating: Option<u32>,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_line: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signal_types: Vec<String>,
    pub start_sec: f64,
    pub end_sec: f64,
    pub start_hms: String,
    pub end_hms: String,
    pub duration_sec: f64,
    pub wallclock_start: Option<String>,
    pub wallclock_end: Option<String>,
    pub wallclock_spec: Option<String>,
    pub chunk_specs: Vec<String>,
    pub chunks: Vec<ChunkSliceRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio_hints: Vec<String>,
    pub preview: String,
    pub lines_affected: Vec<LineAffected>,
}

#[derive(Debug, Clone)]
pub struct ChunkSelectArgs {
    pub segments_dir: PathBuf,
    pub burned_dir: Option<PathBuf>,
    pub prefer_burned: bool,
    pub explicit_chunks: Option<Vec<String>>,
    pub after: Option<String>,
    pub day: Option<String>,
    pub date: Option<String>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub hours: Option<f64>,
    pub last: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct RmsConfig {
    pub hop_sec: f64,
    pub baseline_steps: usize,
    pub min_jump_db: f64,
    pub min_peak_db: f64,
    pub cooldown_sec: f64,
    pub pad_before: f64,
    pub pad_after: f64,
}

impl Default for RmsConfig {
    fn default() -> Self {
        Self {
            hop_sec: 0.5,
            baseline_steps: 10,
            min_jump_db: 11.0,
            min_peak_db: -20.0,
            cooldown_sec: 10.0,
            pad_before: 6.0,
            pad_after: 6.0,
        }
    }
}

pub fn td_secs(sec: f64) -> Duration {
    Duration::microseconds((sec * 1_000_000.0).round() as i64)
}

pub fn diff_secs(a: NaiveDateTime, b: NaiveDateTime) -> f64 {
    a.signed_duration_since(b).num_microseconds().unwrap_or(0) as f64 / 1_000_000.0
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

pub fn fmt_hms(sec: f64) -> String {
    let sec_int = sec.round().max(0.0) as u64;
    let h = sec_int / 3600;
    let m = (sec_int % 3600) / 60;
    let s = sec_int % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

pub fn fmt_iso_ms(dt: NaiveDateTime) -> String {
    dt.format("%Y-%m-%dT%H:%M:%S%.3f").to_string()
}

pub fn parse_iso_dt(raw: &str) -> Option<NaiveDateTime> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(dt) = NaiveDateTime::parse_from_str(s, fmt) {
            return Some(dt);
        }
    }
    None
}

pub fn parse_chunk_start_dt(path: &Path) -> Option<NaiveDateTime> {
    let name = path.file_name()?.to_str()?;
    let caps = chunk_ts_re().captures(name)?;
    let combined = format!("{}_{}", &caps[1], &caps[2]);
    NaiveDateTime::parse_from_str(&combined, "%Y%m%d_%H%M%S").ok()
}

/// Reads `episode_status` (`"EPISODE_ONLY"` / `"MATCHED_LIVE"`) from a merged episode chunk's `.json` sidecar.
pub fn read_episode_chunk_status(chunk_path: &Path) -> Option<String> {
    let name = chunk_path.file_name()?.to_str()?;
    if !episode_scene_chunk_re().is_match(name) {
        return None;
    }
    let json_p = chunk_path.with_extension("json");
    if !json_p.exists() {
        return None;
    }
    let raw = fs::read_to_string(&json_p).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.get("episode_status")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn resolve_ffmpeg_ingest_bin() -> String {
    std::env::var("FFMPEG_INGEST_BIN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "ffmpeg".to_string())
}

fn resolve_ffprobe_bin() -> PathBuf {
    if let Ok(explicit) = std::env::var("FFPROBE_BIN")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit);
    }
    if let Ok(ffmpeg) = std::env::var("FFMPEG_INGEST_BIN") {
        let p = PathBuf::from(ffmpeg);
        let name = if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
            "ffprobe.exe"
        } else {
            "ffprobe"
        };
        let cand = p.with_file_name(name);
        if cand.exists() {
            return cand;
        }
    }
    PathBuf::from("ffprobe")
}

/// Pure-Rust MP4 `moov -> mvhd` duration reader (microseconds per file, no `ffprobe` spawn).
pub fn probe_mp4_mvhd_duration(path: &Path) -> Option<f64> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();
    let mut pos = 0u64;

    while pos + 8 <= file_len {
        f.seek(SeekFrom::Start(pos)).ok()?;
        let mut hdr = [0u8; 8];
        if f.read_exact(&mut hdr).is_err() {
            break;
        }
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let box_type = &hdr[4..8];
        let (box_size, header_len) = match size32 {
            0 => (file_len.saturating_sub(pos), 8u64),
            1 => {
                let mut ext = [0u8; 8];
                f.read_exact(&mut ext).ok()?;
                (u64::from_be_bytes(ext), 16u64)
            }
            n => (n, 8u64),
        };
        if box_size < header_len || pos.saturating_add(box_size) > file_len {
            break;
        }
        if box_type == b"moov" {
            let moov_end = pos + box_size;
            let mut cpos = pos + header_len;
            while cpos + 8 <= moov_end {
                f.seek(SeekFrom::Start(cpos)).ok()?;
                let mut chdr = [0u8; 8];
                if f.read_exact(&mut chdr).is_err() {
                    break;
                }
                let csize32 = u32::from_be_bytes([chdr[0], chdr[1], chdr[2], chdr[3]]) as u64;
                let ctype = &chdr[4..8];
                let (csize, chdr_len) = match csize32 {
                    0 => (moov_end.saturating_sub(cpos), 8u64),
                    1 => {
                        let mut ext = [0u8; 8];
                        f.read_exact(&mut ext).ok()?;
                        (u64::from_be_bytes(ext), 16u64)
                    }
                    n => (n, 8u64),
                };
                if csize < chdr_len || cpos.saturating_add(csize) > moov_end {
                    break;
                }
                if ctype == b"mvhd" {
                    let mut version_flags = [0u8; 4];
                    f.read_exact(&mut version_flags).ok()?;
                    match version_flags[0] {
                        0 => {
                            let mut body = [0u8; 16];
                            f.read_exact(&mut body).ok()?;
                            let timescale =
                                u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                            let duration =
                                u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
                            if timescale > 0 && duration > 0 {
                                return Some(duration as f64 / timescale as f64);
                            }
                        }
                        1 => {
                            let mut body = [0u8; 28];
                            f.read_exact(&mut body).ok()?;
                            let timescale =
                                u32::from_be_bytes([body[16], body[17], body[18], body[19]]);
                            let duration = u64::from_be_bytes([
                                body[20], body[21], body[22], body[23], body[24], body[25],
                                body[26], body[27],
                            ]);
                            if timescale > 0 && duration > 0 {
                                return Some(duration as f64 / timescale as f64);
                            }
                        }
                        _ => {}
                    }
                    return None;
                }
                cpos += csize;
            }
            return None;
        }
        pos += box_size;
    }

    None
}

pub fn probe_media_duration(path: &Path, default_sec: f64) -> f64 {
    if let Some(d) = probe_mp4_mvhd_duration(path)
        && d > 0.0
    {
        return d;
    }
    let Ok(out) = Command::new(resolve_ffprobe_bin())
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
        return default_sec;
    };
    if !out.status.success() {
        return default_sec;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|&d| d > 0.0)
        .unwrap_or(default_sec)
}

pub fn parse_srt_file(path: &Path) -> Result<Vec<(f64, f64, String)>> {
    let bytes = fs::read(path).with_context(|| format!("failed to read SRT {}", path.display()))?;
    let raw = String::from_utf8_lossy(&bytes);
    let clean = raw.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let rx = srt_ts_re();
    let mut cues = Vec::new();

    for block in clean.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(ti) = lines.iter().position(|l| rx.is_match(l)) else {
            continue;
        };
        let Some(caps) = rx.captures(lines[ti]) else {
            continue;
        };
        let to_sec = |h: &str, m: &str, s: &str, ms: &str| -> f64 {
            h.parse::<f64>().unwrap_or(0.0) * 3600.0
                + m.parse::<f64>().unwrap_or(0.0) * 60.0
                + s.parse::<f64>().unwrap_or(0.0)
                + ms.parse::<f64>().unwrap_or(0.0) / 1000.0
        };
        let start = to_sec(&caps[1], &caps[2], &caps[3], &caps[4]);
        let end = to_sec(&caps[5], &caps[6], &caps[7], &caps[8]);
        let text = lines[ti + 1..].join("\n").trim().to_string();
        if end > start && !text.is_empty() {
            cues.push((start, end, text));
        }
    }

    Ok(cues)
}

pub fn find_srt_for_clip(clip_path: &Path, segments_dir: &Path) -> Option<PathBuf> {
    let direct = clip_path.with_extension("srt");
    if direct.exists() && fs::metadata(&direct).is_ok_and(|m| m.len() > 0) {
        return Some(direct);
    }
    if let Some(stem) = clip_path.file_stem() {
        let fallback = segments_dir.join(format!("{}.srt", stem.to_string_lossy()));
        if fallback.exists() && fs::metadata(&fallback).is_ok_and(|m| m.len() > 0) {
            return Some(fallback);
        }
    }
    None
}

pub fn decode_pcm_f32(media_path: &Path, sample_rate: u32) -> Result<Vec<f32>> {
    let out = Command::new(resolve_ffmpeg_ingest_bin())
        .args(["-nostdin", "-loglevel", "error", "-threads", "2", "-i"])
        .arg(media_path)
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            &sample_rate.to_string(),
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("failed to launch ffmpeg for {}", media_path.display()))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!(
            "FFmpeg audio decode failed for {}: {}",
            media_path.display(),
            err.trim()
        );
    }

    let (chunks, _) = out.stdout.as_chunks::<2>();
    let mut samples = Vec::with_capacity(chunks.len());
    for &pair in chunks {
        let v = i16::from_le_bytes(pair);
        samples.push(v as f32 / 32768.0);
    }
    Ok(samples)
}

fn collect_chunks_from_dirs(
    segments_dir: &Path,
    burned_dir: Option<&Path>,
    prefer_burned: bool,
) -> Vec<PathBuf> {
    let mut by_name: BTreeMap<String, PathBuf> = BTreeMap::new();
    let dirs: Vec<&Path> = if prefer_burned {
        let mut v = vec![segments_dir];
        if let Some(bd) = burned_dir {
            v.push(bd);
        }
        v
    } else {
        let mut v = Vec::new();
        if let Some(bd) = burned_dir {
            v.push(bd);
        }
        v.push(segments_dir);
        v
    };

    for dir in dirs {
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() || !fs::metadata(&p).is_ok_and(|m| m.len() > 0) {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with("chunk_") && name.ends_with(".mp4") {
                by_name.insert(name.to_string(), p);
            }
        }
    }

    let mut out: Vec<PathBuf> = by_name.into_values().collect();
    out.sort_by(|a, b| {
        parse_chunk_start_dt(a)
            .cmp(&parse_chunk_start_dt(b))
            .then_with(|| a.file_name().cmp(&b.file_name()))
    });
    out
}

fn parse_cutoff_dt(raw: &str, default_date: NaiveDate) -> Result<NaiveDateTime> {
    let s = raw.trim();
    if let Some((d_part, t_part)) = s.split_once(':')
        && d_part.len() == 8
        && d_part.chars().all(|c| c.is_ascii_digit())
    {
        let date = NaiveDate::parse_from_str(d_part, "%Y%m%d")
            .with_context(|| format!("invalid date in cutoff '{raw}'"))?;
        let time = NaiveTime::parse_from_str(t_part, "%H:%M:%S")
            .or_else(|_| NaiveTime::parse_from_str(t_part, "%H:%M"))
            .with_context(|| format!("invalid time in cutoff '{raw}'"))?;
        return Ok(date.and_time(time));
    }
    if let Ok(dt) = NaiveDateTime::parse_from_str(s, "%Y%m%d_%H%M%S") {
        return Ok(dt);
    }
    let time = NaiveTime::parse_from_str(s, "%H:%M:%S")
        .or_else(|_| NaiveTime::parse_from_str(s, "%H:%M"))
        .with_context(|| format!("invalid cutoff '{raw}' (expected HH:MM[:SS] or YYYYMMDD:HH:MM[:SS])"))?;
    Ok(default_date.and_time(time))
}

pub fn select_chunks(args: &ChunkSelectArgs) -> Result<Vec<PathBuf>> {
    if let Some(ref explicit) = args.explicit_chunks {
        let mut resolved = Vec::new();
        for raw in explicit {
            let mut p = PathBuf::from(raw);
            if !p.exists() {
                let fname = p
                    .file_name()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(raw));
                let search_dirs: Vec<&Path> = if args.prefer_burned {
                    let mut v = Vec::new();
                    if let Some(ref bd) = args.burned_dir {
                        v.push(bd.as_path());
                    }
                    v.push(args.segments_dir.as_path());
                    v
                } else {
                    let mut v = vec![args.segments_dir.as_path()];
                    if let Some(ref bd) = args.burned_dir {
                        v.push(bd.as_path());
                    }
                    v
                };
                for dir in search_dirs {
                    let cand = dir.join(&fname);
                    if cand.exists() {
                        p = cand;
                        break;
                    }
                }
            }
            if p.exists() && fs::metadata(&p).is_ok_and(|m| m.len() > 0) {
                resolved.push(p);
            } else {
                println!("[Warning] Chunk not found: {raw}");
            }
        }
        resolved.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        return Ok(resolved);
    }

    let mut chunks = collect_chunks_from_dirs(
        &args.segments_dir,
        args.burned_dir.as_deref(),
        args.prefer_burned,
    );
    if chunks.is_empty() {
        return Ok(chunks);
    }

    if let Some(ref after_raw) = args.after {
        let target_name = Path::new(after_raw)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(after_raw);
        if let Some(pos) = chunks
            .iter()
            .position(|c| c.file_name().and_then(|n| n.to_str()) == Some(target_name))
        {
            chunks = chunks[pos + 1..].to_vec();
        } else if let Some(after_dt) = parse_chunk_start_dt(Path::new(target_name)) {
            chunks.retain(|c| parse_chunk_start_dt(c).is_some_and(|dt| dt > after_dt));
        } else {
            bail!("Could not resolve --after chunk '{after_raw}'");
        }
    }

    if let Some(ref raw_day) = args.day {
        let clean: String = raw_day.chars().filter(char::is_ascii_digit).collect();
        if clean.len() != 8 {
            bail!("Invalid --day '{raw_day}' (expected YYYYMMDD or YYYY-MM-DD)");
        }
        let d = NaiveDate::parse_from_str(&clean, "%Y%m%d")?;
        let day_start = d.and_hms_opt(5, 0, 0).unwrap();
        let day_end = day_start + Duration::days(1);
        chunks.retain(|c| {
            parse_chunk_start_dt(c).is_some_and(|dt| dt >= day_start && dt < day_end)
        });
    }

    let default_date = if let Some(ref raw_date) = args.date {
        let clean: String = raw_date.chars().filter(char::is_ascii_digit).collect();
        NaiveDate::parse_from_str(&clean, "%Y%m%d")
            .with_context(|| format!("invalid --date '{raw_date}'"))?
    } else {
        chunks
            .last()
            .and_then(|p| parse_chunk_start_dt(p))
            .map(|dt| dt.date())
            .unwrap_or_else(|| Local::now().date_naive())
    };

    if let Some(ref since_raw) = args.since {
        let since_dt = parse_cutoff_dt(since_raw, default_date)?;
        chunks.retain(|c| parse_chunk_start_dt(c).is_some_and(|dt| dt >= since_dt));
    }
    if let Some(ref until_raw) = args.until {
        let until_dt = parse_cutoff_dt(until_raw, default_date)?;
        chunks.retain(|c| parse_chunk_start_dt(c).is_some_and(|dt| dt <= until_dt));
    }
    if let Some(hours) = args.hours
        && let Some(latest_dt) = chunks.last().and_then(|p| parse_chunk_start_dt(p))
    {
        let cutoff = latest_dt - td_secs(hours * 3600.0);
        chunks.retain(|c| parse_chunk_start_dt(c).is_some_and(|dt| dt >= cutoff));
    }
    if let Some(last_n) = args.last
        && last_n > 0
        && chunks.len() > last_n
    {
        chunks = chunks[chunks.len() - last_n..].to_vec();
    }

    Ok(chunks)
}

/// Splits chronologically sorted chunks into contiguous blocks while isolating standalone
/// `EPISODE_ONLY` inserts and episode/livestream transitions across >20s gaps.
pub fn group_chunks_into_blocks_with_probe(
    chunks: &[PathBuf],
    max_gap_sec: f64,
    max_block_minutes: f64,
    probe_fn: &dyn Fn(&Path) -> f64,
) -> Vec<Vec<PathBuf>> {
    if chunks.is_empty() {
        return Vec::new();
    }

    let max_block_sec = (max_block_minutes * 60.0).max(60.0);
    let mut blocks: Vec<Vec<PathBuf>> = Vec::new();
    let mut cur_block: Vec<PathBuf> = Vec::new();
    let mut cur_block_dur = 0.0_f64;
    let mut prev_end_dt: Option<NaiveDateTime> = None;
    let mut prev_is_ep = false;
    let mut prev_is_ep_only = false;

    for chunk in chunks {
        let Some(c_start) = parse_chunk_start_dt(chunk) else {
            continue;
        };
        let c_dur = probe_fn(chunk);
        if c_dur <= 0.0 {
            continue;
        }

        let cname = chunk.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let cur_is_ep = episode_scene_chunk_re().is_match(cname);
        let cur_is_ep_only =
            cur_is_ep && read_episode_chunk_status(chunk).as_deref() == Some("EPISODE_ONLY");
        let wall_gap = prev_end_dt.map_or(0.0, |pe| diff_secs(c_start, pe));

        let gap_exceeded = prev_end_dt.is_some() && wall_gap > max_gap_sec;
        let ep_only_boundary = !cur_block.is_empty() && (cur_is_ep_only || prev_is_ep_only);
        let ep_gap_boundary =
            !cur_block.is_empty() && (cur_is_ep != prev_is_ep) && wall_gap > 20.0;
        let dur_exceeded = !cur_block.is_empty() && (cur_block_dur + c_dur) > max_block_sec;

        if !cur_block.is_empty()
            && (gap_exceeded || ep_only_boundary || ep_gap_boundary || dur_exceeded)
        {
            blocks.push(cur_block);
            cur_block = Vec::new();
            cur_block_dur = 0.0;
        }

        cur_block.push(chunk.clone());
        cur_block_dur += c_dur;
        prev_end_dt = Some(c_start + td_secs(c_dur));
        prev_is_ep = cur_is_ep;
        prev_is_ep_only = cur_is_ep_only;
    }

    if !cur_block.is_empty() {
        blocks.push(cur_block);
    }
    blocks
}

pub fn build_chunk_audio_block_with_probe(
    block_index: usize,
    chunk_paths: &[PathBuf],
    segments_dir: &Path,
    decode_audio: bool,
    probe_fn: &dyn Fn(&Path) -> f64,
) -> Option<AudioBlock> {
    let mut segments = Vec::with_capacity(chunk_paths.len());

    if !decode_audio {
        let mut cursor_sec = 0.0_f64;
        for chunk_path in chunk_paths {
            let dur = probe_fn(chunk_path);
            if dur <= 0.0 {
                continue;
            }
            let srt_path = find_srt_for_clip(chunk_path, segments_dir);
            let cues = srt_path
                .as_deref()
                .and_then(|p| parse_srt_file(p).ok())
                .unwrap_or_default();
            segments.push(ChunkSegment {
                src_path: chunk_path.clone(),
                start_dt: parse_chunk_start_dt(chunk_path),
                timeline_start: cursor_sec,
                timeline_end: cursor_sec + dur,
                srt_path,
                cues,
            });
            cursor_sec += dur;
        }
        if segments.is_empty() {
            return None;
        }
        return Some(AudioBlock {
            block_index,
            duration_sec: cursor_sec,
            segments,
            audio: None,
            is_chunk_mode: true,
        });
    }

    let mut all_samples: Vec<f32> = Vec::new();
    for chunk_path in chunk_paths {
        let pcm = match decode_pcm_f32(chunk_path, SAMPLE_RATE) {
            Ok(s) => s,
            Err(e) => {
                println!(
                    "[Audio Warning] Skipping {}: {e}",
                    chunk_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("chunk")
                );
                continue;
            }
        };
        if pcm.is_empty() {
            continue;
        }
        let t_start = all_samples.len() as f64 / SAMPLE_RATE as f64;
        all_samples.extend_from_slice(&pcm);
        let t_end = all_samples.len() as f64 / SAMPLE_RATE as f64;

        let srt_path = find_srt_for_clip(chunk_path, segments_dir);
        let cues = srt_path
            .as_deref()
            .and_then(|p| parse_srt_file(p).ok())
            .unwrap_or_default();
        segments.push(ChunkSegment {
            src_path: chunk_path.clone(),
            start_dt: parse_chunk_start_dt(chunk_path),
            timeline_start: t_start,
            timeline_end: t_end,
            srt_path,
            cues,
        });
    }

    if segments.is_empty() || all_samples.is_empty() {
        return None;
    }

    let duration_sec = all_samples.len() as f64 / SAMPLE_RATE as f64;
    Some(AudioBlock {
        block_index,
        duration_sec,
        segments,
        audio: Some(all_samples),
        is_chunk_mode: true,
    })
}

pub fn build_single_file_block(
    media_path: &Path,
    srt_path: Option<&Path>,
    decode_audio: bool,
) -> Result<AudioBlock> {
    let (audio, mut dur) = if decode_audio {
        let pcm = decode_pcm_f32(media_path, SAMPLE_RATE)?;
        let d = pcm.len() as f64 / SAMPLE_RATE as f64;
        (Some(pcm), d)
    } else {
        (None, probe_media_duration(media_path, 0.0))
    };

    let resolved_srt = srt_path.map(PathBuf::from).or_else(|| {
        let auto = media_path.with_extension("srt");
        (auto.exists() && fs::metadata(&auto).is_ok_and(|m| m.len() > 0)).then_some(auto)
    });

    let cues = match resolved_srt.as_deref() {
        Some(p) if p.exists() => parse_srt_file(p)?,
        _ => Vec::new(),
    };

    if dur <= 0.0
        && let Some(max_end) = cues.iter().map(|c| c.1).reduce(f64::max)
    {
        dur = max_end + 5.0;
    }

    Ok(AudioBlock {
        block_index: 0,
        duration_sec: dur,
        segments: vec![ChunkSegment {
            src_path: media_path.to_path_buf(),
            start_dt: None,
            timeline_start: 0.0,
            timeline_end: dur,
            srt_path: resolved_srt,
            cues,
        }],
        audio,
        is_chunk_mode: false,
    })
}

fn linear_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Rolling-median loudness spike detector anchored to block-level dialogue loudness.
pub fn detect_rms_spikes(audio: &[f32], sr: u32, cfg: &RmsConfig) -> Vec<RawTrigger> {
    let hop_samples = ((cfg.hop_sec * sr as f64).round() as usize).max(1);
    let n_hops = audio.len() / hop_samples;
    if n_hops <= cfg.baseline_steps {
        return Vec::new();
    }

    let mut db = Vec::with_capacity(n_hops);
    for h in 0..n_hops {
        let frame = &audio[h * hop_samples..(h + 1) * hop_samples];
        let sum_sq: f64 = frame.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rms = (sum_sq / hop_samples as f64).sqrt();
        db.push(20.0 * rms.max(1e-5).log10());
    }

    let mut active_db: Vec<f64> = db.iter().copied().filter(|&v| v > -45.0).collect();
    let block_floor_db = if active_db.len() >= 20 {
        active_db.sort_by(f64::total_cmp);
        linear_percentile(&active_db, 75.0) + 3.0
    } else {
        cfg.min_peak_db
    };
    let eff_min_peak = cfg.min_peak_db.max(block_floor_db);

    let mut hits = Vec::new();
    let cooldown_steps = ((cfg.cooldown_sec / cfg.hop_sec).round() as usize).max(1);
    let mut win_buf = Vec::with_capacity(cfg.baseline_steps);

    let mut i = cfg.baseline_steps;
    while i < n_hops {
        win_buf.clear();
        win_buf.extend_from_slice(&db[i - cfg.baseline_steps..i]);
        win_buf.sort_by(f64::total_cmp);
        let mid = win_buf.len() / 2;
        let baseline_db = if win_buf.len().is_multiple_of(2) {
            (win_buf[mid - 1] + win_buf[mid]) * 0.5
        } else {
            win_buf[mid]
        };

        let curr_db = db[i];
        let jump = curr_db - baseline_db;
        if jump >= cfg.min_jump_db && curr_db > eff_min_peak {
            let t = i as f64 * cfg.hop_sec;
            hits.push(RawTrigger {
                start_sec: (t - cfg.pad_before).max(0.0),
                end_sec: t + cfg.pad_after,
                raw_start_sec: (t - 0.5).max(0.0),
                raw_end_sec: t + 1.5,
                signal_type: "rms_spike".to_string(),
                tag: format!("rms_spike(+{jump:.1}dB,peak={curr_db:.1}dB)"),
                strength: round2(jump),
            });
            i += cooldown_steps;
        } else {
            i += 1;
        }
    }

    hits
}

pub fn load_episode_exclusion_windows(
    align_paths: &[PathBuf],
    exclude_mode: &str,
    keep_extended_ratio: f64,
    merge_gap_sec: f64,
    cue_pad_sec: f64,
) -> Result<(Vec<(NaiveDateTime, NaiveDateTime)>, usize)> {
    let mut raw_windows: Vec<(NaiveDateTime, NaiveDateTime)> = Vec::new();
    let mut kept_extended = 0usize;
    let pad = td_secs(cue_pad_sec);

    for ap in align_paths {
        if !ap.exists() {
            bail!("Alignment/exclusion JSON not found: {}", ap.display());
        }
        let raw_text = fs::read_to_string(ap)
            .with_context(|| format!("failed to read {}", ap.display()))?;
        let data: Value = serde_json::from_str(&raw_text)
            .with_context(|| format!("failed to parse {}", ap.display()))?;

        if keep_extended_ratio > 0.0
            && let Some(ep_id) = data.get("episode_id").and_then(Value::as_str)
        {
            let merged_manifest = Path::new("replaced_by_ep").join(ep_id).join("manifest.json");
            if merged_manifest.exists() {
                println!(
                    "[Exclude Notice] {ep_id} is currently merged into segments/ \
                     ({}); extended livestream scenes archived in replaced_by_ep/{ep_id}/ \
                     won't appear unless you run `episode-align --revert {ep_id}` first.",
                    merged_manifest.display()
                );
            }
        }

        if let Some(spans) = data.get("aired_live_spans").and_then(Value::as_array) {
            for sp in spans {
                let cov = sp
                    .get("live_coverage_ratio")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                if keep_extended_ratio > 0.0 && cov < keep_extended_ratio {
                    kept_extended += 1;
                    continue;
                }
                if exclude_mode == "cue" {
                    if let Some(cs_list) = sp.get("matched_cue_spans").and_then(Value::as_array) {
                        for cs in cs_list {
                            if let (Some(w_iso), Some(e_iso)) = (
                                cs.get("wall_iso").and_then(Value::as_str),
                                cs.get("end_iso").and_then(Value::as_str),
                            ) && let (Some(s_dt), Some(e_dt)) =
                                (parse_iso_dt(w_iso), parse_iso_dt(e_iso))
                            {
                                raw_windows.push((s_dt - pad, e_dt + pad));
                            }
                        }
                    }
                } else if let (Some(s_iso), Some(e_iso)) = (
                    sp.get("live_start_iso").and_then(Value::as_str),
                    sp.get("live_end_iso").and_then(Value::as_str),
                ) && let (Some(s_dt), Some(e_dt)) = (parse_iso_dt(s_iso), parse_iso_dt(e_iso))
                {
                    raw_windows.push((s_dt - pad, e_dt + pad));
                }
            }
        } else if let Some(wins) = data.get("excluded_windows").and_then(Value::as_array) {
            for w in wins {
                if let (Some(s_iso), Some(e_iso)) = (
                    w.get("start_iso").and_then(Value::as_str),
                    w.get("end_iso").and_then(Value::as_str),
                ) && let (Some(s_dt), Some(e_dt)) = (parse_iso_dt(s_iso), parse_iso_dt(e_iso))
                {
                    raw_windows.push((s_dt, e_dt));
                }
            }
            if let Some(ext) = data.get("kept_extended_scenes").and_then(Value::as_array) {
                kept_extended += ext.len();
            }
        }
    }

    if raw_windows.is_empty() {
        return Ok((Vec::new(), kept_extended));
    }

    raw_windows.sort_by_key(|&(s, _)| s);
    let mut merged: Vec<(NaiveDateTime, NaiveDateTime)> = vec![raw_windows[0]];
    for (s_dt, e_dt) in raw_windows.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if diff_secs(s_dt, last.1) <= merge_gap_sec {
            if e_dt > last.1 {
                last.1 = e_dt;
            }
        } else {
            merged.push((s_dt, e_dt));
        }
    }

    Ok((merged, kept_extended))
}

pub fn is_chunk_fully_excluded(
    chunk_path: &Path,
    exclude_windows: &[(NaiveDateTime, NaiveDateTime)],
    probe_fn: &dyn Fn(&Path) -> f64,
) -> bool {
    if exclude_windows.is_empty() {
        return false;
    }
    let Some(c_start) = parse_chunk_start_dt(chunk_path) else {
        return false;
    };
    let c_dur = probe_fn(chunk_path).max(0.0);
    let c_end = c_start + td_secs(c_dur);
    exclude_windows
        .iter()
        .any(|&(ex_s, ex_e)| ex_s <= c_start && ex_e >= c_end)
}

pub fn dt_overlaps_windows(
    s_dt: NaiveDateTime,
    e_dt: NaiveDateTime,
    exclude_windows: &[(NaiveDateTime, NaiveDateTime)],
) -> bool {
    exclude_windows
        .iter()
        .any(|&(ex_s, ex_e)| s_dt < ex_e && e_dt > ex_s)
}

pub fn locate_timestamp_in_block(
    block: &AudioBlock,
    t_sec: f64,
) -> (String, f64, String, Option<NaiveDateTime>) {
    for seg in &block.segments {
        if t_sec >= seg.timeline_start && t_sec <= seg.timeline_end {
            let rel_s = (t_sec - seg.timeline_start).max(0.0);
            let w_dt = seg.start_dt.map(|dt| dt + td_secs(rel_s));
            let wall = w_dt
                .map(|dt| dt.format("%H:%M:%S").to_string())
                .unwrap_or_else(|| fmt_hms(t_sec));
            let cname = seg
                .src_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();
            return (cname, round2(rel_s), wall, w_dt);
        }
    }
    if let Some(last) = block.segments.last() {
        let rel_s = (t_sec - last.timeline_start).clamp(0.0, last.duration());
        let w_dt = last.start_dt.map(|dt| dt + td_secs(rel_s));
        let wall = w_dt
            .map(|dt| dt.format("%H:%M:%S").to_string())
            .unwrap_or_else(|| fmt_hms(t_sec));
        let cname = last
            .src_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        return (cname, round2(rel_s), wall, w_dt);
    }
    ("unknown".to_string(), round2(t_sec), fmt_hms(t_sec), None)
}

pub fn filter_triggers_by_exclusions(
    block: &AudioBlock,
    triggers: Vec<RawTrigger>,
    exclude_windows: &[(NaiveDateTime, NaiveDateTime)],
) -> Vec<RawTrigger> {
    if exclude_windows.is_empty() || triggers.is_empty() {
        return triggers;
    }
    triggers
        .into_iter()
        .filter(|tr| {
            let (_, _, _, s_dt) = locate_timestamp_in_block(block, tr.raw_start_sec);
            let (_, _, _, e_dt) = locate_timestamp_in_block(block, tr.raw_end_sec);
            !(s_dt.is_some()
                && e_dt.is_some()
                && dt_overlaps_windows(s_dt.unwrap(), e_dt.unwrap(), exclude_windows))
        })
        .collect()
}

pub fn collect_block_cues(
    block: &AudioBlock,
    exclude_windows: &[(NaiveDateTime, NaiveDateTime)],
) -> Vec<BlockCue> {
    let mut flat = Vec::new();
    for seg in &block.segments {
        let seg_dur = seg.duration();
        let cname = seg
            .src_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        for (c_start, c_end, text) in &seg.cues {
            if *c_start >= seg_dur || *c_end <= 0.0 {
                continue;
            }
            let clipped_s = c_start.max(0.0);
            let clipped_e = c_end.min(seg_dur);
            if clipped_e <= clipped_s {
                continue;
            }
            let b_start = seg.timeline_start + clipped_s;
            let b_end = seg.timeline_start + clipped_e;
            let wall_dt = seg.start_dt.map(|dt| dt + td_secs(clipped_s));
            let end_dt = seg.start_dt.map(|dt| dt + td_secs(clipped_e));
            if !exclude_windows.is_empty()
                && let (Some(w), Some(e)) = (wall_dt, end_dt)
                && dt_overlaps_windows(w, e, exclude_windows)
            {
                continue;
            }
            let wall_time = wall_dt
                .map(|dt| dt.format("%H:%M:%S").to_string())
                .unwrap_or_else(|| fmt_hms(b_start));
            let squashed = text.split_whitespace().collect::<Vec<_>>().join(" ");
            flat.push(BlockCue {
                block_start: round3(b_start),
                block_end: round3(b_end),
                chunk: cname.to_string(),
                chunk_start: round2(clipped_s),
                chunk_end: round2(clipped_e),
                time: wall_time,
                wall_iso: wall_dt.map(fmt_iso_ms),
                end_iso: end_dt.map(fmt_iso_ms),
                text: squashed,
            });
        }
    }
    flat.sort_by(|a, b| a.block_start.total_cmp(&b.block_start));
    flat
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

pub fn detect_transcript_cues(
    block_cues: &[BlockCue],
    pad_before: f64,
    pad_after: f64,
) -> Vec<RawTrigger> {
    let mut hits = Vec::new();
    let rx_comedy = comedy_lexical_re();
    let rx_drama = drama_cue_re();
    let rx_heartfelt = heartfelt_cue_re();
    let rx_story = story_cue_re();
    let rx_swear = swear_cue_re();

    for (idx, cue) in block_cues.iter().enumerate() {
        let s = cue.block_start;
        let e = cue.block_end;
        let clean = cue.text.as_str();
        if clean.is_empty() {
            continue;
        }
        let gap_after = block_cues
            .get(idx + 1)
            .map_or(0.0, |next| next.block_start - e);
        let snippet = clip_chars(clean, 28);

        let mut matched_primary = false;
        if rx_comedy.is_match(clean) {
            hits.push(RawTrigger {
                start_sec: (s - pad_before).max(0.0),
                end_sec: e + pad_after,
                raw_start_sec: s,
                raw_end_sec: e,
                signal_type: "comedy_cue".to_string(),
                tag: format!(r#"comedy_cue("{snippet}")"#),
                strength: 1.0,
            });
            matched_primary = true;
        }

        if rx_drama.is_match(clean) {
            hits.push(RawTrigger {
                start_sec: (s - pad_before).max(0.0),
                end_sec: e + pad_after,
                raw_start_sec: s,
                raw_end_sec: e,
                signal_type: "drama_cue".to_string(),
                tag: format!(r#"drama_cue("{snippet}")"#),
                strength: 1.0,
            });
            matched_primary = true;
        }

        if rx_heartfelt.is_match(clean) {
            hits.push(RawTrigger {
                start_sec: (s - pad_before.max(15.0)).max(0.0),
                end_sec: e + pad_after.max(15.0),
                raw_start_sec: s,
                raw_end_sec: e,
                signal_type: "heartfelt_cue".to_string(),
                tag: format!(r#"heartfelt_cue("{snippet}")"#),
                strength: 1.0,
            });
            matched_primary = true;
        }

        if rx_story.is_match(clean) {
            hits.push(RawTrigger {
                start_sec: (s - pad_before).max(0.0),
                end_sec: e + pad_after,
                raw_start_sec: s,
                raw_end_sec: e,
                signal_type: "story_cue".to_string(),
                tag: format!(r#"story_cue("{snippet}")"#),
                strength: 1.0,
            });
            matched_primary = true;
        }

        if rx_swear.is_match(clean) {
            let sw_pb = (pad_before * 0.6).max(5.0);
            let sw_pa = (pad_after * 0.6).max(5.0);
            hits.push(RawTrigger {
                start_sec: (s - sw_pb).max(0.0),
                end_sec: e + sw_pa,
                raw_start_sec: s,
                raw_end_sec: e,
                signal_type: "swear_cue".to_string(),
                tag: "swear_cue".to_string(),
                strength: 1.0,
            });
        }

        let is_punchy_beat = (clean.chars().count() <= 45
            && (clean.contains('!') || clean.contains("?!")))
            || (1.5..=4.5).contains(&gap_after);
        if !matched_primary && is_punchy_beat {
            let reason = if clean.contains('!') {
                "punchy_exclaim".to_string()
            } else {
                format!("beat_gap({gap_after:.1}s)")
            };
            hits.push(RawTrigger {
                start_sec: (s - 6.0).max(0.0),
                end_sec: e + 6.0,
                raw_start_sec: s,
                raw_end_sec: e,
                signal_type: "comedic_beat".to_string(),
                tag: format!("comedic_beat({reason})"),
                strength: 1.0,
            });
        }
    }

    hits
}

pub fn score_and_classify_triggers(events: &[RawTrigger]) -> (f64, String, Vec<String>) {
    let mut by_type: BTreeMap<&str, Vec<&RawTrigger>> = BTreeMap::new();
    for ev in events {
        by_type.entry(ev.signal_type.as_str()).or_default().push(ev);
    }

    let mut score = 0.0_f64;
    for (&sig_type, group) in &by_type {
        let base = signal_base_weight(sig_type);
        let count_bonus = (0.35 * (group.len().saturating_sub(1)) as f64).min(1.5);
        let strength_bonus = match sig_type {
            "laughter" => {
                let max_p = group.iter().map(|g| g.strength).fold(0.0_f64, f64::max);
                ((max_p - 0.20) * 3.0).clamp(0.0, 1.5)
            }
            "rms_spike" => {
                let max_j = group.iter().map(|g| g.strength).fold(0.0_f64, f64::max);
                if max_j >= 14.0 { 0.6 } else { 0.0 }
            }
            "banter" => {
                let max_s = group.iter().map(|g| g.strength).fold(0.0_f64, f64::max);
                ((max_s - 1.0) * 0.5).clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        score += base + count_bonus + strength_bonus;
    }

    let unique_types: Vec<String> = by_type.keys().map(|s| (*s).to_string()).collect();
    if unique_types.len() > 1 {
        score += (unique_types.len() - 1) as f64;
    }

    let has_laughter = by_type.contains_key("laughter");
    let has_comedy_text = by_type.contains_key("comedy_cue");
    let has_drama_text = by_type.contains_key("drama_cue");
    let has_heartfelt = by_type.contains_key("heartfelt_cue");
    let has_story = by_type.contains_key("story_cue");

    let category = if (has_laughter || has_comedy_text) && has_drama_text {
        "comedy_drama"
    } else if has_heartfelt && !has_drama_text && !has_laughter {
        "heartfelt"
    } else if has_drama_text {
        "drama"
    } else if has_story && !has_laughter && !has_comedy_text {
        "story"
    } else {
        "comedy"
    };

    (round2(score), category.to_string(), unique_types)
}

pub fn map_interval_to_chunks(
    block: &AudioBlock,
    start_sec: f64,
    end_sec: f64,
) -> (
    Vec<ChunkSliceRef>,
    Option<String>,
    Option<NaiveDateTime>,
    Option<NaiveDateTime>,
) {
    let mut overlaps = Vec::new();
    let mut first_wall_dt: Option<NaiveDateTime> = None;
    let mut last_wall_dt: Option<NaiveDateTime> = None;

    for seg in &block.segments {
        let ov_s = start_sec.max(seg.timeline_start);
        let ov_e = end_sec.min(seg.timeline_end);
        if (ov_e - ov_s) < 0.25 {
            continue;
        }
        let rel_s = round2(ov_s - seg.timeline_start);
        let rel_e = round2(ov_e - seg.timeline_start);
        let cname = seg
            .src_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let spec = format!("{cname}:{rel_s:.2}-{rel_e:.2}");
        overlaps.push(ChunkSliceRef {
            chunk: cname,
            start_sec: rel_s,
            end_sec: rel_e,
            spec,
        });
        if let Some(s_dt) = seg.start_dt {
            let w_s = s_dt + td_secs(rel_s);
            let w_e = s_dt + td_secs(rel_e);
            first_wall_dt = Some(first_wall_dt.map_or(w_s, |cur| cur.min(w_s)));
            last_wall_dt = Some(last_wall_dt.map_or(w_e, |cur| cur.max(w_e)));
        }
    }

    let wallclock_spec = if let (Some(f_dt), Some(mut l_dt)) = (first_wall_dt, last_wall_dt) {
        if l_dt <= f_dt {
            l_dt = f_dt + Duration::seconds(2);
            last_wall_dt = Some(l_dt);
        }
        Some(format!(
            "{}:{}-{}",
            f_dt.format("%Y%m%d"),
            f_dt.format("%H:%M:%S"),
            l_dt.format("%H:%M:%S")
        ))
    } else {
        None
    };

    (overlaps, wallclock_spec, first_wall_dt, last_wall_dt)
}

pub fn merge_block_triggers(
    block: &AudioBlock,
    triggers: &[RawTrigger],
    block_cues: &[BlockCue],
    merge_gap: f64,
    min_score: f64,
    keep_weak: bool,
) -> Vec<CandidateItem> {
    if triggers.is_empty() {
        return Vec::new();
    }

    let mut ordered: Vec<&RawTrigger> = triggers.iter().collect();
    ordered.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));

    let mut groups: Vec<(f64, f64, Vec<RawTrigger>)> = vec![(
        ordered[0].start_sec,
        ordered[0].end_sec,
        vec![ordered[0].clone()],
    )];
    for &tr in ordered.iter().skip(1) {
        let prev = groups.last_mut().unwrap();
        if tr.start_sec <= prev.1 + merge_gap {
            prev.1 = prev.1.max(tr.end_sec);
            prev.2.push(tr.clone());
        } else {
            groups.push((tr.start_sec, tr.end_sec, vec![tr.clone()]));
        }
    }

    let mut candidates = Vec::new();
    for (raw_s, raw_e, g_events) in groups {
        let g_start = raw_s.clamp(0.0, block.duration_sec);
        let g_end = raw_e.clamp(g_start, block.duration_sec);
        if (g_end - g_start) < 2.0 {
            continue;
        }

        let (score, category, unique_types) = score_and_classify_triggers(&g_events);
        if !keep_weak && unique_types.iter().all(|t| is_weak_only_signal(t)) {
            continue;
        }
        if score < min_score {
            continue;
        }

        let lines_affected: Vec<LineAffected> = block_cues
            .iter()
            .filter(|c| c.block_end >= g_start && c.block_start <= g_end)
            .map(|c| LineAffected {
                line_id: None,
                time: c.time.clone(),
                chunk: c.chunk.clone(),
                start: c.chunk_start,
                end: c.chunk_end,
                text: c.text.clone(),
            })
            .collect();

        let (chunk_slices, wall_spec, start_dt, end_dt) =
            map_interval_to_chunks(block, g_start, g_end);
        let mut preview = lines_affected
            .iter()
            .take(2)
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" / ");
        if preview.chars().count() > 110 {
            let clipped = clip_chars(&preview, 107);
            preview = format!("{}...", clipped.trim_end());
        }

        let trigger_tags: Vec<String> = g_events
            .iter()
            .map(|e| e.tag.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let chunk_specs = chunk_slices.iter().map(|s| s.spec.clone()).collect();

        candidates.push(CandidateItem {
            block_index: block.block_index,
            is_candidate: true,
            review_status: "pending".to_string(),
            category,
            title: None,
            chapter_header: None,
            rating: None,
            score,
            reason: None,
            start_line: None,
            end_line: None,
            signal_types: unique_types,
            start_sec: round2(g_start),
            end_sec: round2(g_end),
            start_hms: fmt_hms(g_start),
            end_hms: fmt_hms(g_end),
            duration_sec: round1(g_end - g_start),
            wallclock_start: start_dt.map(|dt| dt.format("%Y-%m-%dT%H:%M:%S").to_string()),
            wallclock_end: end_dt.map(|dt| dt.format("%Y-%m-%dT%H:%M:%S").to_string()),
            wallclock_spec: wall_spec,
            chunk_specs,
            chunks: chunk_slices,
            triggers: trigger_tags,
            audio_hints: Vec::new(),
            preview,
            lines_affected,
        });
    }

    candidates
}

fn candidate_bounds_key(cand: &CandidateItem) -> (&'static str, f64, f64) {
    if let (Some(ws), Some(we)) = (&cand.wallclock_start, &cand.wallclock_end)
        && let (Some(s_dt), Some(e_dt)) = (parse_iso_dt(ws), parse_iso_dt(we))
    {
        return (
            "wall",
            s_dt.and_utc().timestamp() as f64,
            e_dt.and_utc().timestamp() as f64,
        );
    }
    ("rel", cand.start_sec, cand.end_sec)
}

pub fn deduplicate_candidates(
    existing: Vec<CandidateItem>,
    new_candidates: Vec<CandidateItem>,
    tolerance_sec: f64,
) -> (Vec<CandidateItem>, usize) {
    let mut merged = existing;
    let mut existing_keys: Vec<(&'static str, f64, f64)> =
        merged.iter().map(candidate_bounds_key).collect();
    let mut added = 0usize;

    for cand in new_candidates {
        let key = candidate_bounds_key(&cand);
        let is_dup = existing_keys.iter().any(|&(em, es, ee)| {
            em == key.0 && (es - key.1).abs() <= tolerance_sec && (ee - key.2).abs() <= tolerance_sec
        });
        if !is_dup {
            existing_keys.push(key);
            merged.push(cand);
            added += 1;
        }
    }

    (merged, added)
}

fn sanitize_comment(text: &str) -> String {
    sanitize_comment_re().replace_all(text, " ").trim().to_string()
}

pub fn write_highlights_spec(
    candidates: &[CandidateItem],
    out_spec: &Path,
    spec_format: &str,
    group_by_category: bool,
) -> Result<usize> {
    let out_name = out_spec
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("moments.txt");
    let mut lines = vec![
        format!(
            "# Generated by find-comedy-candidates on {}",
            Local::now().format("%Y-%m-%d %H:%M:%S")
        ),
        format!("# Usage: python highlights.py --file {out_name} --dry-run"),
        String::new(),
    ];

    let mut written = 0usize;
    let is_refined_list =
        !candidates.is_empty() && candidates.iter().all(|c| c.chapter_header.is_some());

    if is_refined_list {
        let mut ordered: Vec<&CandidateItem> = candidates.iter().collect();
        if group_by_category {
            let cat_rank: HashMap<&str, usize> = GEMINI_VALID_CATEGORIES
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i))
                .collect();
            ordered.sort_by(|a, b| {
                let ra = cat_rank.get(a.category.as_str()).copied().unwrap_or(99);
                let rb = cat_rank.get(b.category.as_str()).copied().unwrap_or(99);
                let ta = a.wallclock_start.as_deref().unwrap_or(&a.start_hms);
                let tb = b.wallclock_start.as_deref().unwrap_or(&b.start_hms);
                ra.cmp(&rb).then_with(|| ta.cmp(tb))
            });
        }

        for cand in ordered {
            let raw_hdr = cand.chapter_header.clone().unwrap_or_else(|| {
                format!(
                    "{}: {}",
                    cand.category,
                    cand.title.as_deref().unwrap_or("Moment")
                )
            });
            let header = sanitize_comment(&raw_hdr);
            let reason = sanitize_comment(cand.reason.as_deref().unwrap_or(""));
            let rating = cand.rating.unwrap_or(3);
            let s_ln = cand.start_line.unwrap_or(0);
            let e_ln = cand.end_line.unwrap_or(0);
            let mut comment = format!("rating={rating}/5 [L{s_ln:04}-L{e_ln:04}]");
            if !reason.is_empty() {
                comment.push(' ');
                comment.push_str(&reason);
            }

            lines.push(format!("# {header}"));
            if spec_format == "wallclock"
                && let Some(ref ws) = cand.wallclock_spec
            {
                lines.push(format!("{ws}  # {comment}"));
                written += 1;
            } else if !cand.chunk_specs.is_empty() {
                for (idx, cs) in cand.chunk_specs.iter().enumerate() {
                    if idx == 0 {
                        lines.push(format!("{cs}  # {comment}"));
                    } else {
                        lines.push(cs.clone());
                    }
                    written += 1;
                }
            } else {
                lines.push(format!("{}-{}  # {comment}", cand.start_hms, cand.end_hms));
                written += 1;
            }
            lines.push(String::new());
        }

        if let Some(parent) = out_spec.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_spec, format!("{}\n", lines.join("\n").trim_end()))
            .with_context(|| format!("failed to write {}", out_spec.display()))?;
        return Ok(written);
    }

    let section_order = [
        ("comedy", "Comedy Candidates"),
        ("comedy_drama", "Comedy & Chaos"),
        ("drama", "Drama / Arguments"),
        ("heartfelt", "Heartfelt & Character"),
        ("story", "Storyline & Game Beats"),
    ];

    let emit_cand = |lines: &mut Vec<String>, written: &mut usize, cand: &CandidateItem| {
        let sig_str = cand.signal_types.join(",");
        let preview = sanitize_comment(&cand.preview);
        let mut comment = format!("score={:.2} [{sig_str}]", cand.score);
        if !preview.is_empty() {
            comment.push_str(&format!(r#" "{preview}""#));
        }

        if spec_format == "wallclock"
            && let Some(ref ws) = cand.wallclock_spec
        {
            lines.push(format!("{ws}  # {comment}"));
            *written += 1;
        } else if !cand.chunk_specs.is_empty() {
            for (idx, cs) in cand.chunk_specs.iter().enumerate() {
                if idx == 0 {
                    lines.push(format!("{cs}  # {comment}"));
                } else {
                    lines.push(format!("{cs}  # (cont.)"));
                }
                *written += 1;
            }
        } else {
            lines.push(format!("{}-{}  # {comment}", cand.start_hms, cand.end_hms));
            *written += 1;
        }
    };

    if group_by_category {
        let mut emitted_cats: HashSet<&str> = HashSet::new();
        for (cat_key, header) in section_order {
            emitted_cats.insert(cat_key);
            let cat_items: Vec<&CandidateItem> =
                candidates.iter().filter(|c| c.category == cat_key).collect();
            if cat_items.is_empty() {
                continue;
            }
            lines.push(format!("# {header}"));
            for item in cat_items {
                emit_cand(&mut lines, &mut written, item);
            }
            lines.push(String::new());
        }
        let other: Vec<&CandidateItem> = candidates
            .iter()
            .filter(|c| !emitted_cats.contains(c.category.as_str()))
            .collect();
        if !other.is_empty() {
            lines.push("# Other Candidates".to_string());
            for item in other {
                emit_cand(&mut lines, &mut written, item);
            }
            lines.push(String::new());
        }
    } else {
        lines.push("# Candidates (Chronological)".to_string());
        for item in candidates {
            emit_cand(&mut lines, &mut written, item);
        }
        lines.push(String::new());
    }

    if let Some(parent) = out_spec.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_spec, format!("{}\n", lines.join("\n").trim_end()))
        .with_context(|| format!("failed to write {}", out_spec.display()))?;
    Ok(written)
}