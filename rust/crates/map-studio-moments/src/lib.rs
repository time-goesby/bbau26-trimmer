use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use chrono::{Duration, Local, NaiveDate, NaiveDateTime};
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;

const GENERIC_FIELD_LABELS: &[&str] = &[
    "line",
    "lines",
    "line range",
    "range",
    "time",
    "times",
    "timestamp",
    "timestamps",
    "clip",
    "span",
];

fn batch_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\[L(\d+)\]\s+(\d{2}):(\d{2}):(\d{2})(?:\s+(.*))?$").unwrap())
}

fn tag_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(?:\[(?:LAUGH|BANTER|RMS|EP\d+)[^\]]*\]\s*)+").unwrap())
}

fn header_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:#{1,6})\s*(.+)$").unwrap())
}

fn bold_header_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:\d+[.)]\s+|[-*]\s+)?\*\*([^*]+?)\*\*\s*:?\s*$").unwrap())
}

fn line_range_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)`?\[?L(\d+)\]?`?\s*(?:[-–—]+|\bto\b)\s*`?\[?L(\d+)\]?`?(?:\s*\(\s*(\d{2}:\d{2}:\d{2})\s*[-–—]\s*(\d{2}:\d{2}:\d{2})\s*\))?",
        )
        .unwrap()
    })
}

fn time_range_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\(?\b(\d{2}:\d{2}:\d{2})\s*[-–—]\s*(\d{2}:\d{2}:\d{2})\b\)?").unwrap())
}

fn episode_scene_chunk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)_ep\d+_\d+\.mp4$").unwrap())
}

fn chunk_ts_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"chunk_(\d{8})_(\d{6})").unwrap())
}

fn title_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(?:[-*•]+|\d+[a-z]?[.)])\s*").unwrap())
}

fn srt_ts_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
            .unwrap()
    })
}

#[derive(Debug, Clone)]
pub struct ChunkSpan {
    pub name: String,
    pub path: Option<PathBuf>,
    pub start_dt: NaiveDateTime,
    pub end_dt: NaiveDateTime,
    pub duration_sec: f64,
}

#[derive(Debug, Clone)]
pub struct BatchLineInfo {
    pub line_id: usize,
    pub hms: String,
    pub text: String,
    pub chunk: Option<String>,
    pub chunk_start: Option<f64>,
    pub chunk_end: Option<f64>,
    pub wall_dt: Option<NaiveDateTime>,
    pub end_dt: Option<NaiveDateTime>,
    pub is_virtual: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMoment {
    pub order_idx: usize,
    pub header: String,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    pub start_hms: Option<String>,
    pub end_hms: Option<String>,
}

#[derive(Debug, Clone)]
pub struct MapConfig {
    pub pad_before: f64,
    pub pad_after: f64,
    pub neighbor_margin: f64,
    pub clamp_neighbors: bool,
    pub prefer_burned: bool,
    pub keep_input_order: bool,
}

impl Default for MapConfig {
    fn default() -> Self {
        Self {
            pad_before: 4.0,
            pad_after: 5.0,
            neighbor_margin: 0.15,
            clamp_neighbors: true,
            prefer_burned: false,
            keep_input_order: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedChunkWindow {
    pub raw_s: (usize, f64),
    pub raw_e: (usize, f64),
    pub pad_s: (usize, f64),
    pub pad_e: (usize, f64),
    pub did_clamp_s: bool,
    pub did_clamp_e: bool,
}

#[derive(Debug, Clone)]
pub struct MapSummary {
    pub chapters: usize,
    pub total_slices: usize,
    pub clamped_starts: usize,
    pub clamped_ends: usize,
}

pub fn td_secs(sec: f64) -> Duration {
    Duration::microseconds((sec * 1_000_000.0).round() as i64)
}

pub fn diff_secs(a: NaiveDateTime, b: NaiveDateTime) -> f64 {
    a.signed_duration_since(b).num_microseconds().unwrap_or(0) as f64 / 1_000_000.0
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn fmt_sec(val: f64) -> String {
    let s = format!("{val:.2}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn is_episode_scene_chunk(name: &str) -> bool {
    episode_scene_chunk_re().is_match(name)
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

pub fn hms_to_seconds(hms: &str) -> Option<i64> {
    let mut parts = hms.split(':');
    let h: i64 = parts.next()?.parse().ok()?;
    let m: i64 = parts.next()?.parse().ok()?;
    let s: i64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    if (0..24).contains(&h) && (0..60).contains(&m) && (0..60).contains(&s) {
        Some(h * 3600 + m * 60 + s)
    } else {
        None
    }
}

/// Reads exact duration directly from an MP4 file's `moov -> mvhd` atom in microseconds
/// without spawning an external `ffprobe` subprocess.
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
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read SRT {}", path.display()))?;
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
        let mut ts_idx = None;
        for (i, line) in lines.iter().enumerate() {
            if rx.is_match(line) {
                ts_idx = Some(i);
                break;
            }
        }
        let Some(ti) = ts_idx else {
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
        let text = lines[ti + 1..].join(" ");
        let squashed = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if end > start && !squashed.is_empty() {
            cues.push((start, end, squashed));
        }
    }

    Ok(cues)
}

pub fn build_chunk_timeline_with_probe(
    segments_dir: &Path,
    burned_dir: Option<&Path>,
    prefer_burned: bool,
    probe_fn: &dyn Fn(&Path) -> f64,
) -> Vec<ChunkSpan> {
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
            if !p.is_file() {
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

    let mut spans = Vec::with_capacity(by_name.len());
    for (name, path) in by_name {
        let Some(s_dt) = parse_chunk_start_dt(&path) else {
            continue;
        };
        let dur = probe_fn(&path);
        if dur <= 0.0 {
            continue;
        }
        spans.push(ChunkSpan {
            name,
            path: Some(path),
            start_dt: s_dt,
            end_dt: s_dt + td_secs(dur),
            duration_sec: dur,
        });
    }
    spans.sort_by(|a, b| a.start_dt.cmp(&b.start_dt).then_with(|| a.name.cmp(&b.name)));
    spans
}

pub fn build_chunk_timeline(
    segments_dir: &Path,
    burned_dir: Option<&Path>,
    prefer_burned: bool,
) -> Vec<ChunkSpan> {
    build_chunk_timeline_with_probe(segments_dir, burned_dir, prefer_burned, &|p| {
        probe_media_duration(p, 60.0)
    })
}

#[derive(Deserialize)]
struct RawIndexChunk {
    chunk: String,
    #[serde(default)]
    start_iso: Option<String>,
    #[serde(default)]
    end_iso: Option<String>,
    #[serde(default)]
    duration_sec: Option<f64>,
}

#[derive(Deserialize)]
struct RawIndexLine {
    #[serde(default)]
    line_id: Option<usize>,
    #[serde(default)]
    wall_time: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    chunk: Option<String>,
    #[serde(default)]
    chunk_start: Option<f64>,
    #[serde(default)]
    chunk_end: Option<f64>,
    #[serde(default)]
    wall_iso: Option<String>,
    #[serde(default)]
    end_iso: Option<String>,
    #[serde(default)]
    is_virtual: bool,
}

#[derive(Deserialize)]
struct RawLineIndex {
    #[serde(default)]
    chunks: Vec<RawIndexChunk>,
    #[serde(default)]
    lines: HashMap<String, RawIndexLine>,
}

/// Loads exact line & chunk mappings produced by `find_comedy_candidates.py` in playback order.
pub fn load_line_index_json(
    index_path: &Path,
) -> Result<(HashMap<usize, BatchLineInfo>, Vec<ChunkSpan>)> {
    let raw_text = fs::read_to_string(index_path)
        .with_context(|| format!("failed to read line index {}", index_path.display()))?;
    let raw: RawLineIndex = serde_json::from_str(&raw_text)
        .with_context(|| format!("failed to parse line index {}", index_path.display()))?;

    let mut chunks = Vec::with_capacity(raw.chunks.len());
    for rec in raw.chunks {
        let Some(s_dt) = rec.start_iso.as_deref().and_then(parse_iso_dt) else {
            continue;
        };
        let dur = rec.duration_sec.unwrap_or(0.0);
        if dur <= 0.0 {
            continue;
        }
        let e_dt = rec
            .end_iso
            .as_deref()
            .and_then(parse_iso_dt)
            .unwrap_or_else(|| s_dt + td_secs(dur));
        chunks.push(ChunkSpan {
            name: rec.chunk,
            path: None,
            start_dt: s_dt,
            end_dt: e_dt,
            duration_sec: dur,
        });
    }

    let mut lines = HashMap::with_capacity(raw.lines.len());
    for (k, ent) in raw.lines {
        let Ok(lid) = ent.line_id.map(Ok).unwrap_or_else(|| k.parse::<usize>()) else {
            continue;
        };
        let w_dt = ent.wall_iso.as_deref().and_then(parse_iso_dt);
        let mut e_dt = ent.end_iso.as_deref().and_then(parse_iso_dt);
        if w_dt.is_some() && e_dt.is_none() {
            e_dt = w_dt.map(|dt| dt + td_secs(3.0));
        }
        lines.insert(
            lid,
            BatchLineInfo {
                line_id: lid,
                hms: ent.wall_time.unwrap_or_else(|| "00:00:00".to_string()),
                text: ent.text.unwrap_or_default(),
                chunk: ent.chunk,
                chunk_start: ent.chunk_start,
                chunk_end: ent.chunk_end,
                wall_dt: w_dt,
                end_dt: e_dt,
                is_virtual: ent.is_virtual,
            },
        );
    }

    Ok((lines, chunks))
}

pub fn resolve_wall_dt_from_hms(
    hms: &str,
    chunks: &[ChunkSpan],
    prev_dt: Option<NaiveDateTime>,
) -> Option<NaiveDateTime> {
    if chunks.is_empty() {
        return None;
    }
    let sec_of_day = hms_to_seconds(hms)?;
    let base_dates: BTreeSet<NaiveDate> = chunks.iter().map(|c| c.start_dt.date()).collect();
    let mut candidates: Vec<NaiveDateTime> = base_dates
        .iter()
        .filter_map(|&d| d.and_hms_opt(0, 0, 0).map(|dt| dt + Duration::seconds(sec_of_day)))
        .collect();
    if let Some(&last_date) = base_dates.iter().next_back()
        && let Some(next_day) = last_date.succ_opt()
        && let Some(dt) = next_day.and_hms_opt(0, 0, 0)
    {
        candidates.push(dt + Duration::seconds(sec_of_day));
    }

    let chunk_distance = |dt: NaiveDateTime| -> f64 {
        let mut best = f64::INFINITY;
        for c in chunks {
            if dt >= c.start_dt && dt <= c.end_dt {
                return 0.0;
            }
            let d = diff_secs(dt, c.start_dt)
                .abs()
                .min(diff_secs(dt, c.end_dt).abs());
            if d < best {
                best = d;
            }
        }
        best
    };

    candidates.sort_by(|&a, &b| {
        let da = chunk_distance(a);
        let db = chunk_distance(b);
        let oa = if prev_dt.is_none_or(|p| a >= p - td_secs(5.0)) {
            0u8
        } else {
            1u8
        };
        let ob = if prev_dt.is_none_or(|p| b >= p - td_secs(5.0)) {
            0u8
        } else {
            1u8
        };
        da.total_cmp(&db).then_with(|| oa.cmp(&ob))
    });

    candidates.into_iter().next()
}

/// Legacy fallback when `<dump-dir>/line_index.json` does not exist.
pub fn load_batch_lines_fallback(
    dump_dir: &Path,
    chunks: &[ChunkSpan],
) -> HashMap<usize, BatchLineInfo> {
    let mut lines: HashMap<usize, BatchLineInfo> = HashMap::new();
    if !dump_dir.exists() {
        return lines;
    }

    let Ok(rd) = fs::read_dir(dump_dir) else {
        return lines;
    };
    let mut batch_files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txt"))
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with("00_system_prompt"))
        })
        .collect();
    batch_files.sort();

    let mut prev_dt: Option<NaiveDateTime> = None;
    let rx_line = batch_line_re();
    let rx_tag = tag_prefix_re();

    for bf in batch_files {
        let Ok(bytes) = fs::read(&bf) else {
            continue;
        };
        let content = String::from_utf8_lossy(&bytes);
        for raw in content.lines() {
            let Some(caps) = rx_line.captures(raw.trim()) else {
                continue;
            };
            let Ok(lid) = caps[1].parse::<usize>() else {
                continue;
            };
            let hms = format!("{}:{}:{}", &caps[2], &caps[3], &caps[4]);
            let rest = caps.get(5).map_or("", |m| m.as_str()).trim();
            let clean_txt = rx_tag.replace(rest, "").trim().to_string();
            let w_dt = resolve_wall_dt_from_hms(&hms, chunks, prev_dt);
            if w_dt.is_some() {
                prev_dt = w_dt;
            }
            let is_virtual = clean_txt == "(non-speech audio reaction)";
            lines.insert(
                lid,
                BatchLineInfo {
                    line_id: lid,
                    hms,
                    text: clean_txt,
                    chunk: None,
                    chunk_start: None,
                    chunk_end: None,
                    wall_dt: w_dt,
                    end_dt: None,
                    is_virtual,
                },
            );
        }
    }

    let mut srt_cache: HashMap<String, Vec<(NaiveDateTime, NaiveDateTime, String)>> =
        HashMap::new();
    for info in lines.values_mut() {
        let Some(w_dt) = info.wall_dt else {
            continue;
        };
        let mut matched_chunk = false;
        for c in chunks {
            let Some(ref c_path) = c.path else {
                continue;
            };
            if w_dt >= c.start_dt && w_dt <= c.end_dt {
                matched_chunk = true;
                let cached = srt_cache.entry(c.name.clone()).or_insert_with(|| {
                    let srt_p = c_path.with_extension("srt");
                    let cues = if srt_p.exists() {
                        parse_srt_file(&srt_p).unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    cues.into_iter()
                        .map(|(s, e, t)| (c.start_dt + td_secs(s), c.start_dt + td_secs(e), t))
                        .collect()
                });
                let mut best_end: Option<NaiveDateTime> = None;
                for (cs, ce, ct) in cached.iter() {
                    if diff_secs(*cs, w_dt).abs() <= 1.5 {
                        if info.text.is_empty()
                            || info.text == *ct
                            || ct.contains(&info.text)
                            || info.text.contains(ct)
                        {
                            best_end = Some(*ce);
                            break;
                        }
                        if best_end.is_none() {
                            best_end = Some(*ce);
                        }
                    }
                }
                info.end_dt = Some(best_end.unwrap_or_else(|| w_dt + td_secs(3.0)));
                break;
            }
        }
        if !matched_chunk {
            info.end_dt = Some(w_dt + td_secs(3.0));
        }
    }

    lines
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Pure-Rust equivalent of Python's `re.sub(r"(?<!\w)\*([^*\n]+?)\*(?!\w)", r"\1", s)`.
fn strip_single_asterisk_italics(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;

    while i < chars.len() {
        if chars[i] == '*' {
            let prev_word = i > 0 && is_word_char(chars[i - 1]);
            if !prev_word {
                let mut j = i + 1;
                while j < chars.len() && chars[j] != '*' && chars[j] != '\n' {
                    j += 1;
                }
                if j > i + 1 && j < chars.len() && chars[j] == '*' {
                    let next_word = j + 1 < chars.len() && is_word_char(chars[j + 1]);
                    if !next_word {
                        for &c in &chars[i + 1..j] {
                            out.push(c);
                        }
                        i = j + 1;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    out
}

fn clean_inline_title(raw_title: &str) -> String {
    let t = raw_title.trim();
    let t = title_prefix_re().replace(t, "");
    let t = t.replace("**", "");
    let t = strip_single_asterisk_italics(&t);
    t.trim_matches(|c| matches!(c, ' ' | '\t' | '-' | '–' | '—' | ':' | '|' | '*'))
        .trim()
        .to_string()
}

fn json_usize(v: &Value) -> Option<usize> {
    if let Some(u) = v.as_u64() {
        return usize::try_from(u).ok();
    }
    if let Some(s) = v.as_str() {
        return s.trim().parse::<usize>().ok();
    }
    None
}

fn try_parse_json_moments(text: &str) -> Option<Vec<ParsedMoment>> {
    let mut stripped = text.trim();
    if let Some(after_fence) = stripped.strip_prefix("```") {
        let rest = after_fence
            .strip_prefix("json")
            .or_else(|| after_fence.strip_prefix("JSON"))
            .unwrap_or(after_fence);
        stripped = rest.trim_start();
        if let Some(before_end) = stripped.strip_suffix("```") {
            stripped = before_end.trim_end();
        }
    }
    if !(stripped.starts_with('{') || stripped.starts_with('[')) {
        return None;
    }
    let data: Value = serde_json::from_str(stripped).ok()?;
    let items = match &data {
        Value::Object(map) => map.get("scenes")?.as_array()?,
        Value::Array(arr) => arr,
        _ => return None,
    };

    let mut moments = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(s_id) = obj.get("start_line").and_then(json_usize) else {
            continue;
        };
        let Some(e_id) = obj.get("end_line").and_then(json_usize) else {
            continue;
        };
        let cat = obj
            .get("category")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        let title_raw = obj
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Highlight Moment");
        let header = if !cat.is_empty()
            && !title_raw
                .to_lowercase()
                .starts_with(&format!("{}:", cat.to_lowercase()))
        {
            format!("{cat}: {title_raw}")
        } else {
            title_raw.to_string()
        };
        moments.push(ParsedMoment {
            order_idx: moments.len(),
            header,
            start_line: Some(s_id),
            end_line: Some(e_id),
            start_hms: None,
            end_hms: None,
        });
    }

    (!moments.is_empty()).then_some(moments)
}

pub fn parse_studio_output(text: &str) -> Vec<ParsedMoment> {
    if let Some(json_moments) = try_parse_json_moments(text) {
        return json_moments;
    }

    let mut moments = Vec::new();
    let mut cur_header = "Highlight Moment".to_string();

    let rx_line = line_range_re();
    let rx_hdr = header_re();
    let rx_time = time_range_re();
    let rx_bold = bold_header_re();

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(caps) = rx_line.captures(line) {
            let full = caps.get(0).unwrap();
            let before = clean_inline_title(&line[..full.start()]);
            let header = if before.chars().count() >= 3
                && !GENERIC_FIELD_LABELS.contains(&before.to_lowercase().as_str())
            {
                before
            } else {
                cur_header.clone()
            };
            if let (Ok(sl), Ok(el)) = (caps[1].parse::<usize>(), caps[2].parse::<usize>()) {
                moments.push(ParsedMoment {
                    order_idx: moments.len(),
                    header,
                    start_line: Some(sl),
                    end_line: Some(el),
                    start_hms: caps.get(3).map(|m| m.as_str().to_string()),
                    end_hms: caps.get(4).map(|m| m.as_str().to_string()),
                });
            }
            continue;
        }

        if let Some(caps) = rx_hdr.captures(line) {
            let cleaned = clean_inline_title(&caps[1]);
            if !cleaned.is_empty() {
                cur_header = cleaned;
            }
            continue;
        }

        if let Some(caps) = rx_time.captures(line) {
            let full = caps.get(0).unwrap();
            let before = clean_inline_title(&line[..full.start()]);
            let header = if before.chars().count() >= 3
                && !GENERIC_FIELD_LABELS.contains(&before.to_lowercase().as_str())
            {
                before
            } else {
                cur_header.clone()
            };
            moments.push(ParsedMoment {
                order_idx: moments.len(),
                header,
                start_line: None,
                end_line: None,
                start_hms: Some(caps[1].to_string()),
                end_hms: Some(caps[2].to_string()),
            });
            continue;
        }

        if let Some(caps) = rx_bold.captures(line) {
            let cleaned = clean_inline_title(&caps[1]);
            if cleaned.chars().count() >= 3 {
                cur_header = cleaned;
            }
        }
    }

    moments
}

/// Clamps padded wall-clock lead-in/tail boundaries so they stop cleanly before the nearest
/// unselected speech line without ever clipping `[s_dt, e_dt]`.
pub fn clamp_pad_to_neighbor_lines(
    line_ids: (usize, usize),
    raw_dts: (NaiveDateTime, NaiveDateTime),
    padded_dts: (NaiveDateTime, NaiveDateTime),
    real_lines: &[&BatchLineInfo],
    real_line_ids: &[usize],
    margin_sec: f64,
) -> (NaiveDateTime, NaiveDateTime, bool, bool) {
    let (s_id, e_id) = line_ids;
    let (s_dt, e_dt) = raw_dts;
    let (mut clamped_s, mut clamped_e) = padded_dts;
    let mut did_clamp_s = false;
    let mut did_clamp_e = false;
    let margin = margin_sec.max(0.0);

    if let Some(prev_idx) = real_line_ids.partition_point(|&id| id < s_id).checked_sub(1) {
        let prev_ln = real_lines[prev_idx];
        if let Some(prev_end) = prev_ln.end_dt.or(prev_ln.wall_dt) {
            let gap = diff_secs(s_dt, prev_end);
            let lower_bound = if gap <= 0.0 {
                s_dt
            } else {
                prev_end + td_secs(margin.min(gap * 0.5))
            };
            if lower_bound > clamped_s {
                clamped_s = lower_bound;
                did_clamp_s = true;
            }
        }
    }

    let next_idx = real_line_ids.partition_point(|&id| id <= e_id);
    if next_idx < real_lines.len() {
        let next_ln = real_lines[next_idx];
        if let Some(next_start) = next_ln.wall_dt {
            let gap = diff_secs(next_start, e_dt);
            let upper_bound = if gap <= 0.0 {
                e_dt
            } else {
                next_start - td_secs(margin.min(gap * 0.5))
            };
            if upper_bound < clamped_e {
                clamped_e = upper_bound;
                did_clamp_e = true;
            }
        }
    }

    (clamped_s, clamped_e, did_clamp_s, did_clamp_e)
}

/// Resolves `[Lstart]-[Lend]` directly via `(chunk_idx, sec_in_chunk)` so overlapping wall-clock
/// timestamps on inserted `_epNN_XX.mp4` episode scenes never pull in duplicate or neighboring chunks.
pub fn resolve_line_pick_to_chunk_window<'a>(
    mut s_info: &'a BatchLineInfo,
    mut e_info: &'a BatchLineInfo,
    chunks: &[ChunkSpan],
    chunk_order: &HashMap<String, usize>,
    real_lines: &[&BatchLineInfo],
    real_line_ids: &[usize],
    cfg: &MapConfig,
) -> Option<ResolvedChunkWindow> {
    let mut idx_s = *chunk_order.get(s_info.chunk.as_deref()?)?;
    let mut idx_e = *chunk_order.get(e_info.chunk.as_deref()?)?;
    let mut raw_s_t = s_info.chunk_start.unwrap_or(0.0);
    let mut raw_e_t = e_info.chunk_end.unwrap_or(raw_s_t + 3.0);

    if idx_s > idx_e || (idx_s == idx_e && raw_s_t > raw_e_t) {
        std::mem::swap(&mut s_info, &mut e_info);
        std::mem::swap(&mut idx_s, &mut idx_e);
        raw_s_t = s_info.chunk_start.unwrap_or(0.0);
        raw_e_t = e_info.chunk_end.unwrap_or(raw_s_t + 3.0);
    }

    let cur_s_dur = chunks[idx_s].duration_sec;
    let cur_e_dur = chunks[idx_e].duration_sec;
    raw_s_t = raw_s_t.clamp(0.0, cur_s_dur);
    raw_e_t = raw_e_t.clamp(0.0, cur_e_dur);
    if idx_s == idx_e && raw_e_t <= raw_s_t {
        raw_e_t = (raw_s_t + 2.0).min(cur_e_dur);
    }

    let margin = cfg.neighbor_margin.max(0.0);
    let prev_ln = real_line_ids
        .partition_point(|&id| id < s_info.line_id)
        .checked_sub(1)
        .map(|i| real_lines[i]);
    let next_idx = real_line_ids.partition_point(|&id| id <= e_info.line_id);
    let next_ln = (next_idx < real_lines.len()).then(|| real_lines[next_idx]);

    // Lead-in pad (never spills across _epNN_XX episode-scene boundaries or non-contiguous gaps)
    let mut start_idx = idx_s;
    let mut padded_s = raw_s_t - cfg.pad_before.max(0.0);
    let mut did_clamp_s = false;
    if cfg.clamp_neighbors
        && let Some(prev) = prev_ln
        && prev.chunk == s_info.chunk
        && let Some(prev_end) = prev.chunk_end
    {
        let gap = raw_s_t - prev_end;
        let lower = if gap <= 0.0 {
            raw_s_t
        } else {
            prev_end + margin.min(gap * 0.5)
        };
        if lower > padded_s {
            padded_s = lower;
            did_clamp_s = true;
        }
    }

    if padded_s < 0.0 {
        let rem = -padded_s;
        let can_spill_prev = idx_s > 0
            && !is_episode_scene_chunk(&chunks[idx_s].name)
            && !is_episode_scene_chunk(&chunks[idx_s - 1].name)
            && diff_secs(chunks[idx_s].start_dt, chunks[idx_s - 1].end_dt).abs() <= 5.0;
        if can_spill_prev {
            let prev_ch = &chunks[idx_s - 1];
            let mut cand_s = (prev_ch.duration_sec - rem).max(0.0);
            if cfg.clamp_neighbors
                && let Some(prev) = prev_ln
                && prev.chunk.as_deref() == Some(prev_ch.name.as_str())
                && let Some(prev_end) = prev.chunk_end
            {
                let gap = (prev_ch.duration_sec - prev_end).max(0.0) + raw_s_t;
                let lower = if gap <= 0.0 {
                    prev_ch.duration_sec
                } else {
                    (prev_end + margin.min(gap * 0.5)).min(prev_ch.duration_sec)
                };
                if lower > cand_s {
                    cand_s = lower;
                    did_clamp_s = true;
                }
            }
            if (prev_ch.duration_sec - cand_s) >= 0.5 {
                start_idx = idx_s - 1;
                padded_s = cand_s;
            } else {
                padded_s = 0.0;
            }
        } else {
            padded_s = 0.0;
        }
    }

    // Tail pad (never spills across _epNN_XX episode-scene boundaries or non-contiguous gaps)
    let mut end_idx = idx_e;
    let mut padded_e = raw_e_t + cfg.pad_after.max(0.0);
    let mut did_clamp_e = false;
    if cfg.clamp_neighbors
        && let Some(next) = next_ln
        && next.chunk == e_info.chunk
        && let Some(next_start) = next.chunk_start
    {
        let gap = next_start - raw_e_t;
        let upper = if gap <= 0.0 {
            raw_e_t
        } else {
            next_start - margin.min(gap * 0.5)
        };
        if upper < padded_e {
            padded_e = upper;
            did_clamp_e = true;
        }
    }

    if padded_e > cur_e_dur {
        let rem = padded_e - cur_e_dur;
        let can_spill_next = idx_e + 1 < chunks.len()
            && !is_episode_scene_chunk(&chunks[idx_e].name)
            && !is_episode_scene_chunk(&chunks[idx_e + 1].name)
            && diff_secs(chunks[idx_e + 1].start_dt, chunks[idx_e].end_dt).abs() <= 5.0;
        if can_spill_next {
            let next_ch = &chunks[idx_e + 1];
            let mut cand_e = rem.min(next_ch.duration_sec);
            if cfg.clamp_neighbors
                && let Some(next) = next_ln
                && next.chunk.as_deref() == Some(next_ch.name.as_str())
                && let Some(next_start) = next.chunk_start
            {
                let gap = (cur_e_dur - raw_e_t).max(0.0) + next_start;
                let upper = if gap <= 0.0 {
                    0.0
                } else {
                    (next_start - margin.min(gap * 0.5)).max(0.0)
                };
                if upper < cand_e {
                    cand_e = upper;
                    did_clamp_e = true;
                }
            }
            if cand_e >= 0.5 {
                end_idx = idx_e + 1;
                padded_e = cand_e;
            } else {
                padded_e = cur_e_dur;
            }
        } else {
            padded_e = cur_e_dur;
        }
    }

    Some(ResolvedChunkWindow {
        raw_s: (idx_s, raw_s_t),
        raw_e: (idx_e, raw_e_t),
        pad_s: (start_idx, padded_s),
        pad_e: (end_idx, padded_e),
        did_clamp_s,
        did_clamp_e,
    })
}

fn window_to_chunk_slices(
    pad_s: (usize, f64),
    pad_e: (usize, f64),
    chunks: &[ChunkSpan],
) -> Vec<(usize, f64, f64)> {
    let (s_idx, s_sec) = pad_s;
    let (e_idx, e_sec) = pad_e;
    if s_idx > e_idx {
        return Vec::new();
    }
    if s_idx == e_idx {
        let a = s_sec.max(0.0);
        let b = e_sec.min(chunks[s_idx].duration_sec);
        return if b > a { vec![(s_idx, a, b)] } else { Vec::new() };
    }

    let mut out = Vec::with_capacity(e_idx - s_idx + 1);
    let first_a = s_sec.max(0.0);
    let first_b = chunks[s_idx].duration_sec;
    if first_b > first_a {
        out.push((s_idx, first_a, first_b));
    }
    for (k, ch) in chunks.iter().enumerate().take(e_idx).skip(s_idx + 1) {
        if ch.duration_sec > 0.0 {
            out.push((k, 0.0, ch.duration_sec));
        }
    }
    let last_b = e_sec.min(chunks[e_idx].duration_sec);
    if last_b > 0.0 {
        out.push((e_idx, 0.0, last_b));
    }
    out
}

fn map_wall_interval_to_positions(
    start_dt: NaiveDateTime,
    mut end_dt: NaiveDateTime,
    chunks: &[ChunkSpan],
    min_overlap_sec: f64,
) -> Option<((usize, f64), (usize, f64))> {
    if end_dt <= start_dt {
        end_dt = start_dt + td_secs(2.0);
    }

    let mut hits: Vec<(usize, f64, f64)> = Vec::new();
    for (idx, c) in chunks.iter().enumerate() {
        let ov_s = start_dt.max(c.start_dt);
        let ov_e = end_dt.min(c.end_dt);
        if diff_secs(ov_e, ov_s) < min_overlap_sec {
            continue;
        }
        let rel_s = diff_secs(ov_s, c.start_dt).max(0.0);
        let rel_e = diff_secs(ov_e, c.start_dt).min(c.duration_sec);
        if rel_e > rel_s {
            hits.push((idx, rel_s, rel_e));
        }
    }

    let first = hits.first()?;
    let last = hits.last()?;
    Some(((first.0, first.1), (last.0, last.2)))
}

pub fn map_interval_to_chunk_slices(
    start_dt: NaiveDateTime,
    mut end_dt: NaiveDateTime,
    chunks: &[ChunkSpan],
    min_overlap_sec: f64,
) -> Vec<String> {
    if end_dt <= start_dt {
        end_dt = start_dt + td_secs(2.0);
    }

    let mut slices = Vec::new();
    for c in chunks {
        let ov_s = start_dt.max(c.start_dt);
        let ov_e = end_dt.min(c.end_dt);
        if diff_secs(ov_e, ov_s) < min_overlap_sec {
            continue;
        }
        let rel_s = round2(diff_secs(ov_s, c.start_dt).max(0.0));
        let rel_e = round2(diff_secs(ov_e, c.start_dt).min(c.duration_sec));
        if rel_e > rel_s {
            slices.push(format!("{}:{}-{}", c.name, fmt_sec(rel_s), fmt_sec(rel_e)));
        }
    }
    slices
}

type ChunkSlice = (String, f64, f64);

struct MappedWindow {
    raw_s: (usize, f64),
    raw_e: (usize, f64),
    pad_s: (usize, f64),
    pad_e: (usize, f64),
    header: String,
}

pub struct MapRequest<'a> {
    pub studio_file: &'a Path,
    pub dump_dir: &'a Path,
    pub line_index: Option<&'a Path>,
    pub segments_dir: &'a Path,
    pub burned_dir: Option<&'a Path>,
    pub out_path: &'a Path,
    pub cfg: &'a MapConfig,
}

pub fn map_studio_moments_with_probe(
    req: &MapRequest<'_>,
    probe_fn: &dyn Fn(&Path) -> f64,
) -> Result<MapSummary> {
    if !req.studio_file.exists() {
        bail!("File not found: {}", req.studio_file.display());
    }

    let default_index = req.dump_dir.join("line_index.json");
    let index_path = req.line_index.unwrap_or(&default_index);

    let mut batch_lines: HashMap<usize, BatchLineInfo> = HashMap::new();
    let mut index_chunks: Vec<ChunkSpan> = Vec::new();
    if index_path.exists() {
        let (loaded_lines, loaded_chunks) = load_line_index_json(index_path)?;
        println!(
            "[Index] Loaded {} line(s) from {}",
            loaded_lines.len(),
            index_path.display()
        );
        batch_lines = loaded_lines;
        index_chunks = loaded_chunks;
    }

    let disk_chunks = build_chunk_timeline_with_probe(
        req.segments_dir,
        req.burned_dir,
        req.cfg.prefer_burned,
        probe_fn,
    );

    let chunks: Vec<ChunkSpan> = if !index_chunks.is_empty() {
        // Preserve line_index.json playback order while refreshing exact durations from disk
        let disk_map: HashMap<&str, &ChunkSpan> = disk_chunks
            .iter()
            .map(|c| (c.name.as_str(), c))
            .collect();
        index_chunks
            .into_iter()
            .map(|ic| {
                if let Some(&dc) = disk_map.get(ic.name.as_str())
                    && dc.duration_sec > 0.0
                {
                    ChunkSpan {
                        name: ic.name,
                        path: dc.path.clone(),
                        start_dt: ic.start_dt,
                        end_dt: ic.start_dt + td_secs(dc.duration_sec),
                        duration_sec: dc.duration_sec,
                    }
                } else {
                    ic
                }
            })
            .collect()
    } else {
        disk_chunks
    };

    if chunks.is_empty() {
        bail!(
            "No chunks found in {} or line_index.json.",
            req.segments_dir.display()
        );
    }

    if batch_lines.is_empty() {
        batch_lines = load_batch_lines_fallback(req.dump_dir, &chunks);
    }

    let chunk_order: HashMap<String, usize> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.clone(), i))
        .collect();
    let mut chunk_offsets: Vec<f64> = Vec::with_capacity(chunks.len());
    let mut acc_dur = 0.0_f64;
    for c in &chunks {
        chunk_offsets.push(acc_dur);
        acc_dur += c.duration_sec;
    }
    let total_timeline_sec = acc_dur;

    let pos_to_abs = |pos: (usize, f64)| -> f64 { chunk_offsets[pos.0] + pos.1 };
    let abs_to_pos = |abs_t: f64, prefer_end: bool| -> (usize, f64) {
        let t = abs_t.clamp(0.0, total_timeline_sec);
        if prefer_end {
            let idx = chunk_offsets.partition_point(|&off| off < t);
            if idx == 0 {
                return (0, 0.0);
            }
            let ci = idx - 1;
            return (
                ci,
                (t - chunk_offsets[ci]).clamp(0.0, chunks[ci].duration_sec),
            );
        }
        let idx = chunk_offsets.partition_point(|&off| off <= t);
        let ci = idx.saturating_sub(1).min(chunks.len() - 1);
        (
            ci,
            (t - chunk_offsets[ci]).clamp(0.0, chunks[ci].duration_sec),
        )
    };

    let mut real_lines: Vec<&BatchLineInfo> = batch_lines
        .values()
        .filter(|ln| !ln.is_virtual && (ln.wall_dt.is_some() || ln.chunk.is_some()))
        .collect();
    real_lines.sort_by_key(|ln| ln.line_id);
    let real_line_ids: Vec<usize> = real_lines.iter().map(|ln| ln.line_id).collect();

    let studio_bytes = fs::read(req.studio_file)
        .with_context(|| format!("failed to read {}", req.studio_file.display()))?;
    let studio_text = String::from_utf8_lossy(&studio_bytes);
    let moments = parse_studio_output(&studio_text);
    if moments.is_empty() {
        bail!("No [L####]-[L####], JSON scenes, or HH:MM:SS - HH:MM:SS ranges found in input.");
    }

    // Step 1: Resolve every pick onto (chunk_idx, sec_in_chunk) windows with neighbor clamping
    let mut windows: Vec<MappedWindow> = Vec::new();
    let mut prev_dt: Option<NaiveDateTime> = None;
    let mut clamped_starts = 0usize;
    let mut clamped_ends = 0usize;

    let nearest_line = |target: usize| -> Option<&BatchLineInfo> {
        batch_lines.get(&target).or_else(|| {
            batch_lines
                .values()
                .min_by_key(|x| x.line_id.abs_diff(target))
        })
    };

    for m in moments {
        let mut s_info: Option<&BatchLineInfo> = None;
        let mut e_info: Option<&BatchLineInfo> = None;

        if let (Some(sl), Some(el)) = (m.start_line, m.end_line)
            && !batch_lines.is_empty()
        {
            let (s_id, e_id) = if sl <= el { (sl, el) } else { (el, sl) };
            s_info = nearest_line(s_id);
            e_info = nearest_line(e_id);

            if let (Some(si), Some(ei)) = (s_info, e_info)
                && si.chunk.as_deref().is_some_and(|c| chunk_order.contains_key(c))
                && ei.chunk.as_deref().is_some_and(|c| chunk_order.contains_key(c))
                && si.chunk_start.is_some()
                && ei.chunk_start.is_some()
                && let Some(rw) = resolve_line_pick_to_chunk_window(
                    si,
                    ei,
                    &chunks,
                    &chunk_order,
                    &real_lines,
                    &real_line_ids,
                    req.cfg,
                )
            {
                if rw.did_clamp_s {
                    clamped_starts += 1;
                }
                if rw.did_clamp_e {
                    clamped_ends += 1;
                }
                if let Some(dt) = ei.end_dt.or(ei.wall_dt) {
                    prev_dt = Some(dt);
                }
                windows.push(MappedWindow {
                    raw_s: rw.raw_s,
                    raw_e: rw.raw_e,
                    pad_s: rw.pad_s,
                    pad_e: rw.pad_e,
                    header: m.header,
                });
                continue;
            }
        }

        // Fallback path for HH:MM:SS picks or legacy dump/*.txt without line_index.json
        let mut s_dt: Option<NaiveDateTime> = None;
        let mut e_dt: Option<NaiveDateTime> = None;
        let mut resolved_ids: Option<(usize, usize)> = None;

        if let (Some(si), Some(ei)) = (s_info, e_info) {
            s_dt = si.wall_dt;
            e_dt = ei.end_dt.or(ei.wall_dt);
            resolved_ids = Some((si.line_id, ei.line_id));
        }

        if (s_dt.is_none() || e_dt.is_none())
            && let (Some(sh), Some(eh)) = (m.start_hms.as_deref(), m.end_hms.as_deref())
        {
            s_dt = resolve_wall_dt_from_hms(sh, &chunks, prev_dt);
            e_dt = resolve_wall_dt_from_hms(eh, &chunks, s_dt);
        }

        let (Some(s_dt), Some(mut e_dt)) = (s_dt, e_dt) else {
            println!("[Warning] Could not resolve timestamps for: {}", m.header);
            continue;
        };

        if e_dt < s_dt {
            e_dt += Duration::days(1);
        }
        prev_dt = Some(e_dt);

        let mut padded_s_dt = s_dt - td_secs(req.cfg.pad_before);
        let mut padded_e_dt = e_dt + td_secs(req.cfg.pad_after);

        if req.cfg.clamp_neighbors
            && let Some((rs_id, re_id)) = resolved_ids
            && !real_lines.is_empty()
        {
            let (cs, ce, did_s, did_e) = clamp_pad_to_neighbor_lines(
                (rs_id, re_id),
                (s_dt, e_dt),
                (padded_s_dt, padded_e_dt),
                &real_lines,
                &real_line_ids,
                req.cfg.neighbor_margin,
            );
            padded_s_dt = cs;
            padded_e_dt = ce;
            if did_s {
                clamped_starts += 1;
            }
            if did_e {
                clamped_ends += 1;
            }
        }

        let Some(pad_pos) =
            map_wall_interval_to_positions(padded_s_dt, padded_e_dt, &chunks, 1.5)
                .or_else(|| map_wall_interval_to_positions(padded_s_dt, padded_e_dt, &chunks, 0.25))
        else {
            println!(
                "[Warning] No overlapping chunks found for: {} ({padded_s_dt} - {padded_e_dt})",
                m.header
            );
            continue;
        };

        let raw_pos =
            map_wall_interval_to_positions(s_dt, e_dt, &chunks, 0.05).unwrap_or(pad_pos);
        windows.push(MappedWindow {
            raw_s: raw_pos.0,
            raw_e: raw_pos.1,
            pad_s: pad_pos.0,
            pad_e: pad_pos.1,
            header: m.header,
        });
    }

    if req.cfg.clamp_neighbors && (clamped_starts > 0 || clamped_ends > 0) {
        println!(
            "[Clamp] Clamped {clamped_starts} lead-in and {clamped_ends} tail pad(s) \
             to adjacent unselected lines (margin={:.2}s).",
            req.cfg.neighbor_margin
        );
    }

    if !req.cfg.keep_input_order {
        windows.sort_by(|a, b| {
            a.raw_s
                .0
                .cmp(&b.raw_s.0)
                .then_with(|| a.raw_s.1.total_cmp(&b.raw_s.1))
        });
    }

    // Step 2: Split overlapping padded boundaries between adjacent forward-ordered moments
    for i in 0..windows.len().saturating_sub(1) {
        let (left, right) = windows.split_at_mut(i + 1);
        let w1 = &mut left[i];
        let w2 = &mut right[0];
        if w2.raw_s.0 < w1.raw_s.0 || (w2.raw_s.0 == w1.raw_s.0 && w2.raw_s.1 < w1.raw_s.1) {
            continue;
        }
        let pad_s1_abs = pos_to_abs(w1.pad_s);
        let pad_e1_abs = pos_to_abs(w1.pad_e);
        let pad_s2_abs = pos_to_abs(w2.pad_s);
        let pad_e2_abs = pos_to_abs(w2.pad_e);
        if pad_s2_abs < pad_e1_abs {
            let raw_e1_abs = pos_to_abs(w1.raw_e);
            let raw_s2_abs = pos_to_abs(w2.raw_s);
            let mid_abs = if raw_e1_abs <= raw_s2_abs {
                (raw_e1_abs + raw_s2_abs) / 2.0
            } else {
                ((pad_s2_abs + pad_e1_abs) / 2.0)
                    .min(pad_e2_abs - 1.0)
                    .max(pad_s1_abs + 1.0)
            };
            w1.pad_e = abs_to_pos(mid_abs, true);
            w2.pad_s = abs_to_pos(mid_abs, false);
        }
    }

    // Step 3: Emit chunk slices, enforce monotonic playback when sorted, merge consecutive identical headers
    let mut grouped: Vec<(String, Vec<ChunkSlice>)> = Vec::new();
    let mut last_chunk_idx: Option<usize> = None;
    let mut last_end_sec = 0.0_f64;

    for w in windows {
        let raw_slices = window_to_chunk_slices(w.pad_s, w.pad_e, &chunks);
        if raw_slices.is_empty() {
            println!("[Warning] No valid chunk slices for: {}", w.header);
            continue;
        }

        let mut parsed_slices: Vec<ChunkSlice> = Vec::new();
        for (c_idx, mut s_sec, e_sec) in raw_slices {
            if !req.cfg.keep_input_order
                && let Some(prev_ci) = last_chunk_idx
            {
                if c_idx < prev_ci {
                    continue;
                }
                if c_idx == prev_ci && s_sec < last_end_sec {
                    s_sec = last_end_sec;
                }
            }
            let s_r = round2(s_sec);
            let e_r = round2(e_sec);
            if (e_r - s_r) < 0.5 {
                continue;
            }
            parsed_slices.push((chunks[c_idx].name.clone(), s_r, e_r));
            if !req.cfg.keep_input_order {
                last_chunk_idx = Some(c_idx);
                last_end_sec = e_r;
            }
        }

        if parsed_slices.is_empty() {
            continue;
        }

        if let Some(last_grp) = grouped.last_mut()
            && last_grp.0 == w.header
        {
            last_grp.1.extend(parsed_slices);
        } else {
            grouped.push((w.header, parsed_slices));
        }
    }

    let out_name = req
        .out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("studio_moments.txt");
    let mut out_lines = vec![
        format!(
            "# Generated by map-studio-moments on {}",
            Local::now().format("%Y-%m-%d %H:%M:%S")
        ),
        format!("# Usage: python highlights.py --file {out_name} --dry-run"),
        String::new(),
    ];
    let mut total_slices = 0usize;
    for (header, slices) in &grouped {
        out_lines.push(format!("# {header}"));
        for (c, s, e) in slices {
            out_lines.push(format!("{c}:{}-{}", fmt_sec(*s), fmt_sec(*e)));
        }
        out_lines.push(String::new());
        total_slices += slices.len();
    }

    if let Some(parent) = req.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let body = format!("{}\n", out_lines.join("\n").trim_end());
    fs::write(req.out_path, body)
        .with_context(|| format!("failed to write {}", req.out_path.display()))?;

    println!(
        "[Done] Mapped {} chapter(s) ({total_slices} chunk slice(s)) -> {}",
        grouped.len(),
        req.out_path.display()
    );

    Ok(MapSummary {
        chapters: grouped.len(),
        total_slices,
        clamped_starts,
        clamped_ends,
    })
}

pub fn map_studio_moments(req: &MapRequest<'_>) -> Result<MapSummary> {
    map_studio_moments_with_probe(req, &|p| probe_media_duration(p, 60.0))
}