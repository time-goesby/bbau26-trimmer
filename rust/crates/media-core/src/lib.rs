pub mod encode;
pub mod probe;
pub mod srt;

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local, NaiveDate, NaiveDateTime, NaiveTime};
use regex::Regex;

pub const NVENC_PROFILE: &str = "high";
pub const NVENC_LEVEL: &str = "4.1";
pub const NVENC_MAX_TRIM_INPUTS: usize = 8;
pub const MAX_COPY_KEYFRAME_DELTA_SEC: f64 = 2.0;

#[cfg(feature = "ort")]
pub fn shared_ort_env() -> anyhow::Result<&'static ort::environment::Environment> {
    use std::sync::OnceLock;

    static ORT_ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> =
        OnceLock::new();
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("bbau-trimmer")
            .build()
            .map_err(|e| format!("ort::init().build() failed: {e}"))
    });
    res.as_ref().map_err(|e| anyhow::anyhow!("{e}"))
}

pub fn chunk_name_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^chunk_(\d{8}_\d{6})(?:_(ep\d+)(?:_(?:\d+|head|tail|keep\d+))?)?\.mp4$")
            .unwrap()
    })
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

pub fn resolve_ffprobe_bin() -> PathBuf {
    if let Ok(explicit) = std::env::var("FFPROBE_BIN")
        && !explicit.trim().is_empty()
    {
        return PathBuf::from(explicit.trim());
    }
    if let Ok(ffmpeg) = std::env::var("FFMPEG_INGEST_BIN") {
        let p = PathBuf::from(ffmpeg.trim());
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

pub fn resolve_nvenc_surfaces() -> String {
    std::env::var("NVENC_SURFACES")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "8".to_string())
}

pub fn resolve_nvenc_tune() -> Option<String> {
    std::env::var("NVENC_TUNE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn resolve_ffmpeg_threads() -> String {
    std::env::var("FFMPEG_ENCODE_THREADS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "4".to_string())
}

pub fn resolve_filter_threads() -> String {
    std::env::var("FFMPEG_FILTER_THREADS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "2".to_string())
}

#[derive(Debug, Clone)]
pub struct RuntimeDirs {
    pub base_dir: PathBuf,
    pub chunk_dir: PathBuf,
    pub corrupt_dir: PathBuf,
    pub mute_dir: PathBuf,
    pub burned_dir: PathBuf,
    pub trim_dir: PathBuf,
    pub ad_trim_dir: PathBuf,
    pub actor_trim_dir: PathBuf,
    pub merged_dir: PathBuf,
}

impl RuntimeDirs {
    pub fn from_base(base: impl Into<PathBuf>) -> Self {
        let base_dir = base.into();
        let chunk_dir = base_dir.join("segments");
        Self {
            corrupt_dir: chunk_dir.join("corrupt"),
            mute_dir: chunk_dir.join("mute"),
            trim_dir: chunk_dir.join("trim"),
            ad_trim_dir: chunk_dir.join("ad_trim"),
            actor_trim_dir: chunk_dir.join("actor_trim"),
            burned_dir: base_dir.join("burned"),
            merged_dir: base_dir.join("bb"),
            chunk_dir,
            base_dir,
        }
    }

    pub fn default_from_env() -> Self {
        let base = std::env::var("BBAU_BASE_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        Self::from_base(base)
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        for dir in [
            &self.chunk_dir,
            &self.mute_dir,
            &self.trim_dir,
            &self.burned_dir,
            &self.ad_trim_dir,
            &self.actor_trim_dir,
            &self.merged_dir,
        ] {
            fs::create_dir_all(dir)
                .with_context(|| format!("failed to create directory {}", dir.display()))?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MediaSlice {
    pub src_mp4: PathBuf,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub label: String,
    pub section: String,
}

impl MediaSlice {
    pub fn new(src_mp4: impl Into<PathBuf>, start_sec: f64, duration_sec: f64) -> Self {
        Self {
            src_mp4: src_mp4.into(),
            start_sec,
            duration_sec,
            label: String::new(),
            section: String::new(),
        }
    }
}

pub fn collect_chunks(
    dirs: &RuntimeDirs,
    include_burned: bool,
    prefer_burned: bool,
) -> Vec<PathBuf> {
    let search_dirs: Vec<&Path> = if !include_burned {
        vec![dirs.chunk_dir.as_path()]
    } else if prefer_burned {
        vec![dirs.burned_dir.as_path(), dirs.chunk_dir.as_path()]
    } else {
        vec![dirs.chunk_dir.as_path(), dirs.burned_dir.as_path()]
    };

    let rx = chunk_name_regex();
    let mut seen: HashSet<String> = HashSet::new();
    let mut found: Vec<PathBuf> = Vec::new();

    for folder in search_dirs {
        let Ok(rd) = fs::read_dir(folder) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        for p in entries {
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !rx.is_match(name) || seen.contains(name) {
                continue;
            }
            if fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() > 0) {
                seen.insert(name.to_string());
                found.push(p);
            }
        }
    }
    found.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    found
}

pub fn infer_default_date(chunks: &[PathBuf]) -> String {
    if let Some(last) = chunks.last()
        && let Some(name) = last.file_name().and_then(|n| n.to_str())
        && let Some(caps) = chunk_name_regex().captures(name)
    {
        return caps[1][..8].to_string();
    }
    Local::now().format("%Y%m%d").to_string()
}

pub fn parse_cutoff_dt(since_spec: &str, default_date: &str) -> Result<NaiveDateTime> {
    let mut date_prefix = default_date;
    let mut time_part = since_spec.trim();
    if time_part.len() > 9
        && time_part.as_bytes()[8] == b':'
        && time_part[..8].bytes().all(|b| b.is_ascii_digit())
    {
        date_prefix = &time_part[..8];
        time_part = &time_part[9..];
    }

    let date = NaiveDate::parse_from_str(date_prefix, "%Y%m%d")
        .with_context(|| format!("invalid date prefix '{date_prefix}'"))?;
    let time = NaiveTime::parse_from_str(time_part, "%H:%M:%S")
        .or_else(|_| NaiveTime::parse_from_str(time_part, "%H:%M"))
        .with_context(|| {
            format!(
                "invalid time format '{since_spec}' (expected HH:MM, HH:MM:SS, or YYYYMMDD:HH:MM[:SS])"
            )
        })?;
    Ok(date.and_time(time))
}

pub fn normalize_chunk_name(raw_name: &str) -> String {
    let mut name = raw_name.trim();
    if let Some((before, _)) = name.split_once(':') {
        name = before.trim();
    }
    if name.is_empty() {
        return String::new();
    }
    if name.to_lowercase().ends_with(".mp4") {
        name.to_string()
    } else {
        format!("{name}.mp4")
    }
}

pub fn parse_chunk_start_dt(chunk_path: &Path) -> NaiveDateTime {
    if let Some(name) = chunk_path.file_name().and_then(|n| n.to_str())
        && let Some(caps) = chunk_name_regex().captures(name)
        && let Ok(dt) = NaiveDateTime::parse_from_str(&caps[1], "%Y%m%d_%H%M%S")
    {
        return dt;
    }
    if let Ok(meta) = fs::metadata(chunk_path)
        && let Ok(modified) = meta.modified()
    {
        let local: DateTime<Local> = modified.into();
        return local.naive_local();
    }
    NaiveDate::from_ymd_opt(1970, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
}

pub fn filter_after_last_chunk(chunks: &[PathBuf], last_chunk_arg: &str) -> Option<Vec<PathBuf>> {
    let target_name = normalize_chunk_name(last_chunk_arg);
    if target_name.is_empty() {
        return None;
    }
    if let Some(pos) = chunks
        .iter()
        .position(|c| c.file_name().and_then(|n| n.to_str()) == Some(target_name.as_str()))
    {
        return Some(chunks[pos + 1..].to_vec());
    }
    let caps = chunk_name_regex().captures(&target_name)?;
    let last_dt = NaiveDateTime::parse_from_str(&caps[1], "%Y%m%d_%H%M%S").ok()?;
    Some(
        chunks
            .iter()
            .filter(|c| parse_chunk_start_dt(c) > last_dt)
            .cloned()
            .collect(),
    )
}

fn clean_posix_path(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let s = resolved.to_string_lossy();
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    stripped.replace('\\', "/")
}

/// 2-level FFmpeg filtergraph escaping for `subtitles='<escaped>'`.
pub fn escape_ffmpeg_filter_path(path: &Path) -> String {
    clean_posix_path(path)
        .replace('\\', "\\\\")
        .replace(':', "\\:")
        .replace('\'', "\\'\\''")
}

pub fn escape_concat_path(path: &Path) -> String {
    clean_posix_path(path).replace('\'', "'\\''")
}

pub fn escape_ffmeta_value(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('=', "\\=")
        .replace(';', "\\;")
        .replace('#', "\\#")
        .replace('\n', " ")
        .trim()
        .to_string()
}

pub fn ensure_positive_slice(start_sec: f64, duration_sec: f64) -> Result<()> {
    if !start_sec.is_finite() || start_sec < 0.0 {
        bail!("invalid start_sec: {start_sec}");
    }
    if !duration_sec.is_finite() || duration_sec <= 0.0 {
        bail!("invalid duration_sec: {duration_sec}");
    }
    Ok(())
}