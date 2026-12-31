pub mod capture;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use chrono::{Duration, NaiveDateTime};
use media_core::RuntimeDirs;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveFlags {
    pub url: String,
    pub live_from_start: bool,
    pub from_start_duration: Option<String>,
    pub to_end_duration: Option<String>,
    pub explicit_no_live_from_start: bool,
    pub backlog_only: bool,
    pub cookies: Option<PathBuf>,
    pub cookies_from_browser: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DvrStreamPlan {
    pub dual: bool,
    pub vid_fmt: Option<String>,
    pub aud_fmt: Option<String>,
    pub mux_fmt: Option<String>,
    pub needs_adtstoasc: bool,
    pub live_start_dt: Option<NaiveDateTime>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SilenceEvent {
    Start,
    End { duration_sec: f64 },
}

fn expire_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:/expire/|[?&]expire=)(\d+)").unwrap())
}

fn rel_dur_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(-?\d+(?:\.\d+)?)\s*([smhd])$").unwrap())
}

fn hms_dur_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(\d+):(\d{1,2})(?::(\d{1,2}))?$").unwrap())
}

fn compact_dt_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\d{8}_\d{4}(?:\d{2})?$").unwrap())
}

fn ampm_space_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\s+(am|pm)$").unwrap())
}

fn silence_dur_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"silence_duration:\s*([0-9]+(?:\.[0-9]+)?)").unwrap())
}

pub fn dvr_start_behind_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"DVR start for format\s+\S+:\s+sq\s+\d+/\d+\s+\(~?(\d+)s behind live head")
            .unwrap()
    })
}

pub fn dvr_earliest_hours_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"Earliest available segment for format\s+\S+:\s+sq\s+\d+\s+\(~?(\d+(?:\.\d+)?)h ago\)")
            .unwrap()
    })
}

/// Rewrites `--from-start-duration -1h` / `--to-end-duration -1h` into `--flag=value`
/// so negative relative offsets are not misread as CLI flags.
pub fn normalize_pipeline_argv(argv: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(argv.len());
    let mut i = 0;
    while i < argv.len() {
        let tok = &argv[i];
        if (tok == "--from-start-duration" || tok == "--to-end-duration") && i + 1 < argv.len() {
            out.push(format!("{tok}={}", argv[i + 1]));
            i += 2;
        } else {
            out.push(tok.clone());
            i += 1;
        }
    }
    out
}

/// Parses DVR `--from-start-duration` / `--to-end-duration` specs and returns
/// `(resolved_local_dt, seconds_behind_reference)`.
pub fn parse_dvr_time_spec(
    spec: Option<&str>,
    reference_dt: NaiveDateTime,
    allow_future: bool,
) -> (Option<NaiveDateTime>, Option<i64>) {
    let Some(raw_opt) = spec else {
        return (None, None);
    };
    let raw = raw_opt.trim();
    if raw.is_empty() {
        return (None, None);
    }

    if let Ok(secs) = raw.parse::<i64>() {
        let behind = if allow_future { secs } else { secs.abs() };
        return (
            Some(reference_dt - Duration::seconds(behind)),
            Some(behind),
        );
    }

    if let Some(caps) = rel_dur_re().captures(raw)
        && let Ok(val) = caps[1].parse::<f64>()
    {
        let mult: f64 = match caps[2].to_ascii_lowercase().as_str() {
            "s" => 1.0,
            "m" => 60.0,
            "h" => 3600.0,
            "d" => 86_400.0,
            _ => 1.0,
        };
        let secs = (val * mult).round() as i64;
        // yt-dlp DVR relative specs like "-1h" mean 1 hour behind live head
        let behind = if allow_future { secs } else { secs.abs() };
        return (
            Some(reference_dt - Duration::seconds(behind)),
            Some(behind),
        );
    }

    if raw.contains(':') && !raw.chars().any(|c| matches!(c, '/' | '_' | ' ')) {
        let (neg, dur_str) = if let Some(rest) = raw.strip_prefix('-') {
            (true, rest.trim())
        } else {
            (false, raw)
        };
        if let Some(caps) = hms_dur_re().captures(dur_str) {
            let h: i64 = caps[1].parse().unwrap_or(0);
            let m: i64 = caps[2].parse().unwrap_or(0);
            let s: i64 = caps.get(3).and_then(|g| g.as_str().parse().ok()).unwrap_or(0);
            let dur_secs = h * 3600 + m * 60 + s;
            let secs = if neg { -dur_secs } else { dur_secs };
            let behind = if allow_future { secs } else { secs.abs() };
            return (
                Some(reference_dt - Duration::seconds(behind)),
                Some(behind),
            );
        }
    }

    if compact_dt_re().is_match(raw) {
        let fmt = if raw.len() == 15 {
            "%d%m%Y_%H%M%S"
        } else {
            "%d%m%Y_%H%M"
        };
        if let Ok(parsed_dt) = NaiveDateTime::parse_from_str(raw, fmt) {
            let diff = reference_dt.signed_duration_since(parsed_dt).num_seconds();
            let clamped = if !allow_future && diff < 0 { 0 } else { diff };
            let resolved = if !allow_future && diff < 0 {
                reference_dt
            } else {
                parsed_dt
            };
            return (Some(resolved), Some(clamped));
        }
        return (None, None);
    }

    let dt_val = ampm_space_re().replace(raw, "$1").to_uppercase();
    for fmt in [
        "%d/%m/%Y %I:%M:%S%p",
        "%d/%m/%Y %I:%M%p",
        "%d/%m/%Y %I%p",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
    ] {
        if let Ok(parsed_dt) = NaiveDateTime::parse_from_str(&dt_val, fmt) {
            let diff = reference_dt.signed_duration_since(parsed_dt).num_seconds();
            let clamped = if !allow_future && diff < 0 { 0 } else { diff };
            let resolved = if !allow_future && diff < 0 {
                reference_dt
            } else {
                parsed_dt
            };
            return (Some(resolved), Some(clamped));
        }
    }

    (None, None)
}

pub fn format_ytdlp_dvr_dt(dt_val: NaiveDateTime) -> String {
    dt_val.format("%d/%m/%Y %H:%M:%S").to_string()
}

pub fn parse_silence_line(decoded: &str) -> Option<SilenceEvent> {
    if decoded.contains("silence_start") {
        return Some(SilenceEvent::Start);
    }
    if decoded.contains("silence_end") {
        let dur_sec = silence_dur_re()
            .captures(decoded)
            .and_then(|c| c[1].parse::<f64>().ok())
            .unwrap_or(0.0);
        return Some(SilenceEvent::End { duration_sec: dur_sec });
    }
    None
}

pub fn select_dvr_formats_from_info(info: &Value) -> Result<DvrStreamPlan> {
    let formats = info
        .get("formats")
        .and_then(Value::as_array)
        .context("missing formats array")?;

    let live_start_dt = info
        .get("release_timestamp")
        .or_else(|| info.get("timestamp"))
        .and_then(Value::as_f64)
        .and_then(|ts| chrono::DateTime::from_timestamp(ts as i64, 0))
        .map(|dt| dt.naive_local());

    let mut by_id: HashMap<String, &Value> = HashMap::new();
    for f in formats {
        let Some(fid) = f.get("format_id").and_then(Value::as_str) else {
            continue;
        };
        let is_gen = f.get("protocol").and_then(Value::as_str) == Some("http_dash_segments_generator");
        match by_id.get(fid) {
            Some(prev) => {
                let prev_gen =
                    prev.get("protocol").and_then(Value::as_str) == Some("http_dash_segments_generator");
                if is_gen && !prev_gen {
                    by_id.insert(fid.to_string(), f);
                }
            }
            None => {
                by_id.insert(fid.to_string(), f);
            }
        }
    }

    let mut vid_choice: Option<&Value> = None;
    for require_gen in [true, false] {
        for pref in ["137", "136", "135", "134"] {
            if let Some(cand) = by_id.get(pref) {
                let vc = cand.get("vcodec").and_then(Value::as_str);
                let is_gen =
                    cand.get("protocol").and_then(Value::as_str) == Some("http_dash_segments_generator");
                if vc.is_some_and(|v| v != "none") && (!require_gen || is_gen) {
                    vid_choice = Some(cand);
                    break;
                }
            }
        }
        if vid_choice.is_some() {
            break;
        }
    }

    let mut aud_choice: Option<&Value> = None;
    for require_gen in [true, false] {
        for pref in ["140", "139"] {
            if let Some(cand) = by_id.get(pref) {
                let ac = cand.get("acodec").and_then(Value::as_str);
                let is_gen =
                    cand.get("protocol").and_then(Value::as_str) == Some("http_dash_segments_generator");
                if ac.is_some_and(|a| a != "none") && (!require_gen || is_gen) {
                    aud_choice = Some(cand);
                    break;
                }
            }
        }
        if aud_choice.is_some() {
            break;
        }
    }

    if let (Some(vc), Some(ac)) = (vid_choice, aud_choice) {
        let aud_proto = ac.get("protocol").and_then(Value::as_str).unwrap_or("");
        let aud_ext = ac.get("ext").and_then(Value::as_str).unwrap_or("");
        let needs_adtstoasc = aud_proto.contains("m3u8")
            && !matches!(aud_ext, "m4a" | "mp4")
            && aud_proto != "http_dash_segments_generator";
        return Ok(DvrStreamPlan {
            dual: true,
            vid_fmt: vc.get("format_id").and_then(Value::as_str).map(String::from),
            aud_fmt: ac.get("format_id").and_then(Value::as_str).map(String::from),
            mux_fmt: None,
            needs_adtstoasc,
            live_start_dt,
        });
    }

    let mux_choice = formats.iter().find(|f| {
        let vc = f.get("vcodec").and_then(Value::as_str);
        let ac = f.get("acodec").and_then(Value::as_str);
        vc.is_some_and(|v| v != "none") && ac.is_some_and(|a| a != "none")
    });
    if let Some(mc) = mux_choice {
        let mux_proto = mc.get("protocol").and_then(Value::as_str).unwrap_or("");
        let mux_ext = mc.get("ext").and_then(Value::as_str).unwrap_or("");
        return Ok(DvrStreamPlan {
            dual: false,
            vid_fmt: None,
            aud_fmt: None,
            mux_fmt: mc.get("format_id").and_then(Value::as_str).map(String::from),
            needs_adtstoasc: mux_proto.contains("m3u8")
                && !matches!(mux_ext, "m4a" | "mp4")
                && mux_proto != "http_dash_segments_generator",
            live_start_dt,
        });
    }

    bail!("No usable video/audio formats found in stream info")
}

pub trait UrlExtractor: Send + Sync {
    fn extract_urls(&self, youtube_url: &str, flags: &LiveFlags) -> Result<(String, String)>;
}

struct CachedUrlState {
    audio_url: Option<String>,
    video_url: Option<String>,
    last_refresh: Option<Instant>,
    expires_at_epoch: f64,
}

pub struct StreamUrlManager {
    pub youtube_url: String,
    pub cooldown_sec: u64,
    pub refresh_lead_sec: f64,
    extractor: Arc<dyn UrlExtractor>,
    state: Mutex<CachedUrlState>,
}

impl StreamUrlManager {
    pub fn new(
        youtube_url: impl Into<String>,
        cooldown_sec: u64,
        refresh_lead_sec: f64,
        extractor: Arc<dyn UrlExtractor>,
    ) -> Self {
        Self {
            youtube_url: youtube_url.into(),
            cooldown_sec,
            refresh_lead_sec,
            extractor,
            state: Mutex::new(CachedUrlState {
                audio_url: None,
                video_url: None,
                last_refresh: None,
                expires_at_epoch: 0.0,
            }),
        }
    }

    fn now_epoch_sec() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    pub fn parse_expire_epoch(urls: (&str, &str), fallback_seconds: f64) -> f64 {
        let rx = expire_re();
        let expiries: Vec<f64> = [urls.0, urls.1]
            .iter()
            .filter_map(|u| rx.captures(u))
            .filter_map(|c| c[1].parse::<f64>().ok())
            .collect();
        if let Some(&min_exp) = expiries.iter().min_by(|a, b| a.total_cmp(b)) {
            min_exp
        } else {
            Self::now_epoch_sec() + fallback_seconds
        }
    }

    pub fn is_expiring_soon(&self, buffer_sec: Option<f64>) -> bool {
        let lead = buffer_sec.unwrap_or(self.refresh_lead_sec);
        let Ok(g) = self.state.lock() else {
            return false;
        };
        g.expires_at_epoch > 0.0 && Self::now_epoch_sec() >= (g.expires_at_epoch - lead)
    }

    pub fn get_urls(&self, force_refresh: bool, flags: &LiveFlags) -> Result<(String, String)> {
        let mut g = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("url manager mutex poisoned"))?;
        let now_epoch = Self::now_epoch_sec();
        let expiring = g.expires_at_epoch > 0.0 && now_epoch >= (g.expires_at_epoch - self.refresh_lead_sec);

        if let (Some(a), Some(v), Some(last)) = (&g.audio_url, &g.video_url, g.last_refresh) {
            if !force_refresh && !expiring && last.elapsed().as_secs() < 14_400 {
                return Ok((a.clone(), v.clone()));
            }
            if force_refresh && !expiring && last.elapsed().as_secs() < self.cooldown_sec {
                return Ok((a.clone(), v.clone()));
            }
        }

        let (audio_url, video_url) = self.extractor.extract_urls(&self.youtube_url, flags)?;
        g.audio_url = Some(audio_url.clone());
        g.video_url = Some(video_url.clone());
        g.last_refresh = Some(Instant::now());
        g.expires_at_epoch = Self::parse_expire_epoch((&audio_url, &video_url), 18_000.0);
        Ok((audio_url, video_url))
    }
}

pub fn build_ytdlp_dvr_cmd(
    fmt_spec: &str,
    from_start_arg: Option<&str>,
    to_end_arg: Option<&str>,
    youtube_url: &str,
    flags: &LiveFlags,
) -> Vec<String> {
    let mut cmd = vec!["yt-dlp".to_string()];
    if let Some(ref cookies) = flags.cookies {
        cmd.push("--cookies".to_string());
        cmd.push(cookies.to_string_lossy().into_owned());
    } else if let Some(ref browser) = flags.cookies_from_browser {
        cmd.push("--cookies-from-browser".to_string());
        cmd.push(browser.clone());
    }
    cmd.extend([
        "--live-from-start".to_string(),
        "--no-part".to_string(),
        "--newline".to_string(),
    ]);
    if let Some(fs_arg) = from_start_arg {
        cmd.push(format!("--from-start-duration={fs_arg}"));
    }
    if let Some(te_arg) = to_end_arg {
        cmd.push(format!("--to-end-duration={te_arg}"));
    }
    cmd.extend([
        "-f".to_string(),
        fmt_spec.to_string(),
        "-o".to_string(),
        "-".to_string(),
        youtube_url.to_string(),
    ]);
    cmd
}

pub fn dvr_stage_dir(dirs: &RuntimeDirs) -> PathBuf {
    dirs.chunk_dir.join(".dvr_stage")
}