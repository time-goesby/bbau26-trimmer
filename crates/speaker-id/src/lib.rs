pub mod embedder;
pub mod fbank;
pub mod intervals;
pub mod npy;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail};
use chrono::{Duration, NaiveDateTime, NaiveTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::embedder::{OnnxWeSpeakerEmbedder, VoiceEmbedder};
use crate::fbank::{SAMPLE_RATE, compute_kaldi_fbank};
use crate::intervals::IntervalCue;
use crate::npy::{
    atomic_write_npy_f32_1d, atomic_write_text, atomic_write_wav_16k, read_npy_f32_1d,
};

pub const MIN_EMBED_SECONDS: f64 = 0.45;
pub const MIN_MICRO_EMBED_SECONDS: f64 = 0.22;
pub const MIN_EMBED_RMS: f64 = 1e-4;
pub const MAX_EXEMPLARS_PER_PROFILE: usize = 32;

const EQUIVALENT_MODEL_GROUPS: &[&[&str]] = &[
    &["english", "resnet34", "wespeaker/wespeaker-voxceleb-resnet34-lm"],
    &["resnet221", "wespeaker/wespeaker-voxceleb-resnet221-lm"],
    &["resnet293", "wespeaker/wespeaker-voxceleb-resnet293-lm"],
];

fn slug_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^a-z0-9]+").unwrap())
}

fn stem_clean_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^A-Za-z0-9_-]+").unwrap())
}

fn backchannel_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:yeah|yep|yup|yes|no|nah|nope|mm+|mhm|uh[- ]?huh|uh[- ]?oh|oh|ah|huh|right|true|really|okay|ok|sure|wow|hey|wait|what|literally|exactly|totally|fair|same|nice|cool|good|great|damn|whoa|oof)[.?!,]*$",
        )
        .unwrap()
    })
}

fn sentence_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"[.?!…]["')\]]*$"#).unwrap())
}

pub fn chunk_exact_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^chunk_(\d{8})_(\d{6})\.mp4$").unwrap())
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

pub fn default_data_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("CW_DATA_DIR")
        && !raw.trim().is_empty()
    {
        return PathBuf::from(raw.trim());
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".comfort_watch")
}

pub fn default_models_dir() -> PathBuf {
    default_data_dir().join("models")
}

pub fn default_voiceprints_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("BBAU_VOICEPRINTS_DIR")
        && !raw.trim().is_empty()
    {
        return PathBuf::from(raw.trim());
    }
    let local = PathBuf::from("voice");
    if local.is_dir() {
        return local;
    }
    default_data_dir().join("voiceprints")
}

pub fn slugify_actor(name: &str) -> String {
    let lower = name.trim().to_lowercase();
    let replaced = slug_re().replace_all(&lower, "_");
    let trimmed = replaced.trim_matches('_');
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm = vec
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        vec.iter().map(|&x| (x as f64 / norm) as f32).collect()
    } else {
        vec.to_vec()
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

pub fn mean_l2(vecs: &[Vec<f32>]) -> Vec<f32> {
    if vecs.is_empty() {
        return Vec::new();
    }
    let dim = vecs[0].len();
    let mut acc = vec![0.0_f64; dim];
    for v in vecs {
        for (dst, &src) in acc.iter_mut().zip(v.iter()) {
            *dst += src as f64;
        }
    }
    let inv = 1.0 / vecs.len() as f64;
    let mean: Vec<f32> = acc.into_iter().map(|s| (s * inv) as f32).collect();
    l2_normalize(&mean)
}

pub fn utc_now_iso() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round6(v: f32) -> f64 {
    ((v as f64) * 1_000_000.0).round() / 1_000_000.0
}

fn shift_hhmmss(time_str: Option<&str>, delta_sec: f64) -> String {
    let Some(raw) = time_str else {
        return "00:00:00".to_string();
    };
    let trimmed = raw.trim();
    if let Ok(t) = NaiveTime::parse_from_str(trimmed, "%H:%M:%S") {
        let shifted = t + Duration::microseconds((delta_sec * 1_000_000.0).round() as i64);
        shifted.format("%H:%M:%S").to_string()
    } else {
        trimmed.to_string()
    }
}

fn models_compatible(a: &str, b: &str) -> bool {
    let na = a.trim().to_lowercase();
    let nb = b.trim().to_lowercase();
    if na.is_empty() || nb.is_empty() || na == nb {
        return true;
    }
    EQUIVALENT_MODEL_GROUPS
        .iter()
        .any(|grp| grp.contains(&na.as_str()) && grp.contains(&nb.as_str()))
}

/// Farthest-point sampling anchored on the most recent sample to preserve acoustic diversity.
pub fn select_diverse_exemplars(embs: Vec<Vec<f32>>, max_count: usize) -> Vec<Vec<f32>> {
    if embs.len() <= max_count {
        return embs;
    }
    let n = embs.len();
    let mut selected = vec![n - 1];
    let mut max_sims: Vec<f64> = embs.iter().map(|e| dot(e, &embs[n - 1])).collect();

    while selected.len() < max_count {
        for &idx in &selected {
            max_sims[idx] = 2.0;
        }
        let nxt = max_sims
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        selected.push(nxt);
        for (i, e) in embs.iter().enumerate() {
            let s = dot(e, &embs[nxt]);
            if s > max_sims[i] {
                max_sims[i] = s;
            }
        }
    }
    selected.sort_unstable();
    selected.into_iter().map(|i| embs[i].clone()).collect()
}

/// Splits text into sentences at `[.!?…]` boundaries followed by whitespace.
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.trim().chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?' | '…')
            && i + 1 < chars.len()
            && chars[i + 1].is_whitespace()
        {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
            while i + 1 < chars.len() && chars[i + 1].is_whitespace() {
                i += 1;
            }
        }
        i += 1;
    }
    let rem = cur.trim();
    if !rem.is_empty() {
        out.push(rem.to_string());
    }
    out
}

pub fn parse_chunk_start_dt(path: &Path) -> Option<NaiveDateTime> {
    let name = path.file_name()?.to_str()?;
    let caps = chunk_ts_re().captures(name)?;
    let combined = format!("{}_{}", &caps[1], &caps[2]);
    NaiveDateTime::parse_from_str(&combined, "%Y%m%d_%H%M%S").ok()
}

pub fn format_srt_time(sec: f64) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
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

/// Decodes mono 16 kHz float32 PCM in `[-1.0, 1.0]` via FFmpeg.
pub fn decode_pcm_16k(media_path: &Path) -> Result<Vec<f32>> {
    let out = Command::new(resolve_ffmpeg_ingest_bin())
        .args(["-nostdin", "-loglevel", "error", "-threads", "1", "-i"])
        .arg(media_path)
        .args([
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("failed to launch ffmpeg for {}", media_path.display()))?;

    if !out.status.success() || out.stdout.is_empty() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!(
            "FFmpeg PCM decode failed for {}: {}",
            media_path.display(),
            err.trim()
        );
    }
    let (pairs, _) = out.stdout.as_chunks::<2>();
    let mut pcm = Vec::with_capacity(pairs.len());
    for &p in pairs {
        pcm.push(i16::from_le_bytes(p) as f32 / 32_768.0);
    }
    Ok(pcm)
}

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
                    let mut vf = [0u8; 4];
                    f.read_exact(&mut vf).ok()?;
                    match vf[0] {
                        0 => {
                            let mut body = [0u8; 16];
                            f.read_exact(&mut body).ok()?;
                            let ts = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                            let dur = u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
                            if ts > 0 && dur > 0 {
                                return Some(dur as f64 / ts as f64);
                            }
                        }
                        1 => {
                            let mut body = [0u8; 28];
                            f.read_exact(&mut body).ok()?;
                            let ts = u32::from_be_bytes([body[16], body[17], body[18], body[19]]);
                            let dur = u64::from_be_bytes([
                                body[20], body[21], body[22], body[23], body[24], body[25],
                                body[26], body[27],
                            ]);
                            if ts > 0 && dur > 0 {
                                return Some(dur as f64 / ts as f64);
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

#[derive(Debug, Clone)]
pub struct SpeakerProfile {
    pub actor: String,
    pub slug: String,
    pub centroid: Vec<f32>,
    pub exemplars: Vec<Vec<f32>>,
    pub sample_count: usize,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct CueMatch {
    pub speaker: Option<String>,
    pub speaker_slug: Option<String>,
    pub score: f64,
    pub margin: f64,
    pub runner_up: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptCue {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<String>,
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_slug: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_sim: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_source: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
    #[serde(skip)]
    pub words: Option<Vec<(f64, f64, String)>>,
    #[serde(skip)]
    pub emb: Option<Vec<f32>>,
}

impl TranscriptCue {
    pub fn new(start: f64, end: f64, text: impl Into<String>) -> Self {
        Self {
            time: None,
            start,
            end,
            text: text.into(),
            speaker: None,
            speaker_slug: None,
            speaker_sim: None,
            speaker_source: None,
            extra: BTreeMap::new(),
            words: None,
            emb: None,
        }
    }

    pub fn to_interval_cue(&self) -> IntervalCue {
        IntervalCue {
            start: self.start,
            end: self.end,
            text: self.text.clone(),
            speaker_slug: self.speaker_slug.clone(),
        }
    }
}

pub fn format_speaker_srt_text(cue: &TranscriptCue) -> String {
    let text = cue.text.trim();
    if let Some(ref spk) = cue.speaker {
        let spk = spk.trim();
        if !spk.is_empty() && !text.is_empty() {
            return format!("[{spk}] {text}");
        }
    }
    text.to_string()
}

#[derive(Debug, Clone)]
pub struct IdentifyOptions {
    pub min_sim: f64,
    pub margin: f64,
    pub prev_tail_speaker: Option<String>,
    pub prev_tail_slug: Option<String>,
    pub prev_active_slugs: HashSet<String>,
    pub prev_session_centroids: HashMap<String, Vec<f32>>,
    pub local_rescue: bool,
}

impl Default for IdentifyOptions {
    fn default() -> Self {
        Self {
            min_sim: 0.45,
            margin: 0.03,
            prev_tail_speaker: None,
            prev_tail_slug: None,
            prev_active_slugs: HashSet::new(),
            prev_session_centroids: HashMap::new(),
            local_rescue: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IdentifyOutput {
    pub cues: Vec<TranscriptCue>,
    pub tail_session_centroids: HashMap<String, Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct EnrollRequest<'a> {
    pub actor: &'a str,
    pub audio_16k: &'a [f32],
    pub start_sec: f64,
    pub end_sec: f64,
    pub chunk_name: &'a str,
    pub text: &'a str,
    pub series_title: &'a str,
    pub reassigned_from: Option<&'a str>,
}

type ProfileSig = Vec<(PathBuf, u128, u64)>;

struct ProfileCache {
    sig: Option<ProfileSig>,
    profiles: HashMap<String, SpeakerProfile>,
    warned_mismatch: HashSet<String>,
}

pub struct SpeakerIdentifier {
    voiceprints_dir: PathBuf,
    embedder: Arc<dyn VoiceEmbedder>,
    cache: RwLock<ProfileCache>,
    io_lock: Mutex<()>,
}

struct SplitCandidate {
    idx: usize,
    left_end: f64,
    right_start: f64,
    m_l: CueMatch,
    m_r: CueMatch,
    emb_l: Vec<f32>,
    emb_r: Vec<f32>,
}

impl SpeakerIdentifier {
    pub fn new(
        voiceprints_dir: PathBuf,
        model_name: impl Into<String>,
        explicit_onnx: Option<PathBuf>,
    ) -> Self {
        let model_str = model_name.into();
        let emb = OnnxWeSpeakerEmbedder::new(model_str, explicit_onnx, &voiceprints_dir);
        Self::with_embedder(voiceprints_dir, Arc::new(emb))
    }

    pub fn with_embedder(voiceprints_dir: PathBuf, embedder: Arc<dyn VoiceEmbedder>) -> Self {
        Self {
            voiceprints_dir,
            embedder,
            cache: RwLock::new(ProfileCache {
                sig: None,
                profiles: HashMap::new(),
                warned_mismatch: HashSet::new(),
            }),
            io_lock: Mutex::new(()),
        }
    }

    pub fn voiceprints_dir(&self) -> &Path {
        &self.voiceprints_dir
    }

    pub fn model_name(&self) -> &str {
        self.embedder.model_name()
    }

    pub fn invalidate_cache(&self) {
        if let Ok(mut guard) = self.cache.write() {
            guard.sig = None;
        }
    }

    /// Hot-reloads enrolled voiceprints whenever `voiceprint.npy`, `actor.json`, or `samples/*.json` change.
    pub fn load_profiles(&self) -> HashMap<String, SpeakerProfile> {
        if !self.voiceprints_dir.exists() {
            if let Ok(mut g) = self.cache.write() {
                g.sig = Some(Vec::new());
                g.profiles.clear();
            }
            return HashMap::new();
        }

        let Ok(rd) = fs::read_dir(&self.voiceprints_dir) else {
            return HashMap::new();
        };
        let mut actor_dirs: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        actor_dirs.sort();

        let mut sig: ProfileSig = Vec::new();
        for d in &actor_dirs {
            let mut candidates = vec![d.join("voiceprint.npy"), d.join("actor.json")];
            let sdir = d.join("samples");
            if sdir.is_dir()
                && let Ok(srd) = fs::read_dir(&sdir)
            {
                let mut jfs: Vec<PathBuf> = srd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
                    .collect();
                jfs.sort();
                candidates.extend(jfs);
            }
            for p in candidates {
                if let Ok(meta) = fs::metadata(&p)
                    && meta.is_file()
                {
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_nanos());
                    sig.push((p, mtime, meta.len()));
                }
            }
        }

        if let Ok(g) = self.cache.read()
            && g.sig.as_ref() == Some(&sig)
        {
            return g.profiles.clone();
        }

        let mut loaded = HashMap::new();
        let runtime_model = self.embedder.model_name();
        let mut new_warnings = Vec::new();

        for actor_dir in actor_dirs {
            let Some(slug) = actor_dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let npy_path = actor_dir.join("voiceprint.npy");
            let json_path = actor_dir.join("actor.json");
            let meta: Value = fs::read_to_string(&json_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or(Value::Null);

            let mut centroid: Option<Vec<f32>> = None;
            if npy_path.is_file()
                && let Ok(raw) = read_npy_f32_1d(&npy_path)
            {
                let cand = l2_normalize(&raw);
                if cand.len() >= 32 && cand.iter().all(|v| v.is_finite()) {
                    centroid = Some(cand);
                }
            }
            if centroid.is_none()
                && let Some(arr) = meta.get("centroid").and_then(Value::as_array)
                && arr.len() >= 32
            {
                let raw: Vec<f32> = arr
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|x| x as f32)
                    .collect();
                if raw.len() == arr.len() {
                    let cand = l2_normalize(&raw);
                    if cand.iter().all(|v| v.is_finite()) {
                        centroid = Some(cand);
                    }
                }
            }
            let Some(centroid) = centroid else {
                continue;
            };

            let prof_model = meta
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(runtime_model)
                .to_string();
            if !models_compatible(&prof_model, runtime_model) {
                new_warnings.push((slug.to_string(), prof_model.clone()));
            }

            let mut exemplars: Vec<Vec<f32>> = Vec::new();
            let sdir = actor_dir.join("samples");
            if sdir.is_dir()
                && let Ok(srd) = fs::read_dir(&sdir)
            {
                let mut jfs: Vec<PathBuf> = srd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
                    .collect();
                jfs.sort();
                for jf in jfs {
                    let Ok(txt) = fs::read_to_string(&jf) else {
                        continue;
                    };
                    let Ok(rec) = serde_json::from_str::<Value>(&txt) else {
                        continue;
                    };
                    if let Some(arr) = rec.get("embedding").and_then(Value::as_array)
                        && arr.len() == centroid.len()
                    {
                        let raw: Vec<f32> = arr
                            .iter()
                            .filter_map(Value::as_f64)
                            .map(|x| x as f32)
                            .collect();
                        if raw.len() == centroid.len() {
                            let ex = l2_normalize(&raw);
                            if ex.iter().all(|v| v.is_finite()) {
                                exemplars.push(ex);
                            }
                        }
                    }
                }
            }
            if exemplars.len() > MAX_EXEMPLARS_PER_PROFILE {
                exemplars = select_diverse_exemplars(exemplars, MAX_EXEMPLARS_PER_PROFILE);
            }
            let sample_count = meta
                .get("sampleCount")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| exemplars.len().max(1));
            if exemplars.is_empty() {
                exemplars.push(centroid.clone());
            }

            let actor = meta
                .get("actor")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(slug)
                .to_string();

            loaded.insert(
                slug.to_string(),
                SpeakerProfile {
                    actor,
                    slug: slug.to_string(),
                    centroid,
                    exemplars,
                    sample_count,
                    model: prof_model,
                },
            );
        }

        if let Ok(mut g) = self.cache.write() {
            for (slug, pm) in new_warnings {
                if g.warned_mismatch.insert(slug.clone()) {
                    println!(
                        "[SpeakerID Warning] Voiceprint '{slug}' was enrolled with model '{pm}' \
                         but runtime model is '{runtime_model}'; scores may be degraded."
                    );
                }
            }
            g.sig = Some(sig);
            g.profiles = loaded.clone();
        }
        loaded
    }

    fn trim_active_speech(&self, slice: &[f32], min_seconds: f64) -> Vec<f32> {
        let win = (0.02 * SAMPLE_RATE as f64) as usize; // 320 samples
        let min_samples = (SAMPLE_RATE as f64 * min_seconds) as usize;
        let mut arr: &[f32] = slice;

        if arr.len() >= win * 4 {
            let n_frames = arr.len() / win;
            let mut rms = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let frame = &arr[f * win..(f + 1) * win];
                let sq: f64 = frame.iter().map(|&x| (x as f64) * (x as f64)).sum();
                rms.push((sq / win as f64).sqrt());
            }
            let mut sorted = rms.clone();
            sorted.sort_by(f64::total_cmp);
            let p90_idx = 0.90 * (sorted.len() - 1) as f64;
            let lo = p90_idx.floor() as usize;
            let hi = p90_idx.ceil() as usize;
            let p90 = if lo == hi {
                sorted[lo]
            } else {
                let frac = p90_idx - lo as f64;
                sorted[lo] * (1.0 - frac) + sorted[hi] * frac
            };

            if p90 >= MIN_EMBED_RMS {
                let thresh = p90 * 0.10;
                if let (Some(first), Some(last)) = (
                    rms.iter().position(|&v| v >= thresh),
                    rms.iter().rposition(|&v| v >= thresh),
                ) {
                    let s_idx = first.saturating_sub(2) * win;
                    let e_idx = ((last + 3) * win).min(arr.len());
                    if e_idx.saturating_sub(s_idx) >= min_samples {
                        arr = &arr[s_idx..e_idx];
                    }
                }
            }
        }

        let rms_all = (arr.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / arr.len().max(1) as f64)
            .sqrt();
        if (MIN_EMBED_RMS..0.02).contains(&rms_all) {
            let mut gain = (0.04 / rms_all).min(10.0);
            let peak = arr.iter().map(|&x| (x as f64).abs()).fold(0.0_f64, f64::max);
            if peak * gain > 0.90 {
                gain = 0.90 / peak.max(1e-6);
            }
            arr.iter().map(|&x| (x as f64 * gain) as f32).collect()
        } else {
            arr.to_vec()
        }
    }

    pub fn embed_pcm_16k(&self, chunk_1d: &[f32], min_seconds: f64) -> Option<Vec<f32>> {
        let min_samples = (SAMPLE_RATE as f64 * min_seconds) as usize;
        if chunk_1d.len() < min_samples {
            return None;
        }
        let rms = (chunk_1d
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / chunk_1d.len() as f64)
            .sqrt();
        if rms < MIN_EMBED_RMS {
            return None;
        }

        let trimmed = self.trim_active_speech(chunk_1d, min_seconds);
        if trimmed.len() < min_samples {
            return None;
        }

        let (num_frames, feats) = compute_kaldi_fbank(&trimmed, true);
        if num_frames == 0 {
            return None;
        }
        match self.embedder.embed_fbank(num_frames, feats) {
            Ok(vec) if !vec.is_empty() && vec.iter().all(|v| v.is_finite()) => Some(vec),
            Ok(_) => None,
            Err(e) => {
                eprintln!("[SpeakerID Error] Embedding extraction failed: {e}");
                None
            }
        }
    }

    pub fn score_against_profile(emb: &[f32], prof: &SpeakerProfile) -> f64 {
        if emb.len() != prof.centroid.len() {
            return -1.0;
        }
        let c_sim = dot(emb, &prof.centroid);
        let mut ex_sims: Vec<f64> = prof.exemplars.iter().map(|ex| dot(emb, ex)).collect();
        ex_sims.sort_by(|a, b| b.total_cmp(a));
        let top_k = if ex_sims.len() < 6 { 1 } else { 2 };
        let top_mean = if ex_sims.is_empty() {
            c_sim
        } else {
            let k = top_k.min(ex_sims.len());
            ex_sims[..k].iter().sum::<f64>() / k as f64
        };
        let mut base = 0.65 * c_sim + 0.35 * top_mean;
        if let Some(&best_ex) = ex_sims.first()
            && best_ex >= 0.58
        {
            base = base.max(0.45 * c_sim + 0.55 * best_ex);
        }
        base
    }

    pub fn score_embedding(
        emb: &[f32],
        profiles: &HashMap<String, SpeakerProfile>,
        min_sim: f64,
        margin: f64,
    ) -> CueMatch {
        let mut scored: Vec<(f64, &SpeakerProfile)> = profiles
            .values()
            .map(|p| (Self::score_against_profile(emb, p), p))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let Some(&(top_score, top_prof)) = scored.first() else {
            return CueMatch {
                speaker: None,
                speaker_slug: None,
                score: 0.0,
                margin: 0.0,
                runner_up: None,
            };
        };
        let (second_score, second_prof) = scored
            .get(1)
            .map_or((-1.0, None), |&(sc, p)| (sc, Some(p)));
        let gap = top_score - second_score;

        let standard_match = top_score >= min_sim && (second_prof.is_none() || gap >= margin);
        let high_margin_floor = (min_sim - 0.10).max(0.35);
        let high_margin_gap = (margin * 2.5).max(0.10);
        let high_margin_match =
            second_prof.is_some() && top_score >= high_margin_floor && gap >= high_margin_gap;

        if standard_match || high_margin_match {
            CueMatch {
                speaker: Some(top_prof.actor.clone()),
                speaker_slug: Some(top_prof.slug.clone()),
                score: round3(top_score),
                margin: round3(gap),
                runner_up: second_prof.map(|p| p.actor.clone()),
            }
        } else {
            CueMatch {
                speaker: None,
                speaker_slug: None,
                score: round3(top_score),
                margin: round3(gap),
                runner_up: Some(top_prof.actor.clone()),
            }
        }
    }

    fn slice_pcm(audio: &[f32], start_sec: f64, end_sec: f64) -> &[f32] {
        let i0 = ((start_sec * SAMPLE_RATE as f64).round() as usize).min(audio.len());
        let i1 = ((end_sec * SAMPLE_RATE as f64).round() as usize)
            .min(audio.len())
            .max(i0);
        &audio[i0..i1]
    }

    fn extract_subwindow_embeddings(
        &self,
        audio_16k: &[f32],
        start_sec: f64,
        end_sec: f64,
    ) -> Vec<Vec<f32>> {
        let dur = end_sec - start_sec;
        let mut sub_embs = Vec::new();
        if dur <= 2.2 {
            if let Some(emb) =
                self.embed_pcm_16k(Self::slice_pcm(audio_16k, start_sec, end_sec), MIN_EMBED_SECONDS)
            {
                sub_embs.push(emb);
            }
            return sub_embs;
        }
        let mut t = start_sec;
        while t < end_sec - 0.45 {
            let w_end = (t + 1.4).min(end_sec);
            if let Some(emb) =
                self.embed_pcm_16k(Self::slice_pcm(audio_16k, t, w_end), MIN_EMBED_SECONDS)
            {
                sub_embs.push(emb);
            }
            if w_end >= end_sec {
                break;
            }
            t += 0.6;
        }
        sub_embs
    }

    fn try_split_merged_cue(
     &self,
     audio: &[f32],
     item: &TranscriptCue,
     profiles: &HashMap<String, SpeakerProfile>,
     whole_score: f64,
     opts: &IdentifyOptions,
     depth: usize,
	) -> Option<Vec<TranscriptCue>> {
     if depth >= 2 || profiles.len() < 2 {
         return None;
     }
     let total_audio_sec = audio.len() as f64 / SAMPLE_RATE as f64;
     let s = item.start.max(0.0);
     let e = item.end.min(total_audio_sec);
     if (e - s) < 1.6 {
         return None;
     }
     let split_min_sim = (opts.min_sim - 0.08).max(0.35);

     // Mode A: Exact word-boundary split when word timestamps are present
     if let Some(ref words) = item.words
         && words.len() >= 4
     {
         let mut cands: Vec<(f64, usize)> = Vec::new();
         for k in 0..words.len() - 1 {
             let l_end = words[k].1.min(e);
             let r_start = words[k + 1].0.max(s);
             if (l_end - s) < 0.50 || (e - r_start) < 0.50 {
                 continue;
             }
             let gap = (r_start - l_end).max(0.0);
             let w_txt = words[k].2.trim();
             let punct_bonus = if sentence_end_re().is_match(w_txt) {
                 0.6
             } else if w_txt.ends_with(',') {
                 0.25
             } else {
                 0.0
             };
             cands.push((gap + punct_bonus, k));
         }
         if cands.is_empty() {
             return None;
         }
         cands.sort_by(|a, b| b.0.total_cmp(&a.0));

         let mut best: Option<SplitCandidate> = None;
         let mut best_gain = 0.04;
         for &(_, k) in cands.iter().take(6) {
             let l_end = words[k].1.min(e);
             let r_start = words[k + 1].0.max(s);
             let Some(emb_l) =
                 self.embed_pcm_16k(Self::slice_pcm(audio, s, l_end), MIN_EMBED_SECONDS)
             else {
                 continue;
             };
             let Some(emb_r) =
                 self.embed_pcm_16k(Self::slice_pcm(audio, r_start, e), MIN_EMBED_SECONDS)
             else {
                 continue;
             };
             if dot(&emb_l, &emb_r) > 0.55 {
                 continue;
             }
             let m_l = Self::score_embedding(&emb_l, profiles, split_min_sim, opts.margin);
             let m_r = Self::score_embedding(&emb_r, profiles, split_min_sim, opts.margin);
             if m_l.speaker_slug.is_none()
                 || m_r.speaker_slug.is_none()
                 || m_l.speaker_slug == m_r.speaker_slug
             {
                 continue;
             }
             let gain = 0.5 * (m_l.score + m_r.score) - whole_score;
             if gain > best_gain {
                 best_gain = gain;
                 best = Some(SplitCandidate {
                     idx: k,
                     left_end: l_end,
                     right_start: r_start,
                     m_l,
                     m_r,
                     emb_l,
                     emb_r,
                 });
             }
         }

         let SplitCandidate {
             idx: k,
             left_end: l_end,
             right_start: r_start,
             m_l,
             m_r,
             emb_l,
             emb_r,
         } = best?;
         let left_words = words[..=k].to_vec();
         let right_words = words[k + 1..].to_vec();
         let left_text: String = left_words.iter().map(|w| w.2.as_str()).collect();
         let right_text: String = right_words.iter().map(|w| w.2.as_str()).collect();
         let (lt, rt) = (left_text.trim(), right_text.trim());
         if lt.is_empty() || rt.is_empty() {
             return None;
         }

         let mut left_cue = item.clone();
         left_cue.start = round2(s);
         left_cue.end = round2(l_end);
         left_cue.text = lt.to_string();
         left_cue.words = Some(left_words);
         left_cue.speaker = m_l.speaker;
         left_cue.speaker_slug = m_l.speaker_slug;
         left_cue.speaker_sim = Some(m_l.score);
         left_cue.speaker_source = Some("split".to_string());
         left_cue.emb = Some(emb_l);

         let mut right_cue = item.clone();
         right_cue.time = Some(shift_hhmmss(item.time.as_deref(), r_start - s));
         right_cue.start = round2(r_start);
         right_cue.end = round2(e);
         right_cue.text = rt.to_string();
         right_cue.words = Some(right_words);
         right_cue.speaker = m_r.speaker;
         right_cue.speaker_slug = m_r.speaker_slug;
         right_cue.speaker_sim = Some(m_r.score);
         right_cue.speaker_source = Some("split".to_string());
         right_cue.emb = Some(emb_r);

         let mut out = Vec::new();
         for (part, score) in [(left_cue, m_l.score), (right_cue, m_r.score)] {
             if let Some(sub) = self.try_split_merged_cue(
                 audio,
                 &part,
                 profiles,
                 score,
                 opts,
                 depth + 1,
             ) {
                 out.extend(sub);
             } else {
                 out.push(part);
             }
         }
         return Some(out);
    }

     // Mode B: Sentence-boundary fallback when word timestamps are absent
     let sentences = split_sentences(&item.text);
     if sentences.len() < 2 || (e - s) < 2.2 {
         return None;
     }
     let total_chars: usize = sentences.iter().map(|sent| sent.chars().count()).sum();
     if total_chars == 0 {
         return None;
     }

     let mut best: Option<SplitCandidate> = None;
     let mut best_gain = 0.09;
     let mut char_acc = 0usize;
     for (k, sent) in sentences.iter().enumerate().take(sentences.len() - 1) {
         char_acc += sent.chars().count();
         let split_t = s + (e - s) * (char_acc as f64 / total_chars as f64);
         if (split_t - s) < 0.65 || (e - split_t) < 0.65 {
             continue;
         }
         let Some(emb_l) =
             self.embed_pcm_16k(Self::slice_pcm(audio, s, split_t), MIN_EMBED_SECONDS)
         else {
             continue;
         };
         let Some(emb_r) =
             self.embed_pcm_16k(Self::slice_pcm(audio, split_t, e), MIN_EMBED_SECONDS)
         else {
             continue;
         };
         if dot(&emb_l, &emb_r) > 0.52 {
             continue;
         }
         let m_l = Self::score_embedding(&emb_l, profiles, split_min_sim, opts.margin);
         let m_r = Self::score_embedding(&emb_r, profiles, split_min_sim, opts.margin);
         if m_l.speaker_slug.is_none()
             || m_r.speaker_slug.is_none()
             || m_l.speaker_slug == m_r.speaker_slug
         {
             continue;
         }
         let gain = 0.5 * (m_l.score + m_r.score) - whole_score;
         if gain > best_gain {
             best_gain = gain;
             best = Some(SplitCandidate {
                 idx: k,
                 left_end: split_t,
                 right_start: split_t,
                 m_l,
                 m_r,
                 emb_l,
                 emb_r,
             });
         }
     }

     let SplitCandidate {
         idx: k,
         left_end: split_t,
         m_l,
         m_r,
         emb_l,
         emb_r,
         ..
     } = best?;
     let mut left_cue = item.clone();
     left_cue.start = round2(s);
     left_cue.end = round2(split_t);
     left_cue.text = sentences[..=k].join(" ");
     left_cue.speaker = m_l.speaker;
     left_cue.speaker_slug = m_l.speaker_slug;
     left_cue.speaker_sim = Some(m_l.score);
     left_cue.speaker_source = Some("split".to_string());
     left_cue.emb = Some(emb_l);

     let mut right_cue = item.clone();
     right_cue.time = Some(shift_hhmmss(item.time.as_deref(), split_t - s));
     right_cue.start = round2(split_t);
     right_cue.end = round2(e);
     right_cue.text = sentences[k + 1..].join(" ");
     right_cue.speaker = m_r.speaker;
     right_cue.speaker_slug = m_r.speaker_slug;
     right_cue.speaker_sim = Some(m_r.score);
     right_cue.speaker_source = Some("split".to_string());
     right_cue.emb = Some(emb_r);

     Some(vec![left_cue, right_cue])
	}

    fn windowed_local_slugs(
        cues: &[TranscriptCue],
        idx: usize,
        profiles: &HashMap<String, SpeakerProfile>,
        prev_active_slugs: &HashSet<String>,
        prev_tail_slug: Option<&str>,
    ) -> HashSet<String> {
        let window_sec = 20.0;
        let scene_gap_sec = 6.0;
        let s = cues[idx].start;
        let e = cues[idx].end.max(s);
        let mut local = HashSet::new();

        let mut prev_s = s;
        let mut reached_chunk_start = true;
        for j in (0..idx).rev() {
            let ce = cues[j].end;
            let cs = cues[j].start.min(ce);
            if (prev_s - ce) >= scene_gap_sec || (s - ce) > window_sec {
                reached_chunk_start = false;
                break;
            }
            prev_s = cs;
            if let Some(ref sl) = cues[j].speaker_slug
                && profiles.contains_key(sl)
            {
                local.insert(sl.clone());
            }
        }

        let mut prev_e = e;
        for item in cues.iter().skip(idx + 1) {
            let cs = item.start;
            let ce = item.end.max(cs);
            if (cs - prev_e) >= scene_gap_sec || (cs - e) > window_sec {
                break;
            }
            prev_e = ce;
            if let Some(ref sl) = item.speaker_slug
                && profiles.contains_key(sl)
            {
                local.insert(sl.clone());
            }
        }

        if reached_chunk_start && prev_s < scene_gap_sec && s <= window_sec {
            let valid_prev: HashSet<String> = prev_active_slugs
                .iter()
                .filter(|sl| profiles.contains_key(*sl))
                .cloned()
                .collect();
            if !valid_prev.is_empty() && (local.is_empty() || local.iter().any(|x| valid_prev.contains(x)))
            {
                local.extend(valid_prev);
            }
            if let Some(pts) = prev_tail_slug
                && profiles.contains_key(pts)
                && s <= 4.0
                && (local.is_empty() || local.contains(pts))
            {
                local.insert(pts.to_string());
            }
        }
        local
    }

    fn extract_clamped_micro_embedding(
        &self,
        audio: &[f32],
        cues: &[TranscriptCue],
        idx: usize,
        min_seconds: f64,
    ) -> Option<Vec<f32>> {
        let total_audio_sec = audio.len() as f64 / SAMPLE_RATE as f64;
        let s = cues[idx].start.max(0.0);
        let e = cues[idx].end.min(total_audio_sec);
        if (e - s) < 0.15 {
            return None;
        }
        let prev_bound = if idx > 0 {
            let prev_e = cues[idx - 1].end;
            if s >= prev_e { (prev_e + s) * 0.5 } else { s }
        } else {
            0.0
        };
        let next_bound = if idx + 1 < cues.len() {
            let next_s = cues[idx + 1].start;
            if next_s >= e { (e + next_s) * 0.5 } else { e }
        } else {
            total_audio_sec
        };

        let pad_sec = 0.12;
        let es = if (e - s) < 0.65 {
            prev_bound.max(s - pad_sec)
        } else {
            s
        };
        let ee = if (e - s) < 0.65 {
            next_bound.min(e + pad_sec)
        } else {
            e
        };
        if (ee - es) < min_seconds {
            return None;
        }
        self.embed_pcm_16k(Self::slice_pcm(audio, es, ee), min_seconds)
    }

    /// Multi-pass speaker identification (Global -> Split -> Local/Session -> Micro/Context).
    pub fn identify_cues(
        &self,
        audio_16k: &[f32],
        mut cues: Vec<TranscriptCue>,
        opts: &IdentifyOptions,
    ) -> IdentifyOutput {
        for item in &mut cues {
            item.speaker = None;
            item.speaker_slug = None;
            item.speaker_sim = None;
            item.speaker_source = None;
            item.emb = None;
        }
        let profiles = self.load_profiles();
        if cues.is_empty() || profiles.is_empty() || audio_16k.is_empty() {
            return IdentifyOutput {
                cues,
                tail_session_centroids: HashMap::new(),
            };
        }

        let total_audio_sec = audio_16k.len() as f64 / SAMPLE_RATE as f64;
        let mut expanded: Vec<TranscriptCue> = Vec::with_capacity(cues.len());

        // Pass 1 + Pass 1b: Strict global scoring + merged multi-speaker cue splitting
        for mut item in cues {
            let s = item.start.max(0.0);
            let e = item.end.min(total_audio_sec);
            let dur = e - s;
            if dur < 0.55 {
                expanded.push(item);
                continue;
            }
            let sub_embs = self.extract_subwindow_embeddings(audio_16k, s, e);
            if sub_embs.is_empty() {
                expanded.push(item);
                continue;
            }

            let mean_emb = mean_l2(&sub_embs);
            let mut best = Self::score_embedding(&mean_emb, &profiles, opts.min_sim, opts.margin);
            let mut sub_disagree = false;

            if sub_embs.len() > 1 {
                let loose_sim = (opts.min_sim - 0.05).max(0.38);
                let sub_slugs: HashSet<String> = sub_embs
                    .iter()
                    .filter_map(|em| {
                        Self::score_embedding(em, &profiles, loose_sim, opts.margin).speaker_slug
                    })
                    .collect();
                sub_disagree = sub_slugs.len() >= 2;
                if best.speaker.is_none() && !sub_disagree {
                    let hits: Vec<CueMatch> = sub_embs
                        .iter()
                        .map(|em| Self::score_embedding(em, &profiles, opts.min_sim, opts.margin))
                        .filter(|m| m.speaker_slug.is_some())
                        .collect();
                    if !hits.is_empty() {
                        let mut counts: HashMap<&str, usize> = HashMap::new();
                        for h in &hits {
                            *counts.entry(h.speaker_slug.as_deref().unwrap()).or_insert(0) += 1;
                        }
                        let min_votes = sub_embs.len().div_ceil(2).max(2);
                        let top_votes = *counts.values().max().unwrap_or(&0);
                        let top_slugs: Vec<&str> = counts
                            .iter()
                            .filter(|&(_, &cnt)| cnt == top_votes)
                            .map(|(&sl, _)| sl)
                            .collect();
                        if top_votes >= min_votes && top_slugs.len() == 1 {
                            let winner = top_slugs[0].to_string();
                            if let Some(best_hit) = hits
                                .into_iter()
                                .filter(|h| h.speaker_slug.as_deref() == Some(winner.as_str()))
                                .max_by(|a, b| a.score.total_cmp(&b.score))
                            {
                                best = best_hit;
                            }
                        }
                    }
                }
            }

            let should_try_split = dur >= 1.6
                && (sub_disagree || best.speaker.is_none() || best.score < opts.min_sim + 0.10);
            if should_try_split
             && let Some(parts) = self.try_split_merged_cue(
                 audio_16k,
                 &item,
                 &profiles,
                 best.score,
                 opts,
                 0,
             )
         {
             expanded.extend(parts);
             continue;
         }

            item.emb = Some(mean_emb);
            if let (Some(spk), Some(slug)) = (best.speaker, best.speaker_slug) {
                item.speaker = Some(spk);
                item.speaker_slug = Some(slug);
                item.speaker_sim = Some(best.score);
                item.speaker_source = Some("global".to_string());
            }
            expanded.push(item);
        }

        // Build in-scene session centroids from confirmed Pass 1 / Split cues (+ decayed prev chunk)
        let mut session_embs: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        for (sl, vec) in &opts.prev_session_centroids {
            if profiles.contains_key(sl) && !vec.is_empty() {
                let decayed: Vec<f32> = l2_normalize(vec).into_iter().map(|v| v * 0.70).collect();
                session_embs.entry(sl.clone()).or_default().push(decayed);
            }
        }
        for item in &expanded {
            if let (Some(sl), Some(emb)) = (&item.speaker_slug, &item.emb)
                && profiles.contains_key(sl)
            {
                session_embs.entry(sl.clone()).or_default().push(emb.clone());
            }
        }
        let session_centroids: HashMap<String, Vec<f32>> = session_embs
            .into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(sl, v)| (sl, mean_l2(&v)))
            .collect();

        if !opts.local_rescue {
            for item in &mut expanded {
                item.emb = None;
            }
            return IdentifyOutput {
                cues: expanded,
                tail_session_centroids: session_centroids,
            };
        }

        // Pass 2: Time-windowed local cast + in-scene session-centroid rescue (>= 0.35s)
        let local_min_sim = (opts.min_sim - 0.17).max(0.26);
        let local_margin = opts.margin.max(0.05);
        let outsider_floor = (opts.min_sim - 0.06).max(0.38);

        for idx in 0..expanded.len() {
            if expanded[idx].speaker_slug.is_some() {
                continue;
            }
            let s = expanded[idx].start.max(0.0);
            let e = expanded[idx].end.min(total_audio_sec);
            if (e - s) < 0.35 {
                continue;
            }
            let local_slugs = Self::windowed_local_slugs(
                &expanded,
                idx,
                &profiles,
                &opts.prev_active_slugs,
                opts.prev_tail_slug.as_deref(),
            );
            if !(1..=5).contains(&local_slugs.len()) {
                continue;
            }

            let emb = if let Some(ref existing) = expanded[idx].emb {
                existing.clone()
            } else {
                let Some(e_vec) =
                    self.extract_clamped_micro_embedding(audio_16k, &expanded, idx, 0.35)
                else {
                    continue;
                };
                expanded[idx].emb = Some(e_vec.clone());
                e_vec
            };

            let static_scores: HashMap<&str, f64> = profiles
                .iter()
                .map(|(sl, p)| (sl.as_str(), Self::score_against_profile(&emb, p)))
                .collect();

            let mut local_ranked: Vec<(f64, f64, &SpeakerProfile)> = local_slugs
                .iter()
                .map(|sl| {
                    let st = static_scores[sl.as_str()];
                    let blend = match session_centroids.get(sl) {
                        Some(sc) if sc.len() == emb.len() => 0.55 * st + 0.45 * dot(&emb, sc),
                        _ => st,
                    };
                    (blend, st, &profiles[sl])
                })
                .collect();
            local_ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

            let (top_blend, top_static, top_prof) = local_ranked[0];
            let outside_top = static_scores
                .iter()
                .filter(|&(&sl, _)| !local_slugs.contains(sl))
                .map(|(_, &sc)| sc)
                .fold(-1.0_f64, f64::max);

            let matched = if local_ranked.len() == 1 {
                top_blend >= local_min_sim
                    && top_static >= outside_top
                    && (top_static - outside_top) >= local_margin
            } else {
                let second_blend = local_ranked[1].0;
                let genuine_outsider =
                    outside_top >= outsider_floor && (outside_top - top_static) > 0.05;
                top_blend >= local_min_sim
                    && (top_blend - second_blend) >= local_margin
                    && !genuine_outsider
            };

            if matched {
                expanded[idx].speaker = Some(top_prof.actor.clone());
                expanded[idx].speaker_slug = Some(top_prof.slug.clone());
                expanded[idx].speaker_sim = Some(round3(top_blend));
                expanded[idx].speaker_source = Some("local".to_string());
            }
        }

        // Pass 3: Tiny < 1.2s backchannels & conversational turn-context rescue
        for idx in 0..expanded.len() {
            if expanded[idx].speaker_slug.is_some() {
                continue;
            }
            let s = expanded[idx].start.max(0.0);
            let e = expanded[idx].end.min(total_audio_sec);
            let dur = e - s;
            if dur > 1.2 {
                continue;
            }
            let local_slugs = Self::windowed_local_slugs(
                &expanded,
                idx,
                &profiles,
                &opts.prev_active_slugs,
                opts.prev_tail_slug.as_deref(),
            );
            if !(1..=2).contains(&local_slugs.len()) {
                continue;
            }

            let emb = expanded[idx].emb.clone().or_else(|| {
                if dur >= 0.15 {
                    self.extract_clamped_micro_embedding(
                        audio_16k,
                        &expanded,
                        idx,
                        MIN_MICRO_EMBED_SECONDS,
                    )
                } else {
                    None
                }
            });

            let is_backchannel = backchannel_re().is_match(expanded[idx].text.trim());
            let prev_slug = if idx > 0 {
                expanded[idx - 1].speaker_slug.clone()
            } else {
                opts.prev_tail_slug.clone()
            };
            let prev_gap = if idx > 0 { s - expanded[idx - 1].end } else { s };
            let next_slug = if idx + 1 < expanded.len() {
                expanded[idx + 1].speaker_slug.clone()
            } else {
                None
            };
            let next_gap = if idx + 1 < expanded.len() {
                expanded[idx + 1].start - e
            } else {
                99.0
            };

            if let Some(ref emb_vec) = emb
                && local_slugs.len() == 2
            {
                let static_scores: HashMap<&str, f64> = profiles
                    .iter()
                    .map(|(sl, p)| (sl.as_str(), Self::score_against_profile(emb_vec, p)))
                    .collect();
                let outside_top = static_scores
                    .iter()
                    .filter(|&(&sl, _)| !local_slugs.contains(sl))
                    .map(|(_, &sc)| sc)
                    .fold(-1.0_f64, f64::max);

                let micro_score = |sl: &str| -> f64 {
                    let st = static_scores[sl];
                    match session_centroids.get(sl) {
                        Some(sc) if sc.len() == emb_vec.len() => 0.50 * st + 0.50 * dot(emb_vec, sc),
                        _ => st,
                    }
                };

                let mut ranked: Vec<(f64, &SpeakerProfile)> = local_slugs
                    .iter()
                    .map(|sl| (micro_score(sl), &profiles[sl]))
                    .collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

                let (top_sc, top_p) = ranked[0];
                let sec_sc = ranked[1].0;
                if top_sc >= 0.22 && (top_sc - sec_sc) >= 0.05 && outside_top < 0.42 {
                    expanded[idx].speaker = Some(top_p.actor.clone());
                    expanded[idx].speaker_slug = Some(top_p.slug.clone());
                    expanded[idx].speaker_sim = Some(round3(top_sc));
                    expanded[idx].speaker_source = Some("micro".to_string());
                    continue;
                }

                if is_backchannel
                    && let Some(ref ps) = prev_slug
                    && local_slugs.contains(ps)
                    && prev_slug == next_slug
                    && prev_gap <= 1.2
                    && next_gap <= 1.2
                    && let Some(other_slug) = local_slugs.iter().find(|&sl| sl != ps)
                {
                    let sc_other = micro_score(other_slug);
                    let sc_same = micro_score(ps);
                    if sc_other >= 0.18 && (sc_other - sc_same) >= 0.03 && outside_top < 0.42 {
                        let other_p = &profiles[other_slug];
                        expanded[idx].speaker = Some(other_p.actor.clone());
                        expanded[idx].speaker_slug = Some(other_p.slug.clone());
                        expanded[idx].speaker_sim = Some(round3(sc_other));
                        expanded[idx].speaker_source = Some("micro".to_string());
                        continue;
                    }
                }
            }

            // Contextual fallback for tiny/unembeddable monologue continuations
            let gap_limit = if local_slugs.len() == 1 { 1.5 } else { 0.8 };
            if let Some(ref ps) = prev_slug
                && local_slugs.contains(ps)
                && prev_slug == next_slug
                && prev_gap <= gap_limit
                && next_gap <= gap_limit
                && (local_slugs.len() == 1 || !is_backchannel)
            {
                let mut contradicted = false;
                if let Some(ref emb_vec) = emb {
                    let same_sc = Self::score_against_profile(emb_vec, &profiles[ps]);
                    let best_other = profiles
                        .iter()
                        .filter(|(sl, _)| *sl != ps)
                        .map(|(_, p)| Self::score_against_profile(emb_vec, p))
                        .fold(-1.0_f64, f64::max);
                    if best_other >= 0.35 && (best_other - same_sc) >= 0.06 {
                        contradicted = true;
                    }
                }
                if !contradicted {
                    let prof = &profiles[ps];
                    expanded[idx].speaker = Some(prof.actor.clone());
                    expanded[idx].speaker_slug = Some(prof.slug.clone());
                    expanded[idx].speaker_sim = None;
                    expanded[idx].speaker_source = Some("context".to_string());
                }
            }
        }

        // Export tail session centroids from the last 25 seconds of high-confidence cues
        let tail_cutoff = (total_audio_sec - 25.0).max(0.0);
        let mut tail_embs: HashMap<String, Vec<Vec<f32>>> = HashMap::new();
        for item in &expanded {
            if let (Some(sl), Some(emb)) = (&item.speaker_slug, &item.emb)
                && profiles.contains_key(sl)
                && item.end >= tail_cutoff
            {
                let src = item.speaker_source.as_deref().unwrap_or("");
                let strong = matches!(src, "global" | "split")
                    || (src == "local" && item.speaker_sim.unwrap_or(0.0) >= 0.40);
                if strong {
                    tail_embs.entry(sl.clone()).or_default().push(emb.clone());
                }
            }
        }
        let tail_session_centroids: HashMap<String, Vec<f32>> = tail_embs
            .into_iter()
            .map(|(sl, v)| (sl, mean_l2(&v)))
            .collect();

        for item in &mut expanded {
            item.emb = None;
        }

        IdentifyOutput {
            cues: expanded,
            tail_session_centroids,
        }
    }

    /// Atomically saves a WAV + JSON sample and rebuilds `voiceprint.npy` + `actor.json`.
    pub fn enroll_from_pcm(&self, req: &EnrollRequest<'_>) -> Result<Value> {
        let clean_actor = req.actor.trim();
        if clean_actor.is_empty() {
            bail!("Actor name must not be empty.");
        }
        if req.end_sec <= req.start_sec {
            bail!("end_sec must be greater than start_sec.");
        }

        let total_sec = req.audio_16k.len() as f64 / SAMPLE_RATE as f64;
        let s0 = req.start_sec.clamp(0.0, total_sec);
        let s1 = req.end_sec.clamp(s0, total_sec);
        if (s1 - s0) < MIN_EMBED_SECONDS {
            bail!("Selected audio range is shorter than {MIN_EMBED_SECONDS:.2}s.");
        }

        let sl = Self::slice_pcm(req.audio_16k, s0, s1);
        let sub_embs = self.extract_subwindow_embeddings(req.audio_16k, s0, s1);
        if sub_embs.is_empty() {
            bail!("Could not extract valid speaker embedding from selection (silence or too short).");
        }

        let prelim_seg = mean_l2(&sub_embs);
        let seg_inliers: Vec<Vec<f32>> = sub_embs
            .iter()
            .filter(|e| dot(e, &prelim_seg) >= 0.40)
            .cloned()
            .collect();
        let seg_used = if seg_inliers.is_empty() {
            sub_embs
        } else {
            seg_inliers
        };
        let emb = mean_l2(&seg_used);
        let seg_consistency =
            seg_used.iter().map(|e| dot(e, &emb)).sum::<f64>() / seg_used.len() as f64;

        let a_slug = slugify_actor(clean_actor);
        let actor_dir = self.voiceprints_dir.join(&a_slug);
        let samples_dir = actor_dir.join("samples");
        let stamp = Utc::now().format("%Y%m%dT%H%M%SZ");
        let stem_raw = Path::new(req.chunk_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("chunk");
        let safe_stem = stem_clean_re().replace_all(stem_raw, "_");
        let safe_stem = if safe_stem.is_empty() {
            "chunk"
        } else {
            safe_stem.as_ref()
        };
        let rand6 = &Uuid::new_v4().simple().to_string()[..6];
        let sample_id = format!("{stamp}_{safe_stem}_{s0:.2}_{s1:.2}_{rand6}");
        let wav_path = samples_dir.join(format!("{sample_id}.wav"));
        let json_path = samples_dir.join(format!("{sample_id}.json"));
        let now_iso = utc_now_iso();

        let _io_guard = self
            .io_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("io_lock poisoned"))?;

        let actor_json_path = actor_dir.join("actor.json");
        let mut existing_shows: Vec<String> = Vec::new();
        let mut existing_shows_lower: HashSet<String> = HashSet::new();
        if let Ok(prev_txt) = fs::read_to_string(&actor_json_path)
            && let Ok(prev_meta) = serde_json::from_str::<Value>(&prev_txt)
            && let Some(shows) = prev_meta.get("shows").and_then(Value::as_array)
        {
            for sh in shows {
                if let Some(s) = sh.as_str().map(str::trim).filter(|s| !s.is_empty())
                    && existing_shows_lower.insert(s.to_lowercase())
                {
                    existing_shows.push(s.to_string());
                }
            }
        }

        let sha256 = atomic_write_wav_16k(&wav_path, sl, SAMPLE_RATE as u32)?;
        let dur_sec = round2(sl.len() as f64 / SAMPLE_RATE as f64);
        let mut rec = json!({
            "sampleId": sample_id,
            "actor": clean_actor,
            "actorSlug": a_slug,
            "seriesTitle": req.series_title,
            "episodeId": req.chunk_name,
            "startSec": round2(s0),
            "endSec": round2(s1),
            "durationSec": dur_sec,
            "text": req.text.trim(),
            "sampleRate": SAMPLE_RATE,
            "speechSecUsed": dur_sec,
            "windowCount": seg_used.len(),
            "consistencyScore": round4(seg_consistency),
            "model": self.embedder.model_name(),
            "source": "stream_parser_enroll",
            "audioFile": format!("samples/{sample_id}.wav"),
            "audioSha256": sha256,
            "createdAt": now_iso,
            "embedding": emb.iter().map(|&x| round6(x)).collect::<Vec<f64>>(),
        });
        if let Some(rf) = req.reassigned_from.map(str::trim).filter(|s| !s.is_empty()) {
            rec["reassignedFrom"] = Value::String(rf.to_string());
        }
        atomic_write_text(&json_path, &serde_json::to_string_pretty(&rec)?)?;

        let manifest = self.rebuild_actor_manifest_locked(
            &actor_dir,
            clean_actor,
            &a_slug,
            existing_shows,
            existing_shows_lower,
            Some(req.series_title),
        )?;
        self.invalidate_cache();
        Ok(manifest)
    }

    pub fn rebuild_actor_manifest(&self, actor: &str, slug: &str) -> Result<Option<Value>> {
        let _io_guard = self
            .io_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("io_lock poisoned"))?;
        let actor_dir = self.voiceprints_dir.join(slug);
        let samples_dir = actor_dir.join("samples");
        let has_samples = samples_dir.is_dir()
            && fs::read_dir(&samples_dir)
                .ok()
                .is_some_and(|mut rd| rd.any(|e| e.ok().is_some_and(|f| f.path().extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))));
        if !has_samples {
            let _ = fs::remove_file(actor_dir.join("voiceprint.npy"));
            let _ = fs::remove_file(actor_dir.join("actor.json"));
            self.invalidate_cache();
            return Ok(None);
        }
        let manifest = self.rebuild_actor_manifest_locked(
            &actor_dir,
            actor,
            slug,
            Vec::new(),
            HashSet::new(),
            None,
        )?;
        self.invalidate_cache();
        Ok(Some(manifest))
    }

    fn rebuild_actor_manifest_locked(
        &self,
        actor_dir: &Path,
        fallback_actor: &str,
        slug: &str,
        mut shows_list: Vec<String>,
        mut shows_lower: HashSet<String>,
        extra_show: Option<&str>,
    ) -> Result<Value> {
        let samples_dir = actor_dir.join("samples");
        let mut jfs: Vec<PathBuf> = fs::read_dir(&samples_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
            .collect();
        jfs.sort();

        let mut embs: Vec<Vec<f32>> = Vec::new();
        let mut summaries: Vec<Value> = Vec::new();
        let mut total_speech = 0.0_f64;
        let mut total_windows = 0usize;
        let mut actor_name = fallback_actor.to_string();
        let mut model_name = self.embedder.model_name().to_string();

        for jf in jfs {
            let Ok(txt) = fs::read_to_string(&jf) else {
                continue;
            };
            let Ok(mut d) = serde_json::from_str::<Value>(&txt) else {
                continue;
            };
            let Some(arr) = d.get("embedding").and_then(Value::as_array) else {
                continue;
            };
            if arr.len() < 32 {
                continue;
            }
            let raw: Vec<f32> = arr
                .iter()
                .filter_map(Value::as_f64)
                .map(|x| x as f32)
                .collect();
            if raw.len() != arr.len() {
                continue;
            }
            let vec = l2_normalize(&raw);
            if !vec.iter().all(|v| v.is_finite()) {
                continue;
            }
            if !embs.is_empty() && vec.len() != embs[0].len() {
                continue;
            }
            embs.push(vec);
            if let Some(a) = d.get("actor").and_then(Value::as_str).filter(|s| !s.trim().is_empty())
            {
                actor_name = a.to_string();
            }
            if let Some(m) = d.get("model").and_then(Value::as_str).filter(|s| !s.trim().is_empty())
            {
                model_name = m.to_string();
            }
            total_speech += d
                .get("speechSecUsed")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            total_windows += d
                .get("windowCount")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(1);
            if let Some(sh) = d
                .get("seriesTitle")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && shows_lower.insert(sh.to_lowercase())
            {
                shows_list.push(sh.to_string());
            }
            if let Some(obj) = d.as_object_mut() {
                obj.remove("embedding");
            }
            summaries.push(d);
        }

        if let Some(sh) = extra_show.map(str::trim).filter(|s| !s.is_empty())
            && shows_lower.insert(sh.to_lowercase())
        {
            shows_list.push(sh.to_string());
        }

        if embs.is_empty() {
            bail!("no valid sample embeddings found in {}", samples_dir.display());
        }

        let prelim = mean_l2(&embs);
        let inliers: Vec<Vec<f32>> = embs
            .iter()
            .filter(|e| dot(e, &prelim) >= 0.35)
            .cloned()
            .collect();
        let used = if inliers.is_empty() { embs } else { inliers };
        let centroid = mean_l2(&used);
        let consistency =
            used.iter().map(|e| dot(e, &centroid)).sum::<f64>() / used.len() as f64;

        atomic_write_npy_f32_1d(&actor_dir.join("voiceprint.npy"), &centroid)?;

        let manifest = json!({
            "schemaVersion": 1,
            "actor": actor_name,
            "actorSlug": slug,
            "model": model_name,
            "embeddingDim": centroid.len(),
            "sampleCount": summaries.len(),
            "embeddingWindows": total_windows,
            "speechSecUsed": round2(total_speech),
            "consistencyScore": round4(consistency),
            "shows": shows_list,
            "centroid": centroid.iter().map(|&x| round6(x)).collect::<Vec<f64>>(),
            "samples": summaries,
            "updatedAt": utc_now_iso(),
        });
        atomic_write_text(
            &actor_dir.join("actor.json"),
            &serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(manifest)
    }
}