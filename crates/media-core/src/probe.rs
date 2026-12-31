use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use serde_json::Value;

use crate::{NVENC_LEVEL, NVENC_PROFILE, resolve_ffprobe_bin};

const MAX_CACHE_ENTRIES: usize = 512;

type FileKey = (PathBuf, u64, u128);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VideoSig {
    pub codec_name: Option<String>,
    pub profile: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub r_frame_rate: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AudioSig {
    pub codec_name: Option<String>,
    pub sample_rate: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StreamSignature {
    pub video: Option<VideoSig>,
    pub audio: Option<AudioSig>,
}

#[derive(Debug, Clone)]
pub struct NvencStreamSpec {
    pub v_codec: Option<String>,
    pub profile: Option<String>,
    pub level: Option<i32>,
    pub pix_fmt: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub r_frame_rate: Option<String>,
    pub avg_fps: Option<f64>,
    pub v_time_base: Option<String>,
    pub refs: Option<i32>,
    pub has_b_frames: Option<i32>,
    pub color: (
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    ),
    pub v_extradata: String,
    pub v_dur: Option<f64>,
    pub a_codec: Option<String>,
    pub a_rate: Option<u32>,
    pub a_channels: Option<u32>,
    pub a_extradata: String,
    pub a_dur: Option<f64>,
}

fn duration_cache() -> &'static Mutex<HashMap<FileKey, Option<f64>>> {
    static C: OnceLock<Mutex<HashMap<FileKey, Option<f64>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_sig_cache() -> &'static Mutex<HashMap<FileKey, StreamSignature>> {
    static C: OnceLock<Mutex<HashMap<FileKey, StreamSignature>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn keyframe_cache() -> &'static Mutex<HashMap<FileKey, Vec<f64>>> {
    static C: OnceLock<Mutex<HashMap<FileKey, Vec<f64>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn nvenc_spec_cache() -> &'static Mutex<HashMap<FileKey, NvencStreamSpec>> {
    static C: OnceLock<Mutex<HashMap<FileKey, NvencStreamSpec>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn file_cache_key(path: &Path) -> Option<FileKey> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Some((canon, meta.len(), mtime))
}

fn cache_insert<V>(map: &mut HashMap<FileKey, V>, key: FileKey, val: V) {
    if map.len() >= MAX_CACHE_ENTRIES {
        map.clear();
    }
    map.insert(key, val);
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

/// Pure-Rust MP4 `moov -> mvhd` duration reader (microseconds per file, zero process spawn).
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

fn probe_media_duration_raw(media_path: &Path) -> Option<f64> {
    if let Some(d) = probe_mp4_mvhd_duration(media_path)
        && d.is_finite()
        && d > 0.0
    {
        return Some(d);
    }
    let mut cmd = Command::new(resolve_ffprobe_bin());
    apply_hidden_flags(&mut cmd);
    let out = cmd
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(media_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    if val.is_finite() {
        Some(val.max(0.0))
    } else {
        None
    }
}

pub fn probe_media_duration(media_path: &Path, default_sec: f64) -> f64 {
    probe_media_duration_raw(media_path).unwrap_or(default_sec)
}

pub fn probe_media_duration_cached(media_path: &Path, default_sec: f64) -> f64 {
    let Some(key) = file_cache_key(media_path) else {
        return probe_media_duration(media_path, default_sec);
    };
    if let Ok(guard) = duration_cache().lock()
        && let Some(cached) = guard.get(&key)
    {
        return cached.unwrap_or(default_sec);
    }
    let dur = probe_media_duration_raw(media_path);
    if let Ok(mut guard) = duration_cache().lock() {
        cache_insert(&mut guard, key, dur);
    }
    dur.unwrap_or(default_sec)
}

pub fn probe_audio_sample_rate(mp4_path: &Path, default_rate: u32) -> u32 {
    let mut cmd = Command::new(resolve_ffprobe_bin());
    apply_hidden_flags(&mut cmd);
    let Ok(out) = cmd
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(mp4_path)
        .output()
    else {
        return default_rate;
    };
    if !out.status.success() {
        return default_rate;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u32>()
        .ok()
        .map(|r| r.max(8_000))
        .unwrap_or(default_rate)
}

/// Returns sorted unique rounded keyframe intervals (in seconds) for video stream 0.
/// Returns empty when fewer than 2 keyframes exist or the first keyframe is delayed > 0.5s.
pub fn probe_keyframe_deltas(mp4_path: &Path) -> Vec<f64> {
    let mut cmd = Command::new(resolve_ffprobe_bin());
    apply_hidden_flags(&mut cmd);
    let Ok(out) = cmd
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,flags",
            "-of",
            "csv=print_section=0",
        ])
        .arg(mp4_path)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let mut kf_times = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut parts = line.trim().split(',');
        let (Some(pts_s), Some(flags_s)) = (parts.next(), parts.next()) else {
            continue;
        };
        if flags_s.contains('K')
            && !pts_s.is_empty()
            && pts_s != "N/A"
            && let Ok(t) = pts_s.parse::<f64>()
            && t.is_finite()
        {
            kf_times.push(t);
        }
    }
    if kf_times.len() < 2 {
        return Vec::new();
    }
    kf_times.sort_by(f64::total_cmp);
    if kf_times[0] > 0.5 {
        return Vec::new();
    }
    let mut deltas: Vec<f64> = kf_times
        .windows(2)
        .map(|w| ((w[1] - w[0]) * 100.0).round() / 100.0)
        .collect();
    deltas.sort_by(f64::total_cmp);
    deltas.dedup();
    deltas
}

pub fn probe_keyframe_deltas_cached(mp4_path: &Path) -> Vec<f64> {
    let Some(key) = file_cache_key(mp4_path) else {
        return Vec::new();
    };
    if let Ok(guard) = keyframe_cache().lock()
        && let Some(cached) = guard.get(&key)
    {
        return cached.clone();
    }
    let deltas = probe_keyframe_deltas(mp4_path);
    if let Ok(mut guard) = keyframe_cache().lock() {
        cache_insert(&mut guard, key, deltas.clone());
    }
    deltas
}

fn json_u32(v: Option<&Value>) -> Option<u32> {
    let v = v?;
    v.as_u64()
        .and_then(|u| u32::try_from(u).ok())
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

fn json_i32(v: Option<&Value>) -> Option<i32> {
    let v = v?;
    v.as_i64()
        .and_then(|i| i32::try_from(i).ok())
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

fn json_f64(v: Option<&Value>) -> Option<f64> {
    let v = v?;
    let val = v
        .as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))?;
    val.is_finite().then_some(val)
}

fn json_str(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).map(String::from)
}

fn parse_rate(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if s.is_empty() || s == "0/0" || s == "N/A" {
        return None;
    }
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num: f64 = num_s.parse().ok()?;
        let den: f64 = den_s.parse().ok()?;
        if den == 0.0 || !num.is_finite() || !den.is_finite() {
            return None;
        }
        return Some(num / den);
    }
    let v: f64 = s.parse().ok()?;
    v.is_finite().then_some(v)
}

pub fn probe_stream_signature(mp4_path: &Path) -> Option<StreamSignature> {
    let mut cmd = Command::new(resolve_ffprobe_bin());
    apply_hidden_flags(&mut cmd);
    let out = cmd
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,profile,width,height,r_frame_rate,sample_rate",
            "-of",
            "json",
        ])
        .arg(mp4_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let info: Value = serde_json::from_slice(&out.stdout).ok()?;
    let streams = info.get("streams").and_then(Value::as_array)?;

    let video = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
        .map(|s| VideoSig {
            codec_name: json_str(s.get("codec_name")),
            profile: json_str(s.get("profile")),
            width: json_u32(s.get("width")),
            height: json_u32(s.get("height")),
            r_frame_rate: json_str(s.get("r_frame_rate")),
        });
    let audio = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))
        .map(|s| AudioSig {
            codec_name: json_str(s.get("codec_name")),
            sample_rate: s
                .get("sample_rate")
                .and_then(|v| v.as_str().map(String::from).or_else(|| v.as_u64().map(|u| u.to_string()))),
        });

    Some(StreamSignature { video, audio })
}

pub fn probe_stream_signature_cached(mp4_path: &Path) -> Option<StreamSignature> {
    let key = file_cache_key(mp4_path)?;
    if let Ok(guard) = stream_sig_cache().lock()
        && let Some(cached) = guard.get(&key)
    {
        return Some(cached.clone());
    }
    let sig = probe_stream_signature(mp4_path)?;
    if let Ok(mut guard) = stream_sig_cache().lock() {
        cache_insert(&mut guard, key, sig.clone());
    }
    Some(sig)
}

/// Probes H.264/AAC container parameters plus raw `avcC` extradata for safe MP4 `-c copy`.
pub fn probe_nvenc_stream_spec(mp4_path: &Path) -> Option<NvencStreamSpec> {
    let mut cmd = Command::new(resolve_ffprobe_bin());
    apply_hidden_flags(&mut cmd);
    let out = cmd
        .args([
            "-v",
            "error",
            "-show_data",
            "-show_entries",
            "stream=codec_type,codec_name,profile,level,pix_fmt,width,height,\
             r_frame_rate,avg_frame_rate,time_base,refs,has_b_frames,\
             color_range,color_space,color_transfer,color_primaries,\
             sample_rate,channels,duration,extradata",
            "-of",
            "json",
        ])
        .arg(mp4_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let info: Value = serde_json::from_slice(&out.stdout).ok()?;
    let streams = info.get("streams").and_then(Value::as_array)?;
    let v = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))?;
    let a = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Value::as_str) == Some("audio"))?;

    Some(NvencStreamSpec {
        v_codec: json_str(v.get("codec_name")),
        profile: json_str(v.get("profile")),
        level: json_i32(v.get("level")),
        pix_fmt: json_str(v.get("pix_fmt")),
        width: json_u32(v.get("width")),
        height: json_u32(v.get("height")),
        r_frame_rate: json_str(v.get("r_frame_rate")),
        avg_fps: parse_rate(v.get("avg_frame_rate").and_then(Value::as_str)),
        v_time_base: json_str(v.get("time_base")),
        refs: json_i32(v.get("refs")),
        has_b_frames: json_i32(v.get("has_b_frames")),
        color: (
            json_str(v.get("color_range")),
            json_str(v.get("color_space")),
            json_str(v.get("color_transfer")),
            json_str(v.get("color_primaries")),
        ),
        v_extradata: v
            .get("extradata")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string(),
        v_dur: json_f64(v.get("duration")),
        a_codec: json_str(a.get("codec_name")),
        a_rate: json_u32(a.get("sample_rate")),
        a_channels: json_u32(a.get("channels")),
        a_extradata: a
            .get("extradata")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string(),
        a_dur: json_f64(a.get("duration")),
    })
}

pub fn probe_nvenc_stream_spec_cached(mp4_path: &Path) -> Option<NvencStreamSpec> {
    let key = file_cache_key(mp4_path)?;
    if let Ok(guard) = nvenc_spec_cache().lock()
        && let Some(cached) = guard.get(&key)
    {
        return Some(cached.clone());
    }
    let spec = probe_nvenc_stream_spec(mp4_path)?;
    if let Ok(mut guard) = nvenc_spec_cache().lock() {
        cache_insert(&mut guard, key, spec.clone());
    }
    Some(spec)
}

pub fn is_nvenc_passthrough_candidate(
    mp4_path: &Path,
    spec: Option<&NvencStreamSpec>,
    target_dims: (u32, u32),
    audio_rate: u32,
    max_av_skew_sec: f64,
) -> bool {
    let Some(sp) = spec else {
        return false;
    };
    let expected_profile = match NVENC_PROFILE {
        "baseline" => "Baseline",
        "main" => "Main",
        _ => "High",
    };
    let expected_level = (NVENC_LEVEL.parse::<f64>().unwrap_or(4.1) * 10.0).round() as i32;

    if sp.v_codec.as_deref() != Some("h264")
        || sp.profile.as_deref() != Some(expected_profile)
        || sp.level != Some(expected_level)
        || sp.pix_fmt.as_deref() != Some("yuv420p")
        || sp.width != Some(target_dims.0)
        || sp.height != Some(target_dims.1)
        || sp.r_frame_rate.as_deref() != Some("30/1")
        || sp.avg_fps.is_none_or(|fps| (fps - 30.0).abs() > 0.1)
        || sp.v_time_base.as_deref() != Some("1/15360")
        || !matches!(sp.refs, Some(1) | None)
        || !matches!(sp.has_b_frames, Some(0) | None)
        || sp.a_codec.as_deref() != Some("aac")
        || sp.a_rate != Some(audio_rate)
        || sp.a_channels != Some(2)
    {
        return false;
    }

    if let (Some(vd), Some(ad)) = (sp.v_dur, sp.a_dur)
        && (vd - ad).abs() > max_av_skew_sec
    {
        return false;
    }

    let deltas = probe_keyframe_deltas_cached(mp4_path);
    deltas
        .iter()
        .copied()
        .reduce(f64::max)
        .is_some_and(|mx| mx <= 1.05)
}

pub fn specs_avcc_compatible(
    cand: Option<&NvencStreamSpec>,
    ref_spec: Option<&NvencStreamSpec>,
    check_audio_extradata: bool,
) -> bool {
    let (Some(c), Some(r)) = (cand, ref_spec) else {
        return false;
    };
    if c.v_codec != r.v_codec
        || c.profile != r.profile
        || c.level != r.level
        || c.pix_fmt != r.pix_fmt
        || c.width != r.width
        || c.height != r.height
        || c.r_frame_rate != r.r_frame_rate
        || c.v_time_base != r.v_time_base
        || c.refs != r.refs
        || c.has_b_frames != r.has_b_frames
        || c.color != r.color
        || c.a_codec != r.a_codec
        || c.a_rate != r.a_rate
        || c.a_channels != r.a_channels
    {
        return false;
    }
    if c.v_extradata.is_empty() || r.v_extradata.is_empty() || c.v_extradata != r.v_extradata {
        return false;
    }
    if check_audio_extradata
        && !c.a_extradata.is_empty()
        && !r.a_extradata.is_empty()
        && c.a_extradata != r.a_extradata
    {
        return false;
    }
    true
}

/// True only when every MP4 shares identical codec params, time_base, color tags, and raw avcC.
pub fn batch_specs_copy_compatible(paths: &[PathBuf]) -> bool {
    if paths.len() < 2 {
        return true;
    }
    let Some(ref_spec) = probe_nvenc_stream_spec_cached(&paths[0]) else {
        return false;
    };
    paths[1..].iter().all(|p| {
        let cand = probe_nvenc_stream_spec_cached(p);
        specs_avcc_compatible(cand.as_ref(), Some(&ref_spec), true)
    })
}