use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use anyhow::{Result, bail};
use media_core::resolve_ffmpeg_ingest_bin;
use speaker_id::TranscriptCue;

pub const FILLER_CAM_W: usize = 64;
pub const FILLER_CAM_H: usize = 36;
pub const FILLER_CAM_PIXELS: usize = FILLER_CAM_W * FILLER_CAM_H;
pub const FILLER_CAM_FRAME_BYTES: usize = FILLER_CAM_PIXELS * 3;
pub const FILLER_CAM_P60_THRESHOLD: f64 = 20.0;
pub const FILLER_BRIDGE_GAP_SECONDS: f64 = 2.0;
pub const MIN_FILLER_CUT_SECONDS: f64 = 3.0;
pub const MIN_KEPT_MUTED_HOUSE_SECONDS: f64 = 4.0;

type TemplateSig = (PathBuf, Vec<(String, u128)>);

struct TemplateCache {
    sig: Option<TemplateSig>,
    templates: HashMap<String, Vec<f32>>,
}

fn template_cache() -> &'static Mutex<TemplateCache> {
    static C: OnceLock<Mutex<TemplateCache>> = OnceLock::new();
    C.get_or_init(|| {
        Mutex::new(TemplateCache {
            sig: None,
            templates: HashMap::new(),
        })
    })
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

/// Reads a flat little-endian `f32`, `f64`, or `u8` `.npy` array (supports 3D `(36, 64, 3)` templates).
pub fn read_npy_f32_flat(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("invalid .npy magic in {}", path.display());
    }
    let major = bytes[6];
    let (hdr_start, hdr_len) = match major {
        1 => (10usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("truncated .npy header in {}", path.display());
            }
            (
                12usize,
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            )
        }
        v => bail!("unsupported .npy version {v}"),
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        bail!("truncated .npy header in {}", path.display());
    }
    let header = String::from_utf8_lossy(&bytes[hdr_start..data_start]);
    let data = &bytes[data_start..];

    if header.contains("'<f4'") || header.contains("\"<f4\"") || header.contains("'|f4'") {
        let (chunks, _) = data.as_chunks::<4>();
        Ok(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
    } else if header.contains("'<f8'") || header.contains("\"<f8\"") {
        let (chunks, _) = data.as_chunks::<8>();
        Ok(chunks
            .iter()
            .map(|&b| f64::from_le_bytes(b) as f32)
            .collect())
    } else if header.contains("'|u1'") || header.contains("\"|u1\"") {
        Ok(data.iter().map(|&b| b as f32).collect())
    } else {
        bail!("unsupported .npy dtype in {}: {header}", path.display());
    }
}

/// Hot-reloads `filler_cams/*.npy` (`36x64x3`) templates whenever files change.
pub fn load_filler_templates(filler_dir: &Path) -> HashMap<String, Vec<f32>> {
    if !filler_dir.is_dir() {
        return HashMap::new();
    }
    let Ok(rd) = fs::read_dir(filler_dir) else {
        return HashMap::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy")))
        .collect();
    files.sort();

    let sig_entries: Vec<(String, u128)> = files
        .iter()
        .filter_map(|p| {
            let name = p.file_name()?.to_str()?.to_string();
            let mtime = fs::metadata(p)
                .ok()?
                .modified()
                .ok()?
                .duration_since(UNIX_EPOCH)
                .ok()?
                .as_nanos();
            Some((name, mtime))
        })
        .collect();
    let sig = (filler_dir.to_path_buf(), sig_entries);

    if let Ok(guard) = template_cache().lock()
        && guard.sig.as_ref() == Some(&sig)
    {
        return guard.templates.clone();
    }

    let mut loaded = HashMap::new();
    for p in files {
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        match read_npy_f32_flat(&p) {
            Ok(arr) if arr.len() == FILLER_CAM_FRAME_BYTES => {
                loaded.insert(stem.to_string(), arr);
            }
            Ok(_) => {}
            Err(e) => eprintln!("[FillerCam Warning] Could not load template {}: {e}", p.display()),
        }
    }

    if let Ok(mut guard) = template_cache().lock() {
        guard.sig = Some(sig);
        guard.templates = loaded.clone();
    }
    loaded
}

pub fn linear_percentile_f32(sorted: &[f32], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0] as f64;
    }
    let idx = (p.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo] as f64
    } else {
        let frac = idx - lo as f64;
        (sorted[lo] as f64) * (1.0 - frac) + (sorted[hi] as f64) * frac
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Scans `mp4_path` at 1 fps (`64x36` RGB) against `filler_cams/*.npy` using 60th-percentile error.
/// Returns `(filler_intervals, has_templates)`.
pub fn detect_filler_cam_intervals(
    mp4_path: &Path,
    filler_dir: &Path,
    total_dur: f64,
    threshold: f64,
) -> (Vec<(f64, f64, f64)>, bool) {
    let templates = load_filler_templates(filler_dir);
    if templates.is_empty() {
        return (Vec::new(), false);
    }

    let mut cmd = Command::new(resolve_ffmpeg_ingest_bin());
    apply_hidden_flags(&mut cmd);
    cmd.args([
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
    ])
    .arg(mp4_path)
    .args([
        "-an",
        "-vf",
        &format!("fps=1,scale={FILLER_CAM_W}:{FILLER_CAM_H}"),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ])
    .stdin(Stdio::null());

    let Ok(out) = cmd.output() else {
        return (Vec::new(), true);
    };
    let n_frames = out.stdout.len() / FILLER_CAM_FRAME_BYTES;
    if n_frames == 0 {
        return (Vec::new(), true);
    }

    let mut best_scores = vec![255.0_f64; n_frames];
    let mut pix_err = Vec::with_capacity(FILLER_CAM_PIXELS);

    for tmpl in templates.values() {
        for (f_idx, best_slot) in best_scores.iter_mut().enumerate() {
            let frame = &out.stdout
                [f_idx * FILLER_CAM_FRAME_BYTES..(f_idx + 1) * FILLER_CAM_FRAME_BYTES];
            pix_err.clear();
            for px in 0..FILLER_CAM_PIXELS {
                let b = px * 3;
                let err = ((frame[b] as f32 - tmpl[b]).abs()
                    + (frame[b + 1] as f32 - tmpl[b + 1]).abs()
                    + (frame[b + 2] as f32 - tmpl[b + 2]).abs())
                    / 3.0;
                pix_err.push(err);
            }
            pix_err.sort_by(f32::total_cmp);
            let p60 = linear_percentile_f32(&pix_err, 60.0);
            if p60 < *best_slot {
                *best_slot = p60;
            }
        }
    }

    let mut raw_spans: Vec<(f64, f64)> = Vec::new();
    let mut in_run = false;
    let mut run_start = 0.0_f64;
    for (sec_idx, &score) in best_scores.iter().enumerate() {
        let is_filler = score < threshold;
        if is_filler && !in_run {
            in_run = true;
            run_start = sec_idx as f64;
        } else if !is_filler && in_run {
            raw_spans.push((run_start, (sec_idx as f64).min(total_dur)));
            in_run = false;
        }
    }
    if in_run {
        raw_spans.push((run_start, total_dur));
    }

    let mut merged: Vec<(f64, f64, f64)> = Vec::new();
    for (s, e) in raw_spans {
        if let Some(last) = merged.last_mut()
            && (s - last.1) <= FILLER_BRIDGE_GAP_SECONDS
        {
            let new_e = last.1.max(e);
            *last = (round3(last.0), round3(new_e), round3(new_e - last.0));
        } else {
            merged.push((round3(s), round3(e), round3(e - s)));
        }
    }

    let kept = merged
        .into_iter()
        .filter(|span| span.2 >= MIN_FILLER_CUT_SECONDS)
        .collect();
    (kept, true)
}

/// Keeps filler-cam spans coinciding with muted audio and clamps edges away from spoken cues.
pub fn filter_filler_cuts_for_silences(
    filler_intervals: &[(f64, f64, f64)],
    silences: &[(f64, f64, f64)],
    non_ad_transcripts: &[TranscriptCue],
    require_silence: bool,
) -> Vec<(f64, f64, f64)> {
    if filler_intervals.is_empty() || (require_silence && silences.is_empty()) {
        return Vec::new();
    }

    let speech_spans: Vec<(f64, f64)> = non_ad_transcripts
        .iter()
        .filter(|c| c.end > c.start)
        .map(|c| (c.start, c.end))
        .collect();

    let mut cuts = Vec::new();
    for &(f_start, f_end, _) in filler_intervals {
        if require_silence {
            let overlaps = silences
                .iter()
                .any(|&(s_start, s_end, _)| f_start <= (s_end + 1.5) && f_end >= (s_start - 1.5));
            if !overlaps {
                continue;
            }
        }
        let mut a = f_start;
        let mut b = f_end;
        for &(sp_s, sp_e) in &speech_spans {
            if sp_e <= a || sp_s >= b {
                continue;
            }
            if sp_s <= a && a < sp_e {
                a = a.max(sp_e + 0.15);
            } else if sp_s < b && b <= sp_e {
                b = b.min(sp_s - 0.15);
            } else if a < sp_s && sp_e < b {
                a = b;
                break;
            }
        }
        if (b - a) >= MIN_FILLER_CUT_SECONDS {
            cuts.push((round3(a), round3(b), round3(b - a)));
        }
    }
    cuts
}