use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result};
use regex::Regex;

use crate::{MediaSlice, RuntimeDirs, escape_ffmeta_value};

fn srt_time_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
            .unwrap()
    })
}

pub fn format_srt_time(seconds: f64) -> String {
    let safe = if seconds.is_finite() {
        seconds.max(0.0)
    } else {
        0.0
    };
    let total_ms = (safe * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

pub fn parse_srt_cues(srt_path: &Path) -> Vec<(f64, f64, String)> {
    let Ok(bytes) = fs::read(srt_path) else {
        return Vec::new();
    };
    if bytes.is_empty() {
        return Vec::new();
    }
    let raw = String::from_utf8_lossy(&bytes);
    let clean = raw.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let rx = srt_time_re();
    let mut cues = Vec::new();

    for block in clean.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.len() < 2 {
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
        if !text.is_empty() && end > start {
            cues.push((start, end, text));
        }
    }
    cues
}

/// Finds the chunk-relative `.srt` matching `src_mp4` (even when `src_mp4` comes from `burned/`).
pub fn find_srt_for_clip(src_mp4: &Path, dirs: &RuntimeDirs) -> Option<PathBuf> {
    let stem = src_mp4.file_stem()?.to_str()?;
    let srt_name = format!("{stem}.srt");
    let mut candidates = Vec::with_capacity(3);
    if let Some(parent) = src_mp4.parent() {
        candidates.push(parent.join(&srt_name));
    }
    candidates.push(dirs.chunk_dir.join(&srt_name));
    candidates.push(dirs.burned_dir.join(&srt_name));

    candidates
        .into_iter()
        .find(|p| p.is_file() && fs::metadata(p).is_ok_and(|m| m.len() > 0))
}

/// Slices chunk-relative SRT cues for each `MediaSlice` and shifts onto the concatenated timeline.
pub fn build_concat_srt(
    slices: &[MediaSlice],
    out_srt: &Path,
    dirs: &RuntimeDirs,
    min_cue_sec: f64,
) -> Result<usize> {
    let mut srt_cache: HashMap<PathBuf, Vec<(f64, f64, String)>> = HashMap::new();
    let mut out_cues: Vec<(f64, f64, String)> = Vec::new();
    let mut reel_offset_sec = 0.0_f64;

    for sl in slices {
        let clip_start = sl.start_sec;
        let clip_end = sl.start_sec + sl.duration_sec;

        if let Some(srt_path) = find_srt_for_clip(&sl.src_mp4, dirs) {
            let cues = srt_cache
                .entry(srt_path.clone())
                .or_insert_with(|| parse_srt_cues(&srt_path));
            for (c_start, c_end, text) in cues.iter() {
                if *c_end <= clip_start || *c_start >= clip_end {
                    continue;
                }
                let clipped_s = c_start.max(clip_start) - clip_start + reel_offset_sec;
                let clipped_e = c_end.min(clip_end) - clip_start + reel_offset_sec;
                if (clipped_e - clipped_s) >= min_cue_sec {
                    let s3 = (clipped_s * 1000.0).round() / 1000.0;
                    let e3 = (clipped_e * 1000.0).round() / 1000.0;
                    out_cues.push((s3, e3, text.clone()));
                }
            }
        }
        reel_offset_sec += sl.duration_sec;
    }

    let blocks: Vec<String> = out_cues
        .iter()
        .enumerate()
        .map(|(i, (s, e, text))| {
            format!(
                "{}\n{} --> {}\n{}\n",
                i + 1,
                format_srt_time(*s),
                format_srt_time(*e),
                text
            )
        })
        .collect();
    fs::write(out_srt, blocks.join("\n"))
        .with_context(|| format!("failed to write {}", out_srt.display()))?;
    Ok(out_cues.len())
}

/// Groups consecutive slices with the same `(section, label)` into `(start_ms, end_ms, title)`.
pub fn group_chapter_spans(slices: &[MediaSlice]) -> Vec<(u64, u64, String)> {
    let mut grouped = Vec::new();
    let mut cursor_ms = 0u64;
    let mut active_key: Option<(String, String)> = None;
    let mut active_start_ms = 0u64;
    let mut active_title = String::new();

    for (idx, sl) in slices.iter().enumerate() {
        let dur_ms = ((sl.duration_sec * 1000.0).round() as u64).max(1);
        let clip_start_ms = cursor_ms;
        let clip_end_ms = cursor_ms + dur_ms;

        let sec_clean = sl.section.trim().to_string();
        let lbl_clean = {
            let trimmed = sl.label.trim();
            if trimmed.is_empty() {
                format!("Cut {}", idx + 1)
            } else {
                trimmed.to_string()
            }
        };
        let key = (sec_clean.clone(), lbl_clean.clone());
        let title = if sec_clean.is_empty() {
            lbl_clean
        } else {
            format!("{sec_clean} - {lbl_clean}")
        };

        match active_key {
            None => {
                active_key = Some(key);
                active_start_ms = clip_start_ms;
                active_title = title;
            }
            Some(ref cur) if cur != &key => {
                grouped.push((active_start_ms, clip_start_ms, active_title));
                active_key = Some(key);
                active_start_ms = clip_start_ms;
                active_title = title;
            }
            _ => {}
        }

        cursor_ms = clip_end_ms;
    }

    if active_key.is_some() && cursor_ms > active_start_ms {
        grouped.push((active_start_ms, cursor_ms, active_title));
    }
    grouped
}

/// Writes an FFMETADATA1 chapter file with one chapter per contiguous slice group.
pub fn build_ffmeta_chapters(slices: &[MediaSlice], out_meta: &Path) -> Result<usize> {
    let spans = group_chapter_spans(slices);
    let mut lines = vec![";FFMETADATA1".to_string()];
    for (start_ms, end_ms, title) in &spans {
        lines.push("[CHAPTER]".to_string());
        lines.push("TIMEBASE=1/1000".to_string());
        lines.push(format!("START={start_ms}"));
        lines.push(format!("END={end_ms}"));
        lines.push(format!("title={}", escape_ffmeta_value(title)));
    }
    fs::write(out_meta, format!("{}\n", lines.join("\n")))
        .with_context(|| format!("failed to write {}", out_meta.display()))?;
    Ok(spans.len())
}