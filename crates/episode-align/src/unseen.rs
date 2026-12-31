use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use chrono::{Local, NaiveDate, NaiveDateTime, TimeDelta};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{
    AlignmentPlan, LiveChunkInfo, MuteGap, diff_secs, episode_scene_chunk_re, ext_chunk_re,
    fmt_hms, fmt_iso_sec, fmt_sec_compact, load_chunk_kept_segments, normalize_ep_id,
    parse_chunk_dt_safe, parse_iso_dt, parse_srt_file, probe_duration_safe, td_secs,
    trimmed_to_orig_sec, wall_span_to_trimmed_spans,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExcludeMode {
    Scene,
    Cue,
}

impl ExcludeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Cue => "cue",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExcludeConfig {
    pub exclude_mode: ExcludeMode,
    pub keep_extended_ratio: f64,
    pub merge_gap_sec: f64,
    pub cue_pad_sec: f64,
    pub min_slice_sec: f64,
}

impl Default for ExcludeConfig {
    fn default() -> Self {
        Self {
            exclude_mode: ExcludeMode::Scene,
            keep_extended_ratio: 0.0,
            merge_gap_sec: 60.0,
            cue_pad_sec: 5.0,
            min_slice_sec: 2.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeptExtendedScene {
    pub episode_id: String,
    pub scene_id: usize,
    pub live_start_iso: String,
    pub live_end_iso: String,
    pub coverage_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct ExclusionWindow {
    pub start: NaiveDateTime,
    pub end: NaiveDateTime,
    pub episodes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MovedFileRecord {
    pub original: String,
    pub backup: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeManifest {
    pub episode_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applied_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment_path: Option<String>,
    #[serde(default)]
    pub created_files: Vec<String>,
    #[serde(default)]
    pub moved_files: Vec<MovedFileRecord>,
}

pub fn parse_days_range(
    days_spec: Option<&str>,
) -> Result<(Option<NaiveDateTime>, Option<NaiveDateTime>)> {
    let Some(raw) = days_spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((None, None));
    };
    static SPLIT_RE: OnceLock<Regex> = OnceLock::new();
    let re = SPLIT_RE.get_or_init(|| Regex::new(r"\.\.|,|to|-").unwrap());

    let mut dates = Vec::new();
    for part in re.split(raw) {
        let digits: String = part.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() == 8 {
            let d = NaiveDate::parse_from_str(&digits, "%Y%m%d")
                .with_context(|| format!("invalid date '{digits}' in --days '{raw}'"))?;
            dates.push(d);
        }
    }
    if dates.is_empty() {
        bail!("Invalid --days '{raw}' (use YYYYMMDD or YYYYMMDD..YYYYMMDD)");
    }

    let min_d = *dates.iter().min().unwrap();
    let max_d = *dates.iter().max().unwrap();
    let start_dt = min_d.and_hms_opt(5, 0, 0).unwrap();
    let end_dt = (max_d + TimeDelta::days(1)).and_hms_opt(5, 0, 0).unwrap();
    Ok((Some(start_dt), Some(end_dt)))
}

pub fn collect_livestream_chunks_with_probe(
    segments_dir: &Path,
    burned_dir: Option<&Path>,
    start_dt: Option<NaiveDateTime>,
    end_dt: Option<NaiveDateTime>,
    include_episode_chunks: bool,
    probe_fn: &dyn Fn(&Path) -> f64,
) -> Vec<LiveChunkInfo> {
    let mut folders: Vec<&Path> = vec![segments_dir];
    if let Some(bd) = burned_dir {
        folders.push(bd);
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut infos: Vec<LiveChunkInfo> = Vec::new();

    for folder in folders {
        let Ok(rd) = fs::read_dir(folder) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_lowercase().starts_with("chunk_") && n.to_lowercase().ends_with(".mp4"))
            })
            .collect();
        entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        for p in entries {
            let Some(name) = p.file_name().and_then(|n| n.to_str()).map(String::from) else {
                continue;
            };
            if seen.contains(&name) || fs::metadata(&p).map_or(true, |m| m.len() == 0) {
                continue;
            }
            let Some(caps) = ext_chunk_re().captures(&name) else {
                continue;
            };
            if !include_episode_chunks && caps.get(2).is_some() {
                continue;
            }
            let Some(c_dt) = parse_chunk_dt_safe(&p) else {
                continue;
            };
            if start_dt.is_some_and(|s| c_dt < s) || end_dt.is_some_and(|e| c_dt >= e) {
                continue;
            }
            let dur = probe_fn(&p);
            if dur <= 0.0 {
                continue;
            }
            let kept = load_chunk_kept_segments(&p);
            let orig_end_sec = kept.last().map_or(dur, |&(_, ke)| ke);
            seen.insert(name.clone());
            infos.push(LiveChunkInfo {
                name,
                path: p,
                start_dt: c_dt,
                end_dt: c_dt + td_secs(orig_end_sec),
                duration_sec: dur,
            });
        }
    }

    infos.sort_by(|a, b| a.start_dt.cmp(&b.start_dt).then_with(|| a.name.cmp(&b.name)));
    infos
}

pub fn collect_livestream_chunks(
    segments_dir: &Path,
    burned_dir: Option<&Path>,
    start_dt: Option<NaiveDateTime>,
    end_dt: Option<NaiveDateTime>,
    include_episode_chunks: bool,
) -> Vec<LiveChunkInfo> {
    collect_livestream_chunks_with_probe(
        segments_dir,
        burned_dir,
        start_dt,
        end_dt,
        include_episode_chunks,
        &probe_duration_safe,
    )
}

/// Returns `true` when `mp4_path`'s sibling `.srt` contains only `[PRODUCTION MUTE]` cues
/// (live muted housemates preserved when `--no-mute` is omitted, with zero spoken dialogue).
pub fn is_prod_mute_chunk(mp4_path: &Path) -> bool {
    let srt_p = mp4_path.with_extension("srt");
    if !srt_p.is_file() {
        return false;
    }
    let Ok(cues) = parse_srt_file(&srt_p) else {
        return false;
    };
    !cues.is_empty()
        && cues
            .iter()
            .all(|(_, _, txt)| txt.trim().eq_ignore_ascii_case("[PRODUCTION MUTE]"))
}

pub fn collect_mute_gaps(
    live_chunks: &[LiveChunkInfo],
    mute_dir: &Path,
    start_dt: Option<NaiveDateTime>,
    end_dt: Option<NaiveDateTime>,
    min_gap_sec: f64,
) -> Vec<MuteGap> {
    let mut gaps: Vec<MuteGap> = Vec::new();

    // 1. Archived silent/filler chunks in segments/mute/
    if let Ok(rd) = fs::read_dir(mute_dir) {
        let mut raw_mutes: Vec<(NaiveDateTime, NaiveDateTime)> = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(c_dt) = parse_chunk_dt_safe(&p) else {
                continue;
            };
            if start_dt.is_some_and(|s| c_dt < s) || end_dt.is_some_and(|e| c_dt >= e) {
                continue;
            }
            let dur = probe_duration_safe(&p);
            let dur = if dur > 0.0 { dur } else { 60.0 };
            raw_mutes.push((c_dt, c_dt + td_secs(dur)));
        }
        raw_mutes.sort_by_key(|x| x.0);
        for (ms, me) in raw_mutes {
            if let Some(last) = gaps.last_mut()
                && last.source == "mute_dir"
                && diff_secs(ms, last.end_dt) <= 15.0
            {
                last.end_dt = last.end_dt.max(me);
                last.duration_sec = diff_secs(last.end_dt, last.start_dt);
            } else {
                gaps.push(MuteGap {
                    start_dt: ms,
                    end_dt: me,
                    duration_sec: diff_secs(me, ms),
                    source: "mute_dir".to_string(),
                    claimed: false,
                    cursor_dt: None,
                });
            }
        }
    }

    // 2. Kept live muted-housemate chunks ([PRODUCTION MUTE] in segments/*.srt)
    let mut raw_prod_mutes: Vec<(NaiveDateTime, NaiveDateTime)> = live_chunks
        .iter()
        .filter(|ch| is_prod_mute_chunk(&ch.path))
        .map(|ch| {
            let kept = load_chunk_kept_segments(&ch.path);
            let ms = kept
                .first()
                .map_or(ch.start_dt, |&(ks, _)| ch.start_dt + td_secs(ks));
            let me = kept
                .last()
                .map_or(ch.end_dt, |&(_, ke)| ch.start_dt + td_secs(ke));
            (ms, me)
        })
        .collect();
    raw_prod_mutes.sort_by_key(|x| x.0);
    for (ms, me) in raw_prod_mutes {
        if let Some(last) = gaps.last_mut()
            && last.source == "prod_mute"
            && diff_secs(ms, last.end_dt) <= 15.0
        {
            last.end_dt = last.end_dt.max(me);
            last.duration_sec = diff_secs(last.end_dt, last.start_dt);
        } else {
            gaps.push(MuteGap {
                start_dt: ms,
                end_dt: me,
                duration_sec: diff_secs(me, ms),
                source: "prod_mute".to_string(),
                claimed: false,
                cursor_dt: None,
            });
        }
    }

    // 3. Timeline gaps between surviving livestream chunks
    for pair in live_chunks.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let b_kept = load_chunk_kept_segments(&b.path);
        let b_wall_start = b_kept
            .first()
            .map_or(b.start_dt, |&(ks, _)| b.start_dt + td_secs(ks));
        let delta = diff_secs(b_wall_start, a.end_dt);
        if delta >= min_gap_sec {
            let already_covered = gaps.iter().any(|g| {
                g.start_dt <= a.end_dt + td_secs(20.0) && g.end_dt >= b_wall_start - td_secs(20.0)
            });
            if !already_covered {
                gaps.push(MuteGap {
                    start_dt: a.end_dt,
                    end_dt: b_wall_start,
                    duration_sec: delta,
                    source: "segments_gap".to_string(),
                    claimed: false,
                    cursor_dt: None,
                });
            }
        }
    }

    gaps.sort_by_key(|g| g.start_dt);
    gaps
}

pub fn merge_intervals(spans: &[(f64, f64)], gap_tol: f64) -> Vec<(f64, f64)> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut ordered = spans.to_vec();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged = vec![ordered[0]];
    for (s, e) in ordered.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if s <= last.1 + gap_tol {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

pub fn collect_exclusion_windows(
    align_paths: &[PathBuf],
    cfg: &ExcludeConfig,
) -> Result<(Vec<ExclusionWindow>, Vec<KeptExtendedScene>)> {
    let mut raw_windows: Vec<(NaiveDateTime, NaiveDateTime, String)> = Vec::new();
    let mut kept_extended: Vec<KeptExtendedScene> = Vec::new();

    for ap in align_paths {
        let raw = fs::read_to_string(ap)
            .with_context(|| format!("failed to read alignment JSON {}", ap.display()))?;
        let data: AlignmentPlan = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse alignment JSON {}", ap.display()))?;
        let ep_id = if data.episode_id.is_empty() {
            ap.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ep")
                .to_string()
        } else {
            data.episode_id
        };

        for sp in data.aired_live_spans {
            if cfg.keep_extended_ratio > 0.0 && sp.live_coverage_ratio < cfg.keep_extended_ratio {
                kept_extended.push(KeptExtendedScene {
                    episode_id: ep_id.clone(),
                    scene_id: sp.scene_id,
                    live_start_iso: sp.live_start_iso,
                    live_end_iso: sp.live_end_iso,
                    coverage_ratio: sp.live_coverage_ratio,
                });
                continue;
            }

            match cfg.exclude_mode {
                ExcludeMode::Cue => {
                    for cs in sp.matched_cue_spans {
                        let s_dt = parse_iso_dt(&cs.wall_iso)? - td_secs(cfg.cue_pad_sec);
                        let e_dt = parse_iso_dt(&cs.end_iso)? + td_secs(cfg.cue_pad_sec);
                        raw_windows.push((s_dt, e_dt, ep_id.clone()));
                    }
                }
                ExcludeMode::Scene => {
                    let s_dt = parse_iso_dt(&sp.live_start_iso)? - td_secs(cfg.cue_pad_sec);
                    let e_dt = parse_iso_dt(&sp.live_end_iso)? + td_secs(cfg.cue_pad_sec);
                    raw_windows.push((s_dt, e_dt, ep_id.clone()));
                }
            }
        }
    }

    if raw_windows.is_empty() {
        return Ok((Vec::new(), kept_extended));
    }

    raw_windows.sort_by_key(|x| x.0);
    let mut merged: Vec<(NaiveDateTime, NaiveDateTime, BTreeSet<String>)> = Vec::new();
    for (s_dt, e_dt, ep_id) in raw_windows {
        if let Some(last) = merged.last_mut()
            && diff_secs(s_dt, last.1) <= cfg.merge_gap_sec
        {
            last.1 = last.1.max(e_dt);
            last.2.insert(ep_id);
        } else {
            let mut eps = BTreeSet::new();
            eps.insert(ep_id);
            merged.push((s_dt, e_dt, eps));
        }
    }

    let windows = merged
        .into_iter()
        .map(|(start, end, eps)| ExclusionWindow {
            start,
            end,
            episodes: eps.into_iter().collect::<Vec<_>>().join(","),
        })
        .collect();
    Ok((windows, kept_extended))
}

#[derive(Serialize)]
struct ExcludeWindowJson<'a> {
    start_iso: String,
    end_iso: String,
    episodes: &'a str,
}

#[derive(Serialize)]
struct ExcludeJsonReport<'a> {
    generated_at: String,
    exclude_mode: &'a str,
    keep_extended_ratio: f64,
    excluded_windows: Vec<ExcludeWindowJson<'a>>,
    kept_extended_scenes: &'a [KeptExtendedScene],
}

pub struct UnseenExportRequest<'a> {
    pub align_paths: &'a [PathBuf],
    pub segments_dir: &'a Path,
    pub out_spec: &'a Path,
    pub out_exclude_json: Option<&'a Path>,
    pub days_spec: Option<&'a str>,
    pub filter_moments: Option<&'a Path>,
    pub cfg: &'a ExcludeConfig,
}

pub fn export_unseen_only_with_probe(
    req: &UnseenExportRequest<'_>,
    probe_fn: &dyn Fn(&Path) -> f64,
) -> Result<()> {
    let (ex_windows, kept_ext) = collect_exclusion_windows(req.align_paths, req.cfg)?;
    println!(
        "[Unseen] Loaded {} exclusion window(s) from {} episode(s) (kept_extended={}).",
        ex_windows.len(),
        req.align_paths.len(),
        kept_ext.len()
    );

    if let Some(out_json) = req.out_exclude_json {
        let report = ExcludeJsonReport {
            generated_at: Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
            exclude_mode: req.cfg.exclude_mode.as_str(),
            keep_extended_ratio: req.cfg.keep_extended_ratio,
            excluded_windows: ex_windows
                .iter()
                .map(|w| ExcludeWindowJson {
                    start_iso: fmt_iso_sec(w.start),
                    end_iso: fmt_iso_sec(w.end),
                    episodes: &w.episodes,
                })
                .collect(),
            kept_extended_scenes: &kept_ext,
        };
        fs::write(out_json, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("failed to write {}", out_json.display()))?;
    }

    let ep_names: Vec<String> = req
        .align_paths
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(String::from))
        .collect();

    // Mode A: Filter an existing highlights.py / map_studio_moments.py moments file
    if let Some(moments_path) = req.filter_moments {
        if !moments_path.exists() {
            bail!("--filter-moments file not found: {}", moments_path.display());
        }
        let chunks = collect_livestream_chunks_with_probe(
            req.segments_dir,
            None,
            None,
            None,
            true,
            probe_fn,
        );
        let chunk_map: HashMap<String, LiveChunkInfo> =
            chunks.into_iter().map(|c| (c.name.clone(), c)).collect();

        let moments_name = moments_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("moments.txt");
        let mut out_lines = vec![
            format!(
                "# Unseen-only filtered from {moments_name} on {}",
                Local::now().format("%Y-%m-%d %H:%M:%S")
            ),
            format!("# Excluded episodes: {}", ep_names.join(", ")),
            String::new(),
        ];

        let mut cur_header: Option<String> = None;
        let mut kept_slices: Vec<String> = Vec::new();
        let mut total_kept = 0usize;
        let mut total_dropped = 0usize;

        let flush_chapter =
            |out: &mut Vec<String>, hdr: &Option<String>, slices: &mut Vec<String>| {
                if !slices.is_empty() {
                    if let Some(h) = hdr {
                        out.push(format!("# {h}"));
                    }
                    out.append(slices);
                    out.push(String::new());
                }
            };

        let raw = fs::read_to_string(moments_path)
            .with_context(|| format!("failed to read {}", moments_path.display()))?;
        for raw_line in raw.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(stripped) = line.strip_prefix('#') {
                let hdr = stripped.trim_start_matches('#').trim();
                if !hdr.is_empty()
                    && !hdr.starts_with("Generated by")
                    && !hdr.starts_with("Usage:")
                {
                    flush_chapter(&mut out_lines, &cur_header, &mut kept_slices);
                    cur_header = Some(hdr.to_string());
                }
                continue;
            }

            let code = line.split('#').next().unwrap_or("").trim();
            if !code.starts_with("chunk_") {
                kept_slices.push(line.to_string());
                continue;
            }

            let mut parts = code.splitn(2, ':');
            let cname = parts.next().unwrap_or("").trim();
            if episode_scene_chunk_re().is_match(cname) {
                total_dropped += 1;
                continue;
            }
            let Some(ch) = chunk_map.get(cname) else {
                kept_slices.push(line.to_string());
                continue;
            };

            let (s_val, e_val) = if let Some(range_part) = parts.next()
                && let Some((lhs, rhs)) = range_part.split_once('-')
                && let (Ok(s), Ok(e)) = (lhs.trim().parse::<f64>(), rhs.trim().parse::<f64>())
            {
                (s, e)
            } else {
                (0.0, ch.duration_sec)
            };

            let kept = load_chunk_kept_segments(&ch.path);
            let mut sub_spans: Vec<(f64, f64)> = Vec::new();
            for ex in &ex_windows {
                for (ts, te) in wall_span_to_trimmed_spans(
                    ex.start,
                    ex.end,
                    ch.start_dt,
                    ch.duration_sec,
                    &kept,
                ) {
                    let ov_s = ts.max(s_val);
                    let ov_e = te.min(e_val);
                    if ov_e > ov_s {
                        sub_spans.push((ov_s, ov_e));
                    }
                }
            }

            if sub_spans.is_empty() {
                kept_slices.push(format!(
                    "{cname}:{}-{}",
                    fmt_sec_compact(s_val),
                    fmt_sec_compact(e_val)
                ));
                total_kept += 1;
                continue;
            }

            let mut cur = s_val;
            let mut survived = false;
            for (rs, re_t) in merge_intervals(&sub_spans, 0.5) {
                if (rs - cur) >= req.cfg.min_slice_sec {
                    kept_slices.push(format!(
                        "{cname}:{}-{}",
                        fmt_sec_compact(cur),
                        fmt_sec_compact(rs)
                    ));
                    total_kept += 1;
                    survived = true;
                }
                cur = cur.max(re_t);
            }
            if (e_val - cur) >= req.cfg.min_slice_sec {
                kept_slices.push(format!(
                    "{cname}:{}-{}",
                    fmt_sec_compact(cur),
                    fmt_sec_compact(e_val)
                ));
                total_kept += 1;
                survived = true;
            }
            if !survived {
                total_dropped += 1;
            }
        }

        flush_chapter(&mut out_lines, &cur_header, &mut kept_slices);
        let text = format!("{}\n", out_lines.join("\n").trim_end());
        fs::write(req.out_spec, text)
            .with_context(|| format!("failed to write {}", req.out_spec.display()))?;
        println!(
            "[Unseen] Filtered {moments_name}: kept {total_kept} slice(s), dropped {total_dropped} -> {}",
            req.out_spec.display()
        );
        return Ok(());
    }

    // Mode B: Export all non-aired livestream chunks/slices in the day window
    let (mut s_dt, mut e_dt) = parse_days_range(req.days_spec)?;
    if s_dt.is_none()
        && let (Some(first), Some(last)) = (ex_windows.first(), ex_windows.last())
    {
        let start_day = first.start.date() - TimeDelta::days(1);
        s_dt = start_day.and_hms_opt(5, 0, 0);
        e_dt = Some(last.end + TimeDelta::hours(12));
    }

    let live_chunks = collect_livestream_chunks_with_probe(
        req.segments_dir,
        None,
        s_dt,
        e_dt,
        false,
        probe_fn,
    );
    let out_name = req
        .out_spec
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unseen_moments.txt");
    let mut out_lines = vec![
        format!("# Unseen livestream moments (excluding {})", ep_names.join(", ")),
        format!("# Usage: python highlights.py --file {out_name} --dry-run"),
        String::new(),
    ];

    let mut unseen_sec = 0.0_f64;
    let mut aired_sec = 0.0_f64;
    let mut slice_count = 0usize;
    let mut block_idx = 0usize;
    let mut prev_end: Option<NaiveDateTime> = None;

    for ch in live_chunks {
        let kept = load_chunk_kept_segments(&ch.path);
        let mut sub_spans = Vec::new();
        for ex in &ex_windows {
            sub_spans.extend(wall_span_to_trimmed_spans(
                ex.start,
                ex.end,
                ch.start_dt,
                ch.duration_sec,
                &kept,
            ));
        }
        let merged_ex = merge_intervals(&sub_spans, 0.5);
        aired_sec += merged_ex.iter().map(|(a, b)| b - a).sum::<f64>();

        let mut cursor = 0.0_f64;
        let mut kept_here = Vec::new();
        for (rs, re_t) in merged_ex {
            if (rs - cursor) >= req.cfg.min_slice_sec {
                kept_here.push((cursor, rs));
            }
            cursor = cursor.max(re_t);
        }
        if (ch.duration_sec - cursor) >= req.cfg.min_slice_sec {
            kept_here.push((cursor, ch.duration_sec));
        }

        for (ks, ke) in kept_here {
            let sl_start_dt = ch.start_dt + td_secs(trimmed_to_orig_sec(ks, &kept, false));
            if prev_end.is_none_or(|pe| diff_secs(sl_start_dt, pe) > 90.0) {
                block_idx += 1;
                out_lines.push(format!(
                    "# Unseen Block {:02} ({})",
                    block_idx,
                    sl_start_dt.format("%Y-%m-%d %H:%M:%S")
                ));
            }
            out_lines.push(format!(
                "{}:{}-{}",
                ch.name,
                fmt_sec_compact(ks),
                fmt_sec_compact(ke)
            ));
            unseen_sec += ke - ks;
            slice_count += 1;
            prev_end = Some(ch.start_dt + td_secs(trimmed_to_orig_sec(ke, &kept, true)));
        }
    }

    let text = format!("{}\n", out_lines.join("\n").trim_end());
    fs::write(req.out_spec, text)
        .with_context(|| format!("failed to write {}", req.out_spec.display()))?;
    println!(
        "[Unseen] Exported {slice_count} slice(s) across {block_idx} unseen block(s) (unseen={}, excluded={}) -> {}",
        fmt_hms(unseen_sec),
        fmt_hms(aired_sec),
        req.out_spec.display()
    );
    Ok(())
}

pub fn export_unseen_only(req: &UnseenExportRequest<'_>) -> Result<()> {
    export_unseen_only_with_probe(req, &probe_duration_safe)
}

pub fn move_file(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if fs::rename(src, dst).is_err() {
        fs::copy(src, dst).with_context(|| {
            format!("failed to copy {} -> {}", src.display(), dst.display())
        })?;
        fs::remove_file(src)?;
    }
    Ok(())
}

pub fn revert_merge(ep_id_raw: &str, replaced_root: &Path) -> Result<()> {
    let ep_id = normalize_ep_id(ep_id_raw);
    let backup_dir = replaced_root.join(&ep_id);
    let manifest_path = backup_dir.join("manifest.json");
    if !manifest_path.exists() {
        bail!("No merge manifest found at {}", manifest_path.display());
    }

    let raw = fs::read_to_string(&manifest_path)?;
    let manifest: MergeManifest = serde_json::from_str(&raw)?;

    let mut removed = 0usize;
    for fp_str in &manifest.created_files {
        let p = Path::new(fp_str);
        if p.exists() {
            fs::remove_file(p)?;
            removed += 1;
        }
    }

    let mut restored = 0usize;
    for rec in &manifest.moved_files {
        let bak = Path::new(&rec.backup);
        let orig = Path::new(&rec.original);
        if bak.exists() {
            move_file(bak, orig)?;
            restored += 1;
        }
    }

    let _ = fs::remove_file(&manifest_path);
    let _ = fs::remove_dir(&backup_dir);
    println!(
        "[Revert] {ep_id}: removed {removed} merged file(s), restored {restored} livestream file(s)."
    );
    Ok(())
}