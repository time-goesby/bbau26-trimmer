use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use chrono::{Local, NaiveDateTime};
use serde::Serialize;

use crate::redbee::write_srt_cues;
use crate::unseen::{
    MergeManifest, MovedFileRecord, collect_livestream_chunks_with_probe, is_prod_mute_chunk,
    merge_intervals, move_file,
};
use crate::{
    AlignedScene, AlignmentPlan, EpisodeSidecar, clean_abs_path, diff_secs, fmt_hms, parse_iso_dt,
    parse_srt_file, probe_duration_safe, resolve_ffmpeg_bin, resolve_ffmpeg_ingest_bin, round2,
    round3, td_secs, load_chunk_kept_segments, trimmed_to_orig_sec, wall_span_to_trimmed_spans,
};

const NVENC_PROFILE: &str = "high";
const NVENC_LEVEL: &str = "4.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMode {
    Scene,
    Cue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeCodec {
    H264Nvenc,
    Libx264,
}

#[derive(Debug, Clone)]
pub struct MergeConfig {
    pub codec: MergeCodec,
    pub cq: u32,
    pub include_wrappers: bool,
    pub min_remainder_sec: f64,
    pub merge_mode: MergeMode,
    pub merge_cue_gap: f64,
    pub merge_cue_pad: f64,
    pub keep_extended_ratio: f64,
    pub exclusive_cues: bool,
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            codec: MergeCodec::H264Nvenc,
            cq: 21,
            include_wrappers: false,
            min_remainder_sec: 2.0,
            merge_mode: MergeMode::Scene,
            merge_cue_gap: 60.0,
            merge_cue_pad: 3.0,
            keep_extended_ratio: 0.0,
            exclusive_cues: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EncodeOptions {
    pub codec: Option<MergeCodec>,
    pub cq: u32,
    pub target_height: Option<u32>,
    pub target_fps: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct PlannedEpSlice {
    pub ep_start_sec: f64,
    pub ep_end_sec: f64,
    pub insert_dt: NaiveDateTime,
    pub target_name: String,
}

#[derive(Debug, Clone)]
pub struct CueModePlan {
    pub live_spans: Vec<(NaiveDateTime, NaiveDateTime)>,
    pub ep_slices: Vec<PlannedEpSlice>,
}

pub type EncodeSliceFn<'a> = &'a dyn Fn(&Path, f64, f64, &Path, MergeCodec, u32) -> bool;

fn build_encode_args(
    src_video: &Path,
    start_sec: f64,
    duration_sec: f64,
    out_mp4: &Path,
    enc: MergeCodec,
    opts: EncodeOptions,
) -> (String, Vec<String>) {
    let mut vf_parts: Vec<String> = Vec::new();
    if let Some(h) = opts.target_height {
        vf_parts.push(format!("scale=-2:{h}:flags=lanczos"));
    }
    if let Some(fps) = opts.target_fps {
        vf_parts.push(format!("fps={fps}"));
    }
    vf_parts.push(
        "scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p".to_string(),
    );
    let vf_arg = vf_parts.join(",");

    let (ffmpeg_exe, v_args) = match enc {
        MergeCodec::H264Nvenc => {
            let surfaces = std::env::var("NVENC_SURFACES")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "8".to_string());
            let tune = std::env::var("NVENC_TUNE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let mut args = vec![
                "-c:v".to_string(),
                "h264_nvenc".to_string(),
                "-profile:v".to_string(),
                NVENC_PROFILE.to_string(),
                "-level".to_string(),
                NVENC_LEVEL.to_string(),
                "-coder".to_string(),
                "cabac".to_string(),
                "-preset".to_string(),
                "p1".to_string(),
            ];
            if let Some(t) = tune {
                args.push("-tune".to_string());
                args.push(t);
            }
            args.extend([
                "-rc".to_string(),
                "vbr".to_string(),
                "-cq".to_string(),
                opts.cq.to_string(),
                "-b:v".to_string(),
                "0".to_string(),
                "-maxrate".to_string(),
                "8M".to_string(),
                "-bufsize".to_string(),
                "16M".to_string(),
                "-g".to_string(),
                "30".to_string(),
                "-forced-idr".to_string(),
                "1".to_string(),
                "-strict_gop".to_string(),
                "1".to_string(),
                "-rc-lookahead".to_string(),
                "0".to_string(),
                "-surfaces".to_string(),
                surfaces,
                "-spatial-aq".to_string(),
                "0".to_string(),
                "-temporal-aq".to_string(),
                "0".to_string(),
            ]);
            (resolve_ffmpeg_bin(), args)
        }
        MergeCodec::Libx264 => {
            let args = vec![
                "-c:v".to_string(),
                "libx264".to_string(),
                "-preset".to_string(),
                "veryfast".to_string(),
                "-profile:v".to_string(),
                "high".to_string(),
                "-level".to_string(),
                "4.1".to_string(),
                "-coder".to_string(),
                "1".to_string(),
                "-crf".to_string(),
                opts.cq.to_string(),
                "-g".to_string(),
                "30".to_string(),
                "-keyint_min".to_string(),
                "30".to_string(),
                "-sc_threshold".to_string(),
                "0".to_string(),
            ];
            (resolve_ffmpeg_ingest_bin(), args)
        }
    };

    let mut cmd_args = vec![
        "-y".to_string(),
        "-nostdin".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-ss".to_string(),
        format!("{:.3}", start_sec.max(0.0)),
        "-i".to_string(),
        src_video.display().to_string(),
        "-t".to_string(),
        format!("{:.3}", duration_sec.max(0.5)),
        "-vf".to_string(),
        vf_arg,
    ];
    cmd_args.extend(v_args);
    cmd_args.extend([
        "-color_range".to_string(),
        "tv".to_string(),
        "-colorspace".to_string(),
        "bt709".to_string(),
        "-color_primaries".to_string(),
        "bt709".to_string(),
        "-color_trc".to_string(),
        "bt709".to_string(),
        "-c:a".to_string(),
        "aac".to_string(),
        "-ar".to_string(),
        "48000".to_string(),
        "-ac".to_string(),
        "2".to_string(),
        "-b:a".to_string(),
        "128k".to_string(),
        "-movflags".to_string(),
        "+faststart".to_string(),
        out_mp4.display().to_string(),
    ]);

    (ffmpeg_exe, cmd_args)
}

pub fn encode_slice(
    src_video: &Path,
    start_sec: f64,
    duration_sec: f64,
    out_mp4: &Path,
    codec: MergeCodec,
    cq: u32,
) -> bool {
    let opts = EncodeOptions {
        codec: Some(codec),
        cq,
        target_height: None,
        target_fps: None,
    };
    let out_name = out_mp4
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("slice.mp4");

    let run_once = |enc: MergeCodec| -> std::io::Result<std::process::Output> {
        let (exe, args) = build_encode_args(src_video, start_sec, duration_sec, out_mp4, enc, opts);
        Command::new(exe).args(args).output()
    };

    let mut res = match run_once(codec) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("[Encode Error] Failed launching ffmpeg for {out_name}: {e}");
            let _ = fs::remove_file(out_mp4);
            return false;
        }
    };

    if !res.status.success() && codec == MergeCodec::H264Nvenc {
        let stderr_str = String::from_utf8_lossy(&res.stderr);
        let reason = stderr_str
            .trim()
            .lines()
            .last()
            .map(String::from)
            .unwrap_or_else(|| format!("exit {}", res.status));
        println!("[Encode Notice] h264_nvenc failed on {out_name} ({reason}); retrying with libx264...");
        res = match run_once(MergeCodec::Libx264) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("[Encode Error] Failed launching libx264 fallback for {out_name}: {e}");
                let _ = fs::remove_file(out_mp4);
                return false;
            }
        };
    }

    let ok_file = fs::metadata(out_mp4).is_ok_and(|m| m.len() > 0);
    if !res.status.success() || !ok_file {
        let err = String::from_utf8_lossy(&res.stderr);
        eprintln!("[Encode Error] Failed {out_name}: {}", err.trim());
        let _ = fs::remove_file(out_mp4);
        return false;
    }
    true
}

pub fn slice_srt_for_window(
    cues: &[(f64, f64, String)],
    win_start: f64,
    win_end: f64,
    out_srt: &Path,
) -> Result<usize> {
    let win_len = win_end - win_start;
    let mut shifted: Vec<(f64, f64, String)> = Vec::new();
    for (s, e, txt) in cues {
        if *e <= win_start || *s >= win_end {
            continue;
        }
        let ns = (s - win_start).max(0.0);
        let ne = (e - win_start).min(win_len);
        if ne > ns + 0.05 {
            shifted.push((ns, ne, txt.clone()));
        }
    }
    write_srt_cues(&shifted, out_srt)
}

#[derive(Serialize)]
struct TrimmerTranscriptItem<'a> {
    time: String,
    start: f64,
    end: f64,
    chunk: &'a str,
    text: String,
    #[serde(rename = "type")]
    item_type: &'static str,
}

#[derive(Serialize)]
struct TrimmerSidecarJson<'a> {
    chunk: &'a str,
    is_episode: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    episode_status: Option<&'a str>,
    stats: BTreeMap<String, String>,
    transcripts: Vec<TrimmerTranscriptItem<'a>>,
}

pub fn write_trimmer_sidecar_json(
    mp4_path: &Path,
    srt_path: &Path,
    chunk_start_dt: NaiveDateTime,
    is_episode: bool,
    episode_status: Option<&str>,
) -> Result<PathBuf> {
    let cues = if srt_path.exists() {
        parse_srt_file(srt_path)?
    } else {
        Vec::new()
    };
    let chunk_name = mp4_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("chunk.mp4");

    let transcripts: Vec<TrimmerTranscriptItem<'_>> = cues
        .into_iter()
        .map(|(s, e, txt)| TrimmerTranscriptItem {
            time: (chunk_start_dt + td_secs(s)).format("%H:%M:%S").to_string(),
            start: round2(s),
            end: round2(e),
            chunk: chunk_name,
            text: txt.split_whitespace().collect::<Vec<_>>().join(" "),
            item_type: "transcript",
        })
        .collect();

    let payload = TrimmerSidecarJson {
        chunk: chunk_name,
        is_episode,
        episode_status: episode_status.filter(|s| !s.is_empty()),
        stats: BTreeMap::new(),
        transcripts,
    };

    let json_path = mp4_path.with_extension("json");
    fs::write(&json_path, serde_json::to_string_pretty(&payload)?)
        .with_context(|| format!("failed to write sidecar JSON {}", json_path.display()))?;
    Ok(json_path)
}

#[derive(Debug, Clone)]
struct CueSpanEntry {
    wall_dt: NaiveDateTime,
    end_dt: NaiveDateTime,
    ep_start: f64,
    ep_end: f64,
}

#[derive(Debug, Clone)]
struct MonoCluster {
    ins_dt: NaiveDateTime,
    live_spans: Vec<(NaiveDateTime, NaiveDateTime)>,
    ep_lo: f64,
    ep_hi: f64,
}

/// Splits a MATCHED_LIVE scene into dense live sub-clusters separated by gaps > `cue_gap_sec`,
/// replacing only those live sub-clusters and partitioning `[ep_start_sec, ep_end_sec]` cleanly
/// at matching episode cue midpoints so long un-aired livestream gaps remain untouched.
pub fn plan_cue_mode_scene(
    sc: &AlignedScene,
    ep_id: &str,
    cue_gap_sec: f64,
    cue_pad_sec: f64,
) -> Option<CueModePlan> {
    let matched = sc.matched.as_ref()?;
    if matched.matched_cue_spans.is_empty() {
        return None;
    }

    let mut ordered: Vec<CueSpanEntry> = Vec::with_capacity(matched.matched_cue_spans.len());
    for sp in &matched.matched_cue_spans {
        let ep_start = sp.ep_start_sec?;
        let ep_end = sp.ep_end_sec?;
        let wall_dt = parse_iso_dt(&sp.wall_iso).ok()?;
        let end_dt = parse_iso_dt(&sp.end_iso).ok()?;
        ordered.push(CueSpanEntry {
            wall_dt,
            end_dt,
            ep_start,
            ep_end,
        });
    }
    ordered.sort_by_key(|s| s.wall_dt);

    let mut clusters: Vec<Vec<CueSpanEntry>> = vec![vec![ordered[0].clone()]];
    for sp in ordered.into_iter().skip(1) {
        let prev_end = clusters.last().unwrap().last().unwrap().end_dt;
        if diff_secs(sp.wall_dt, prev_end) <= cue_gap_sec {
            clusters.last_mut().unwrap().push(sp);
        } else {
            clusters.push(vec![sp]);
        }
    }

    // Drop isolated 1-cue strays when multi-cue clusters exist so they don't punch random holes
    let multi: Vec<Vec<CueSpanEntry>> = clusters
        .iter()
        .filter(|c| c.len() >= 2)
        .cloned()
        .collect();
    if !multi.is_empty() {
        clusters = multi;
    }

    let scene_id = sc.scene_id;
    let pad = td_secs(cue_pad_sec);

    if clusters.len() <= 1 {
        let c = &clusters[0];
        let ls = c[0].wall_dt - pad;
        let le = c.last().unwrap().end_dt + pad;
        let ins_dt = c[0].wall_dt;
        let target = format!(
            "chunk_{}_{ep_id}_{scene_id:02}.mp4",
            ins_dt.format("%Y%m%d_%H%M%S")
        );
        return Some(CueModePlan {
            live_spans: vec![(ls, le)],
            ep_slices: vec![PlannedEpSlice {
                ep_start_sec: sc.ep_start_sec,
                ep_end_sec: sc.ep_end_sec,
                insert_dt: ins_dt,
                target_name: target,
            }],
        });
    }

    // Group clusters monotonically in episode time; merge broadcast intercutting back into prev cluster
    let mut mono_clusters: Vec<MonoCluster> = Vec::new();
    for c in clusters {
        let ep_lo = c.iter().map(|x| x.ep_start).fold(f64::INFINITY, f64::min);
        let ep_hi = c.iter().map(|x| x.ep_end).fold(f64::NEG_INFINITY, f64::max);
        let live_s = c[0].wall_dt;
        let live_e = c.last().unwrap().end_dt;
        if let Some(last) = mono_clusters.last_mut()
            && ep_lo < last.ep_hi - 2.0
        {
            last.live_spans.push((live_s, live_e));
            last.ep_hi = last.ep_hi.max(ep_hi);
            continue;
        }
        mono_clusters.push(MonoCluster {
            ins_dt: live_s,
            live_spans: vec![(live_s, live_e)],
            ep_lo,
            ep_hi,
        });
    }

    let ep_start_all = sc.ep_start_sec;
    let ep_end_all = sc.ep_end_sec;

    if mono_clusters.len() <= 1
        || (ep_end_all - ep_start_all) < (mono_clusters.len() as f64 + 0.05)
    {
        let all_live_spans: Vec<(NaiveDateTime, NaiveDateTime)> = mono_clusters
            .iter()
            .flat_map(|mc| mc.live_spans.iter().map(|&(s, e)| (s - pad, e + pad)))
            .collect();
        let ins_dt = mono_clusters[0].ins_dt;
        let target = format!(
            "chunk_{}_{ep_id}_{scene_id:02}.mp4",
            ins_dt.format("%Y%m%d_%H%M%S")
        );
        return Some(CueModePlan {
            live_spans: all_live_spans,
            ep_slices: vec![PlannedEpSlice {
                ep_start_sec: ep_start_all,
                ep_end_sec: ep_end_all,
                insert_dt: ins_dt,
                target_name: target,
            }],
        });
    }

    let n_clusters = mono_clusters.len();
    let mut cuts: Vec<f64> = Vec::with_capacity(n_clusters + 1);
    cuts.push(ep_start_all);
    for (idx, pair) in mono_clusters.windows(2).enumerate() {
        let cut_idx = idx + 1;
        let raw_mid = round3((pair[0].ep_hi + pair[1].ep_lo) / 2.0);
        let lo = cuts.last().copied().unwrap() + 1.0;
        let hi = ep_end_all - (n_clusters - cut_idx) as f64;
        let mid = if lo <= hi {
            round3(raw_mid.clamp(lo, hi))
        } else {
            round3(lo)
        };
        cuts.push(mid);
    }
    cuts.push(ep_end_all);

    let mut live_spans: Vec<(NaiveDateTime, NaiveDateTime)> = Vec::new();
    let mut ep_slices: Vec<PlannedEpSlice> = Vec::new();

    for (idx, mc) in mono_clusters.iter().enumerate() {
        let ep_s = cuts[idx];
        let ep_e = cuts[idx + 1];
        if (ep_e - ep_s) < 0.5 {
            continue;
        }
        for &(ls, le) in &mc.live_spans {
            live_spans.push((ls - pad, le + pad));
        }
        let part_idx = idx + 1;
        let part_name = format!(
            "chunk_{}_{ep_id}_{scene_id:02}{part_idx:02}.mp4",
            mc.ins_dt.format("%Y%m%d_%H%M%S")
        );
        ep_slices.push(PlannedEpSlice {
            ep_start_sec: round3(ep_s),
            ep_end_sec: round3(ep_e),
            insert_dt: mc.ins_dt,
            target_name: part_name,
        });
    }

    if ep_slices.is_empty() {
        None
    } else {
        Some(CueModePlan {
            live_spans,
            ep_slices,
        })
    }
}

fn dir_has_chunk_files(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.file_name()
            .to_str()
            .is_some_and(|n| n.starts_with("chunk_"))
    })
}

struct PlannedExport {
    scene_id: usize,
    ep_start_sec: f64,
    ep_end_sec: f64,
    insert_dt: NaiveDateTime,
    target_name: String,
    ep_status: String,
}

pub fn apply_merge_with_ops(
    alignment_path: &Path,
    segments_dir: &Path,
    replaced_root: &Path,
    cfg: &MergeConfig,
    probe_fn: &dyn Fn(&Path) -> f64,
    encode_fn: EncodeSliceFn<'_>,
) -> Result<()> {
    let align_raw = fs::read_to_string(alignment_path)
        .with_context(|| format!("failed to read alignment JSON {}", alignment_path.display()))?;
    let alignment: AlignmentPlan = serde_json::from_str(&align_raw)
        .with_context(|| format!("failed to parse alignment JSON {}", alignment_path.display()))?;

    let ep_id = alignment.episode_id.clone();
    let Some(video_path) = alignment
        .video_path
        .as_deref()
        .map(PathBuf::from)
        .filter(|p| p.exists())
    else {
        bail!("Episode video not found: {:?}", alignment.video_path);
    };

    let sidecar_path = alignment
        .sidecar_path
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| alignment_path.with_file_name(format!("{ep_id}_sidecar.json")));
    if !sidecar_path.exists() {
        bail!("Sidecar JSON not found: {}", sidecar_path.display());
    }
    let sidecar_raw = fs::read_to_string(&sidecar_path)
        .with_context(|| format!("failed to read sidecar JSON {}", sidecar_path.display()))?;
    let sidecar: EpisodeSidecar = serde_json::from_str(&sidecar_raw)
        .with_context(|| format!("failed to parse sidecar JSON {}", sidecar_path.display()))?;

    let ep_srt_cues: Vec<(f64, f64, String)> = sidecar
        .cues
        .iter()
        .filter(|c| !c.is_sdh_only && !c.text.trim().is_empty())
        .map(|c| {
            let txt = match c.speaker.as_deref().filter(|s| !s.is_empty()) {
                Some(spk) => format!("[{spk}] {}", c.text),
                None => c.text.clone(),
            };
            (c.start, c.end, txt)
        })
        .collect();

    let backup_dir = replaced_root.join(&ep_id);
    let manifest_path = backup_dir.join("manifest.json");
    if manifest_path.exists() || dir_has_chunk_files(&backup_dir) {
        bail!(
            "{ep_id} already has merge data in {}. Run `--revert {ep_id}` before re-applying.",
            backup_dir.display()
        );
    }

    fs::create_dir_all(&backup_dir)?;
    fs::create_dir_all(segments_dir)?;

    // 1. Plan per-scene livestream replacements and episode slice exports
    let live_chunks =
        collect_livestream_chunks_with_probe(segments_dir, None, None, None, false, probe_fn);
    let mut replaced_by_chunk: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    let chunk_lookup: HashMap<String, _> = live_chunks
        .iter()
        .map(|c| (c.name.clone(), c.clone()))
        .collect();
    let kept_lookup: HashMap<String, Vec<(f64, f64)>> = live_chunks
        .iter()
        .map(|c| (c.name.clone(), load_chunk_kept_segments(&c.path)))
        .collect();
    let mut planned_ep_exports: Vec<PlannedExport> = Vec::new();
    let use_exclusive = cfg.exclusive_cues || alignment.exclusive_cues;

    if use_exclusive {
        println!(
            "[Merge] Exclusive-cues mode: spoken livestream chunks stay untouched; \
             inserting only unmatched DR / blackout / mid-conversation-mute spans."
        );
        let has_precomputed = alignment.scenes.iter().any(|s| !s.exclusive_spans.is_empty());
        if !has_precomputed && !alignment.exclusive_cues {
            println!(
                "[Merge Notice] Alignment JSON predates --exclusive-cues; inserting EPISODE_ONLY \
                 scenes only. Re-run `episode-align --episode ... --exclusive-cues` for \
                 mid-conversation mute and embedded Diary Room extraction."
            );
        }

        for sc in &alignment.scenes {
            if sc.status == "SKIP_WRAPPER" && !cfg.include_wrappers {
                continue;
            }
            if has_precomputed || alignment.exclusive_cues {
                for ex in &sc.exclusive_spans {
                    let ins_dt = parse_iso_dt(&ex.insert_dt_iso)
                        .unwrap_or_else(|_| Local::now().naive_local());
                    planned_ep_exports.push(PlannedExport {
                        scene_id: sc.scene_id,
                        ep_start_sec: ex.ep_start_sec,
                        ep_end_sec: ex.ep_end_sec,
                        insert_dt: ins_dt,
                        target_name: ex.target_chunk_name.clone(),
                        ep_status: "EPISODE_ONLY".to_string(),
                    });
                }
            } else if sc.status == "EPISODE_ONLY"
                && let Some(ref target_name) = sc.target_chunk_name
            {
                let ins_dt = sc
                    .insert_dt_iso
                    .as_deref()
                    .and_then(|s| parse_iso_dt(s).ok())
                    .unwrap_or_else(|| Local::now().naive_local());
                planned_ep_exports.push(PlannedExport {
                    scene_id: sc.scene_id,
                    ep_start_sec: sc.ep_start_sec,
                    ep_end_sec: sc.ep_end_sec,
                    insert_dt: ins_dt,
                    target_name: target_name.clone(),
                    ep_status: "EPISODE_ONLY".to_string(),
                });
            }
        }

        // Only replace pure [PRODUCTION MUTE] silent chunks when inserted voiced spans cover >= 70%
        for ch in &live_chunks {
            if !is_prod_mute_chunk(&ch.path) {
                continue;
            }
            let kept = kept_lookup.get(&ch.name).map(Vec::as_slice).unwrap_or(&[]);
            let mut ov_spans: Vec<(f64, f64)> = Vec::new();
            for exp in &planned_ep_exports {
                let exp_end = exp.insert_dt + td_secs((exp.ep_end_sec - exp.ep_start_sec).max(0.0));
                for (ts, te) in wall_span_to_trimmed_spans(
                    exp.insert_dt,
                    exp_end,
                    ch.start_dt,
                    ch.duration_sec,
                    kept,
                ) {
                    if (te - ts) >= 0.5 {
                        ov_spans.push((ts, te));
                    }
                }
            }
            let covered: f64 = merge_intervals(&ov_spans, 1.0)
                .into_iter()
                .map(|(a, b)| b - a)
                .sum();
            if covered >= ch.duration_sec * 0.70 {
                replaced_by_chunk.insert(ch.name.clone(), vec![(0.0, ch.duration_sec)]);
            }
        }
    } else {
        for sc in &alignment.scenes {
            if sc.status == "SKIP_WRAPPER" && !cfg.include_wrappers {
                continue;
            }
            let sc_id = sc.scene_id;
            let sc_status = sc.status.clone();

            if sc_status == "MATCHED_LIVE"
                && let Some(ref m) = sc.matched
            {
                let use_cue_split = cfg.merge_mode == MergeMode::Cue
                    || (cfg.keep_extended_ratio > 0.0
                        && m.live_coverage_ratio < cfg.keep_extended_ratio);
                let cue_plan = if use_cue_split {
                    plan_cue_mode_scene(sc, &ep_id, cfg.merge_cue_gap, cfg.merge_cue_pad)
                } else {
                    None
                };
                if use_cue_split && cue_plan.is_none() {
                    println!(
                        "[Merge Notice] Scene {sc_id:02} fell back to scene mode \
                         (re-run --episode if alignment JSON predates per-cue ep timestamps)."
                    );
                }

                if let Some(cp) = cue_plan {
                    if cp.ep_slices.len() > 1 {
                        println!(
                            "[Merge Cue-Mode] Scene {sc_id:02}: split into {} sub-cluster(s), \
                             preserving un-aired livestream gaps > {:.0}s.",
                            cp.ep_slices.len(),
                            cfg.merge_cue_gap
                        );
                    }
                    for (ls, le) in cp.live_spans {
                        for ch in &live_chunks {
                            let kept = kept_lookup.get(&ch.name).map(Vec::as_slice).unwrap_or(&[]);
                            for (rel_s, rel_e) in wall_span_to_trimmed_spans(
                                ls,
                                le,
                                ch.start_dt,
                                ch.duration_sec,
                                kept,
                            ) {
                                if (rel_e - rel_s) >= 0.5 {
                                    replaced_by_chunk
                                        .entry(ch.name.clone())
                                        .or_default()
                                        .push((rel_s, rel_e));
                                }
                            }
                        }
                    }
                    for part in cp.ep_slices {
                        planned_ep_exports.push(PlannedExport {
                            scene_id: sc_id,
                            ep_start_sec: part.ep_start_sec,
                            ep_end_sec: part.ep_end_sec,
                            insert_dt: part.insert_dt,
                            target_name: part.target_name,
                            ep_status: sc_status.clone(),
                        });
                    }
                    continue;
                }

                let ls = parse_iso_dt(&m.live_start_iso)?;
                let le = parse_iso_dt(&m.live_end_iso)?;
                for ch in &live_chunks {
                    let kept = kept_lookup.get(&ch.name).map(Vec::as_slice).unwrap_or(&[]);
                    for (rel_s, rel_e) in wall_span_to_trimmed_spans(
                        ls,
                        le,
                        ch.start_dt,
                        ch.duration_sec,
                        kept,
                    ) {
                        if (rel_e - rel_s) >= 0.5 {
                            replaced_by_chunk
                                .entry(ch.name.clone())
                                .or_default()
                                .push((rel_s, rel_e));
                        }
                    }
                }
            }

            if let Some(ref target_name) = sc.target_chunk_name {
                let ins_dt = sc
                    .insert_dt_iso
                    .as_deref()
                    .and_then(|s| parse_iso_dt(s).ok())
                    .unwrap_or_else(|| Local::now().naive_local());
                planned_ep_exports.push(PlannedExport {
                    scene_id: sc_id,
                    ep_start_sec: sc.ep_start_sec,
                    ep_end_sec: sc.ep_end_sec,
                    insert_dt: ins_dt,
                    target_name: target_name.clone(),
                    ep_status: sc_status,
                });
            }
        }
    }

    let mut moved_files: Vec<MovedFileRecord> = Vec::new();
    let mut created_files: Vec<String> = Vec::new();
    let mut encoded_scenes = 0usize;

    let work_result: Result<()> = (|| {
        // 2. Move replaced livestream chunks to backup & preserve non-overlapping head/tail slices
        for (cname, raw_spans) in replaced_by_chunk {
            let ch = &chunk_lookup[&cname];
            let merged_rep = merge_intervals(&raw_spans, 1.0);

            let mut keep_spans: Vec<(f64, f64)> = Vec::new();
            let mut cursor = 0.0_f64;
            for (rs, re_t) in merged_rep {
                if (rs - cursor) >= cfg.min_remainder_sec {
                    keep_spans.push((cursor, rs));
                }
                cursor = cursor.max(re_t);
            }
            if (ch.duration_sec - cursor) >= cfg.min_remainder_sec {
                keep_spans.push((cursor, ch.duration_sec));
            }

            let orig_srt = ch.path.with_extension("srt");
            let orig_json = ch.path.with_extension("json");
            let orig_cues = if orig_srt.exists() {
                parse_srt_file(&orig_srt)?
            } else {
                Vec::new()
            };

            let bak_mp4 = backup_dir.join(&ch.name);
            move_file(&ch.path, &bak_mp4)?;
            moved_files.push(MovedFileRecord {
                original: ch.path.display().to_string(),
                backup: bak_mp4.display().to_string(),
            });

            if orig_srt.exists() {
                let bak_srt = backup_dir.join(orig_srt.file_name().unwrap());
                move_file(&orig_srt, &bak_srt)?;
                moved_files.push(MovedFileRecord {
                    original: orig_srt.display().to_string(),
                    backup: bak_srt.display().to_string(),
                });
            }

            if orig_json.exists() {
                let bak_json = backup_dir.join(orig_json.file_name().unwrap());
                move_file(&orig_json, &bak_json)?;
                moved_files.push(MovedFileRecord {
                    original: orig_json.display().to_string(),
                    backup: bak_json.display().to_string(),
                });
            }

            let kept = kept_lookup.get(&ch.name).map(Vec::as_slice).unwrap_or(&[]);
            for (k_idx, (ks, ke)) in keep_spans.into_iter().enumerate() {
                let adj_dt = ch.start_dt + td_secs(trimmed_to_orig_sec(ks, kept, false));
                let tag = if ks <= 0.1 {
                    "head".to_string()
                } else if ke >= ch.duration_sec - 0.1 {
                    "tail".to_string()
                } else {
                    format!("keep{k_idx}")
                };
                let part_mp4 = segments_dir.join(format!(
                    "chunk_{}_{ep_id}_{tag}.mp4",
                    adj_dt.format("%Y%m%d_%H%M%S")
                ));
                let part_srt = part_mp4.with_extension("srt");
                if encode_fn(&bak_mp4, ks, ke - ks, &part_mp4, cfg.codec, cfg.cq) {
                    created_files.push(part_mp4.display().to_string());
                    slice_srt_for_window(&orig_cues, ks, ke, &part_srt)?;
                    created_files.push(part_srt.display().to_string());
                    let part_json =
                        write_trimmer_sidecar_json(&part_mp4, &part_srt, adj_dt, false, None)?;
                    created_files.push(part_json.display().to_string());
                }
            }
        }

        // 3. Encode kept episode scenes (or cue-mode sub-slices) into segments/
        let mut used_targets: HashSet<String> = HashSet::new();
        let marker = format!("_{ep_id}_");
        for exp in planned_ep_exports {
            let mut ep_dt = exp.insert_dt;
            let mut target_name = exp.target_name;
            while used_targets.contains(&target_name) || segments_dir.join(&target_name).exists() {
                ep_dt += td_secs(1.0);
                let suffix = target_name
                    .split_once(&marker)
                    .map_or(target_name.as_str(), |(_, rhs)| rhs)
                    .to_string();
                target_name = format!("chunk_{}_{ep_id}_{suffix}", ep_dt.format("%Y%m%d_%H%M%S"));
            }
            used_targets.insert(target_name.clone());

            let out_mp4 = segments_dir.join(&target_name);
            let out_srt = out_mp4.with_extension("srt");
            println!(
                "[Merge] Encoding scene {:02} ({}-{}) -> {target_name}",
                exp.scene_id,
                fmt_hms(exp.ep_start_sec),
                fmt_hms(exp.ep_end_sec)
            );
            if encode_fn(
                &video_path,
                exp.ep_start_sec,
                exp.ep_end_sec - exp.ep_start_sec,
                &out_mp4,
                cfg.codec,
                cfg.cq,
            ) {
                created_files.push(out_mp4.display().to_string());
                slice_srt_for_window(&ep_srt_cues, exp.ep_start_sec, exp.ep_end_sec, &out_srt)?;
                created_files.push(out_srt.display().to_string());
                let out_json = write_trimmer_sidecar_json(
                    &out_mp4,
                    &out_srt,
                    ep_dt,
                    true,
                    Some(&exp.ep_status),
                )?;
                created_files.push(out_json.display().to_string());
                encoded_scenes += 1;
            }
        }

        Ok(())
    })();

    // Always persist manifest when files were moved or created so `--revert` stays consistent
    if !moved_files.is_empty() || !created_files.is_empty() {
        let resolved_align = clean_abs_path(alignment_path);
        let manifest = MergeManifest {
            episode_id: ep_id.clone(),
            applied_at: Some(Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()),
            alignment_path: Some(resolved_align),
            moved_files,
            created_files,
        };
        let manifest_json = serde_json::to_string_pretty(&manifest)?;
        fs::write(&manifest_path, manifest_json).with_context(|| {
            format!("failed to write merge manifest {}", manifest_path.display())
        })?;
        println!(
            "[Done] Merged {ep_id}: encoded {encoded_scenes} episode scene(s), \
             archived {} replaced file(s) -> {}",
            manifest.moved_files.len(),
            backup_dir.display()
        );
    }

    work_result
}

pub fn apply_merge(
    alignment_path: &Path,
    segments_dir: &Path,
    replaced_root: &Path,
    cfg: &MergeConfig,
) -> Result<()> {
    apply_merge_with_ops(
        alignment_path,
        segments_dir,
        replaced_root,
        cfg,
        &probe_duration_safe,
        &encode_slice,
    )
}