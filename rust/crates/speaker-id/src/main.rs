use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use chrono::{Duration, NaiveDateTime};
use clap::{Parser, Subcommand};
use regex::Regex;
use serde_json::{Value, json};

use speaker_id::intervals::{
    CutActorConfig, KeepActorConfig, find_cut_actor_intervals, find_keep_actor_cut_intervals,
};
use speaker_id::npy::atomic_write_text;
use speaker_id::{
    EnrollRequest, IdentifyOptions, SpeakerIdentifier, TranscriptCue, chunk_exact_re,
    decode_pcm_16k, default_voiceprints_dir, format_speaker_srt_text, format_srt_time,
    parse_chunk_start_dt, parse_srt_file, probe_media_duration, slugify_actor,
};

fn speaker_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\[[^\]]+\]\s+").unwrap())
}

#[derive(Parser, Debug)]
#[command(
    name = "speakers-cli",
    about = "Standalone CLI for enrolling, verifying, and auditing speaker voiceprints."
)]
struct Cli {
    /// Voiceprints directory (defaults to ./voice or ~/.comfort_watch/voiceprints).
    #[arg(long = "voiceprints-dir")]
    voiceprints_dir: Option<PathBuf>,

    /// Segments directory containing chunk_*.mp4 / .json / .srt files.
    #[arg(long = "segments-dir", default_value = "segments")]
    segments_dir: PathBuf,

    /// Optional explicit WeSpeaker ONNX model path.
    #[arg(long = "wespeaker-onnx")]
    wespeaker_onnx: Option<PathBuf>,

    /// Model alias or repo ID (default: english -> voxceleb_resnet34_LM.onnx).
    #[arg(long = "model", default_value = "english")]
    model: String,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// List enrolled speakers and consistency scores.
    List,

    /// Enroll a voice sample from a chunk or media file.
    Enroll {
        chunk: String,
        actor: String,
        start: String,
        end: String,
        #[arg(long, default_value = "")]
        text: String,
        #[arg(long, default_value = "BBAU Livestream")]
        series: String,
        #[arg(long = "reassigned-from")]
        reassigned_from: Option<String>,
        #[arg(long)]
        original: bool,
        #[arg(long)]
        reprocess: bool,
    },

    /// Dry-run CPU speaker ID on existing chunk sidecars (no Whisper).
    Verify {
        chunks: Vec<String>,
        #[arg(long, default_value_t = 5)]
        last: usize,
        #[arg(long = "min-sim", default_value_t = 0.45)]
        min_sim: f64,
        #[arg(long, default_value_t = 0.03)]
        margin: f64,
        #[arg(long = "merge-gap", default_value_t = 6.0)]
        merge_gap: f64,
        #[arg(long = "cut-actor")]
        cut_actor: Vec<String>,
        #[arg(long = "keep-actor")]
        keep_actor: Vec<String>,
        #[arg(long = "keep-actor-gap", default_value_t = 15.0)]
        keep_actor_gap: f64,
        #[arg(long = "keep-actor-solo")]
        keep_actor_solo: bool,
        #[arg(long)]
        original: bool,
        #[arg(long = "cut-overlap")]
        cut_overlap: bool,
        #[arg(long)]
        write: bool,
    },

    /// Summarize speaker counts and similarity distributions across recent sidecars.
    Audit {
        #[arg(long, default_value_t = 30)]
        last: usize,
    },

    /// List or delete enrolled samples and rebuild voiceprint.npy.
    RemoveSample {
        actor: String,
        sample_id: Option<String>,
        #[arg(long)]
        all: bool,
    },
}

fn parse_timestamp(raw: &str) -> Result<f64> {
    let s = raw.trim().replace(',', ".");
    if !s.contains(':') {
        return s
            .parse::<f64>()
            .with_context(|| format!("invalid timestamp '{raw}'"));
    }
    let parts: Vec<f64> = s
        .split(':')
        .map(|p| p.parse::<f64>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("invalid timestamp '{raw}'"))?;
    match parts.len() {
        2 => Ok(parts[0] * 60.0 + parts[1]),
        3 => Ok(parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]),
        _ => bail!("invalid timestamp '{raw}'"),
    }
}

fn resolve_media_path(spec: &str, segments_dir: &Path, use_original: bool) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Ok(direct.canonicalize().unwrap_or(direct));
    }
    let trimmed = spec.trim();
    let name = if trimmed.ends_with(".mp4") {
        trimmed.to_string()
    } else {
        format!("{trimmed}.mp4")
    };

    let dirs: Vec<PathBuf> = if use_original {
        vec![
            segments_dir.join("actor_trim"),
            segments_dir.join("trim"),
            segments_dir.join("ad_trim"),
            segments_dir.join("mute"),
            segments_dir.to_path_buf(),
        ]
    } else {
        vec![
            segments_dir.to_path_buf(),
            segments_dir.join("actor_trim"),
            segments_dir.join("trim"),
            segments_dir.join("ad_trim"),
            segments_dir.join("mute"),
        ]
    };
    for dir in dirs {
        let cand = dir.join(&name);
        if cand.is_file() && fs::metadata(&cand).is_ok_and(|m| m.len() > 0) {
            return Ok(cand.canonicalize().unwrap_or(cand));
        }
    }
    bail!("Could not locate media file or chunk: {spec}")
}

fn build_identifier(cli: &Cli) -> SpeakerIdentifier {
    let vp_dir = cli
        .voiceprints_dir
        .clone()
        .unwrap_or_else(default_voiceprints_dir);
    let onnx = cli.wespeaker_onnx.clone().or_else(|| {
        std::env::var("BBAU_WESPEAKER_ONNX")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    });
    SpeakerIdentifier::new(vp_dir, &cli.model, onnx)
}

fn split_actor_args(raw: &[String]) -> HashSet<String> {
    raw.iter()
        .flat_map(|entry| entry.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slugify_actor)
        .collect()
}

fn source_badge(src: Option<&str>) -> &'static str {
    match src {
        Some("global") => "G",
        Some("split") => "S",
        Some("local") => "L",
        Some("micro") => "M",
        Some("context") => "C",
        _ => " ",
    }
}

fn load_chunk_cues(mp4_path: &Path) -> Result<(Vec<TranscriptCue>, Option<Value>, Option<String>)> {
    let json_path = mp4_path.with_extension("json");
    if json_path.is_file() && fs::metadata(&json_path).is_ok_and(|m| m.len() > 0) {
        let raw = fs::read_to_string(&json_path)?;
        let data: Value = serde_json::from_str(&raw)?;
        for key in ["transcripts", "original_transcripts"] {
            if let Some(arr) = data.get(key).and_then(Value::as_array)
                && !arr.is_empty()
            {
                let cues: Vec<TranscriptCue> = arr
                    .iter()
                    .filter_map(|v| serde_json::from_value(v.clone()).ok())
                    .collect();
                if !cues.is_empty() {
                    return Ok((cues, Some(data), Some(key.to_string())));
                }
            }
        }
    }

    let srt_path = mp4_path.with_extension("srt");
    if srt_path.is_file() && fs::metadata(&srt_path).is_ok_and(|m| m.len() > 0) {
        let chunk_start = parse_chunk_start_dt(mp4_path);
        let cname = mp4_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("chunk.mp4")
            .to_string();
        let mut cues = Vec::new();
        for (s, e, raw_txt) in parse_srt_file(&srt_path)? {
            let flat = raw_txt.replace('\n', " ");
            let clean = speaker_prefix_re().replace(flat.trim(), "").trim().to_string();
            let mut extra = BTreeMap::new();
            extra.insert("chunk".to_string(), Value::String(cname.clone()));
            extra.insert("type".to_string(), Value::String("transcript".to_string()));
            let time = chunk_start.map(|dt| {
                (dt + Duration::microseconds((s * 1_000_000.0).round() as i64))
                    .format("%H:%M:%S")
                    .to_string()
            });
            cues.push(TranscriptCue {
                time,
                start: (s * 100.0).round() / 100.0,
                end: (e * 100.0).round() / 100.0,
                text: clean,
                speaker: None,
                speaker_slug: None,
                speaker_sim: None,
                speaker_source: None,
                extra,
                words: None,
                emb: None,
            });
        }
        return Ok((cues, None, None));
    }

    Ok((Vec::new(), None, None))
}

fn cmd_list(cli: &Cli) -> Result<()> {
    let sid = build_identifier(cli);
    let profiles = sid.load_profiles();
    println!("Voiceprints dir: {}", sid.voiceprints_dir().display());
    if profiles.is_empty() {
        println!("No enrolled speakers found.");
        return Ok(());
    }

    println!(
        "{:<22} {:<20} {:>7} {:>10} {:>8}  Model",
        "Actor", "Slug", "Samples", "Speech(s)", "Consist"
    );
    println!("{}", "-".repeat(78));

    let mut slugs: Vec<&String> = profiles.keys().collect();
    slugs.sort();
    for slug in slugs {
        let prof = &profiles[slug];
        let meta_path = sid.voiceprints_dir().join(slug).join("actor.json");
        let (speech_s, consist) = fs::read_to_string(&meta_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .map(|v| {
                (
                    v.get("speechSecUsed").and_then(Value::as_f64).unwrap_or(0.0),
                    v.get("consistencyScore")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                )
            })
            .unwrap_or((0.0, 0.0));
        println!(
            "{:<22} {:<20} {:>7} {:>10.2} {:>8.4}  {}",
            prof.actor, slug, prof.sample_count, speech_s, consist, prof.model
        );
    }
    Ok(())
}

fn cmd_audit(cli: &Cli, last: usize) -> Result<()> {
    let Ok(rd) = fs::read_dir(&cli.segments_dir) else {
        println!("No chunk sidecars found in {}.", cli.segments_dir.display());
        return Ok(());
    };
    let rx = chunk_exact_re();
    let mut json_files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"))
                && p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| rx.is_match(&format!("{stem}.mp4")))
        })
        .collect();
    json_files.sort();
    if last == 0 {
        json_files.clear();
    } else if json_files.len() > last {
        json_files = json_files[json_files.len() - last..].to_vec();
    }
    if json_files.is_empty() {
        println!("No chunk sidecars found in {}.", cli.segments_dir.display());
        return Ok(());
    }

    let mut scores: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut unassigned = 0usize;

    for jf in &json_files {
        let Ok(txt) = fs::read_to_string(jf) else {
            continue;
        };
        let Ok(data) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        let Some(rows) = data.get("transcripts").and_then(Value::as_array) else {
            continue;
        };
        for t in rows {
            if let Some(spk) = t
                .get("speaker")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                *counts.entry(spk.to_string()).or_insert(0) += 1;
                if let Some(sim) = t.get("speaker_sim").and_then(Value::as_f64) {
                    scores.entry(spk.to_string()).or_default().push(sim);
                }
            } else {
                unassigned += 1;
            }
        }
    }

    println!(
        "Audited {} chunk sidecar(s) in {}:",
        json_files.len(),
        cli.segments_dir.display()
    );
    for (spk, cnt) in counts {
        if let Some(vals) = scores.get_mut(&spk)
            && !vals.is_empty()
        {
            vals.sort_by(f64::total_cmp);
            let min_v = vals[0];
            let max_v = vals[vals.len() - 1];
            let mid = vals.len() / 2;
            let med = if vals.len().is_multiple_of(2) {
                (vals[mid - 1] + vals[mid]) * 0.5
            } else {
                vals[mid]
            };
            println!(
                "  {:<18} {:>4} cues  (min={min_v:.3}, med={med:.3}, max={max_v:.3})",
                spk, cnt
            );
        } else {
            println!("  {:<18} {:>4} cues", spk, cnt);
        }
    }
    println!("  {:<18} {:>4} cues", "Unassigned", unassigned);
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::List => cmd_list(&cli),
        Cmd::Audit { last } => cmd_audit(&cli, *last),
        Cmd::Enroll {
            chunk,
            actor,
            start,
            end,
            text,
            series,
            reassigned_from,
            original,
            reprocess,
        } => {
            let start_sec = parse_timestamp(start)?;
            let end_sec = parse_timestamp(end)?;
            if end_sec <= start_sec {
                bail!("Error: end time must be greater than start time.");
            }
            let media_path = resolve_media_path(chunk, &cli.segments_dir, *original)?;
            let audio_16k = decode_pcm_16k(&media_path)?;
            let sid = build_identifier(&cli);
            let cname = media_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(chunk);
            let manifest = sid.enroll_from_pcm(&EnrollRequest {
                actor: actor.trim(),
                audio_16k: &audio_16k,
                start_sec,
                end_sec,
                chunk_name: cname,
                text,
                series_title: series,
                reassigned_from: reassigned_from.as_deref(),
            })?;
            println!(
                "[Enrolled] {} ({}) | samples={} | speech={}s | consistency={}",
                manifest["actor"].as_str().unwrap_or(actor),
                manifest["actorSlug"].as_str().unwrap_or(""),
                manifest["sampleCount"],
                manifest["speechSecUsed"],
                manifest["consistencyScore"],
            );
            if *reprocess {
                println!(
                    "[Notice] --reprocess requires trimmer (Whisper + NVENC); \
                     voiceprint is saved and ready for trimmer."
                );
            }
            Ok(())
        }
        Cmd::Verify {
            chunks,
            last,
            min_sim,
            margin,
            merge_gap,
            cut_actor,
            keep_actor,
            keep_actor_gap,
            keep_actor_solo,
            original,
            cut_overlap,
            write,
        } => {
            let sid = build_identifier(&cli);
            let profiles = sid.load_profiles();
            if profiles.is_empty() {
                bail!(
                    "No voiceprints found in {}. Enroll samples first.",
                    sid.voiceprints_dir().display()
                );
            }

            let mut targets = Vec::new();
            if !chunks.is_empty() {
                for spec in chunks {
                    targets.push(resolve_media_path(spec, &cli.segments_dir, *original)?);
                }
            } else if let Ok(rd) = fs::read_dir(&cli.segments_dir) {
                let rx = chunk_exact_re();
                let mut all: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| rx.is_match(n))
                            && p.with_extension("json").is_file()
                    })
                    .collect();
                all.sort();
                if *last > 0 && all.len() > *last {
                    targets = all[all.len() - *last..].to_vec();
                } else if *last > 0 {
                    targets = all;
                }
            }
            if targets.is_empty() {
                bail!("No matching chunks found to verify.");
            }

            let cut_slugs = split_actor_args(cut_actor);
            let keep_slugs = split_actor_args(keep_actor);
            if *cut_overlap {
                println!(
                    "[Notice] For overlap cuts, run `overlap-detector.exe` directly on these chunks."
                );
            }

            let mut prev_end_dt: Option<NaiveDateTime> = None;
            let mut prev_spk: Option<String> = None;
            let mut prev_slug: Option<String> = None;
            let mut prev_active_slugs: HashSet<String> = HashSet::new();
            let mut prev_session_centroids: HashMap<String, Vec<f32>> = HashMap::new();
            let mut prev_ended_with_kept = false;

            for mp4_path in targets {
                let cname = mp4_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("chunk.mp4");
                let chunk_start = parse_chunk_start_dt(&mp4_path);
                let contiguous = match (chunk_start, prev_end_dt) {
                    (Some(cs), Some(pe)) => {
                        (cs.signed_duration_since(pe)
                            .num_microseconds()
                            .unwrap_or(i64::MAX)
                            .abs() as f64
                            / 1_000_000.0)
                            <= 5.0
                    }
                    _ => false,
                };
                if !contiguous {
                    prev_spk = None;
                    prev_slug = None;
                    prev_active_slugs.clear();
                    prev_session_centroids.clear();
                    prev_ended_with_kept = false;
                }

                let (cues, existing_json, json_key) = load_chunk_cues(&mp4_path)?;
                if cues.is_empty() {
                    println!("\n=== {cname} (no cues found) ===");
                    prev_end_dt = None;
                    continue;
                }

                let audio_16k = decode_pcm_16k(&mp4_path)?;
                let total_dur =
                    probe_media_duration(&mp4_path, audio_16k.len() as f64 / 16_000.0);

                let opts = IdentifyOptions {
                    min_sim: *min_sim,
                    margin: *margin,
                    prev_tail_speaker: prev_spk.clone(),
                    prev_tail_slug: prev_slug.clone(),
                    prev_active_slugs: prev_active_slugs.clone(),
                    prev_session_centroids: prev_session_centroids.clone(),
                    local_rescue: true,
                };
                let res = sid.identify_cues(&audio_16k, cues, &opts);
                let cues = res.cues;

                println!("\n=== {cname} ({} cues, {total_dur:.1}s) ===", cues.len());
                for c in &cues {
                    let spk = c.speaker.as_deref().unwrap_or("?");
                    let sim_str = c
                        .speaker_sim
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "  -  ".to_string());
                    let badge = source_badge(c.speaker_source.as_deref());
                    println!(
                        "  {:5.2}-{:5.2}s  [{:<12} {sim_str} {badge}]  {}",
                        c.start, c.end, spk, c.text
                    );
                }

                let iv_cues: Vec<_> = cues.iter().map(TranscriptCue::to_interval_cue).collect();
                if !keep_slugs.is_empty() {
                    let kcfg = KeepActorConfig {
                        total_dur,
                        bridge_gap_sec: *keep_actor_gap,
                        solo_only: *keep_actor_solo,
                        prev_ended_with_kept,
                        ..Default::default()
                    };
                    let (keep_cuts, keep_idxs) =
                        find_keep_actor_cut_intervals(&iv_cues, &keep_slugs, &kcfg);
                    let cut_total: f64 = keep_cuts.iter().map(|c| c.2).sum();
                    println!(
                        "  -> Keep-actor matched {} cue(s); would cut {} span(s) ({cut_total:.1}s): {:?}",
                        keep_idxs.len(),
                        keep_cuts.len(),
                        keep_cuts
                    );
                }
                if !cut_slugs.is_empty() {
                    let ccfg = CutActorConfig {
                        total_dur,
                        merge_gap_sec: *merge_gap,
                        ..Default::default()
                    };
                    let (intervals, cut_idxs) =
                        find_cut_actor_intervals(&iv_cues, &cut_slugs, &ccfg);
                    let cut_total: f64 = intervals.iter().map(|c| c.2).sum();
                    println!(
                        "  -> Would cut {} cue(s) in {} span(s) ({cut_total:.1}s): {:?}",
                        cut_idxs.len(),
                        intervals.len(),
                        intervals
                    );
                }

                if *write {
                    let srt_blocks: Vec<String> = cues
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            format!(
                                "{}\n{} --> {}\n{}\n",
                                i + 1,
                                format_srt_time(c.start),
                                format_srt_time(c.end),
                                format_speaker_srt_text(c)
                            )
                        })
                        .collect();
                    atomic_write_text(&mp4_path.with_extension("srt"), &srt_blocks.join("\n"))?;
                    if let (Some(mut data), Some(key)) = (existing_json, json_key) {
                        data[&key] = json!(cues);
                        atomic_write_text(
                            &mp4_path.with_extension("json"),
                            &serde_json::to_string_pretty(&data)?,
                        )?;
                    }
                    println!("  -> Updated sidecars for {cname}");
                }

                prev_end_dt = chunk_start.map(|cs| {
                    cs + Duration::microseconds((total_dur * 1_000_000.0).round() as i64)
                });
                if let Some(last_c) = cues.last()
                    && last_c.speaker.is_some()
                    && last_c.speaker_slug.is_some()
                    && (total_dur - last_c.end) <= merge_gap.max(5.0)
                {
                    prev_spk = last_c.speaker.clone();
                    prev_slug = last_c.speaker_slug.clone();
                } else {
                    prev_spk = None;
                    prev_slug = None;
                }
                prev_active_slugs = cues
                    .iter()
                    .filter(|c| c.end >= total_dur - 20.0)
                    .filter_map(|c| c.speaker_slug.clone())
                    .collect();
                prev_session_centroids = res.tail_session_centroids;
                prev_ended_with_kept = !keep_slugs.is_empty()
                    && cues.iter().any(|c| {
                        c.speaker_slug
                            .as_ref()
                            .is_some_and(|sl| keep_slugs.contains(sl))
                            && (total_dur - c.end) <= *keep_actor_gap
                    });
            }
            Ok(())
        }
        Cmd::RemoveSample {
            actor,
            sample_id,
            all,
        } => {
            let sid = build_identifier(&cli);
            let slug = slugify_actor(actor);
            let actor_dir = sid.voiceprints_dir().join(&slug);
            if !actor_dir.exists() {
                bail!("Actor directory not found: {}", actor_dir.display());
            }
            if *all {
                fs::remove_dir_all(&actor_dir)?;
                println!("[Removed] Deleted all voiceprint data for '{actor}' ({slug}).");
                return Ok(());
            }
            let samples_dir = actor_dir.join("samples");
            let Some(sid_target) = sample_id else {
                if samples_dir.is_dir() {
                    let mut jfs: Vec<PathBuf> = fs::read_dir(&samples_dir)?
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
                        .collect();
                    jfs.sort();
                    for jf in jfs {
                        let stem = jf.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                        if let Ok(txt) = fs::read_to_string(&jf)
                            && let Ok(rec) = serde_json::from_str::<Value>(&txt)
                        {
                            println!(
                                "  {stem}  ({} {}-{}s)  {}",
                                rec["episodeId"].as_str().unwrap_or(""),
                                rec["startSec"],
                                rec["endSec"],
                                rec["text"].as_str().unwrap_or("")
                            );
                        } else {
                            println!("  {stem}");
                        }
                    }
                }
                return Ok(());
            };

            let tj = samples_dir.join(format!("{sid_target}.json"));
            let tw = samples_dir.join(format!("{sid_target}.wav"));
            if !tj.exists() && !tw.exists() {
                bail!("Sample not found: {sid_target}");
            }
            let _ = fs::remove_file(&tj);
            let _ = fs::remove_file(&tw);

            match sid.rebuild_actor_manifest(actor, &slug)? {
                Some(m) => println!(
                    "[Rebuilt] {}: {} sample(s) remaining (consistency={:.4}).",
                    m["actor"].as_str().unwrap_or(actor),
                    m["sampleCount"],
                    m["consistencyScore"].as_f64().unwrap_or(0.0)
                ),
                None => println!("[Removed] Deleted last sample for '{slug}'; voiceprint cleared."),
            }
            Ok(())
        }
    }
}