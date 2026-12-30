use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use chrono::{Duration, NaiveDate, NaiveDateTime};
use clap::Parser;
use media_core::probe::probe_media_duration_cached;
use media_core::{RuntimeDirs, chunk_name_regex};
use overlap_detector::inference::{
    OrtOverlapModel, default_model_path as default_overlap_model_path,
};
use overlap_detector::{OverlapConfig, OverlapModel};
use speaker_id::npy::atomic_write_text;
use speaker_id::{SpeakerIdentifier, default_voiceprints_dir};
use trimmer::transcribe::{NativeWhisperConfig, NativeWhisperTranscriber};
use trimmer::{
    TrimmerConfig, TrimmerEngine, episode_scene_chunk_re, parse_catchup_15m_start_dt,
    split_15m_to_chunks,
};

#[derive(Parser, Debug)]
#[command(
    name = "trimmer",
    about = "BBAU 26 offline stream trimmer, subtitle generator, and housemate filter."
)]
struct Cli {
    /// Folder of catchup recordings (or a single .mp4/.mkv/.ts file) to split and trim.
    input_path: Option<PathBuf>,

    #[arg(long = "backlog-dir", alias = "input")]
    backlog_dir: Option<PathBuf>,

    #[arg(long = "no-mute")]
    no_mute: bool,

    #[arg(long)]
    burn: bool,

    #[arg(long, num_args = 0..=1, default_missing_value = "10")]
    merge: Option<usize>,

    #[arg(long = "flush-merge")]
    flush_merge: bool,

    #[arg(long = "allow-mixed-res")]
    allow_mixed_res: bool,

    #[arg(long = "beam-size", default_value_t = 5)]
    beam_size: usize,

    #[arg(long = "cut-actor")]
    cut_actors: Vec<String>,

    #[arg(long = "keep-actor")]
    keep_actors: Vec<String>,

    #[arg(long = "keep-actor-gap", default_value_t = 15.0)]
    keep_actor_gap: f64,

    #[arg(long = "keep-actor-solo")]
    keep_actor_solo: bool,

    #[arg(long = "identify-speakers")]
    identify_speakers: bool,

    #[arg(long = "voiceprints-dir")]
    voiceprints_dir: Option<PathBuf>,

    #[arg(long = "speaker-min-sim", default_value_t = 0.45)]
    speaker_min_sim: f64,

    #[arg(long = "speaker-margin", default_value_t = 0.03)]
    speaker_margin: f64,

    #[arg(long = "speaker-merge-gap", default_value_t = 6.0)]
    speaker_merge_gap: f64,

    #[arg(long = "wespeaker-onnx")]
    wespeaker_onnx: Option<PathBuf>,

    #[arg(long = "cut-overlap")]
    cut_overlap: bool,

    #[arg(long = "overlap-min-sec", default_value_t = 0.6)]
    overlap_min_sec: f64,

    #[arg(long = "overlap-gap", default_value_t = 2.5)]
    overlap_gap: f64,

    #[arg(long = "overlap-threshold", default_value_t = 0.50)]
    overlap_threshold: f64,

    #[arg(long = "overlap-min-solo", default_value_t = 4.0)]
    overlap_min_solo: f64,

    #[arg(long = "overlap-max-chunk-ratio", default_value_t = 0.25)]
    overlap_max_chunk_ratio: f64,

    #[arg(long = "whisper-model")]
    whisper_model: Option<PathBuf>,

    #[arg(long = "silero-vad-onnx")]
    silero_vad_onnx: Option<PathBuf>,

    #[arg(long = "whisper-cpu")]
    whisper_cpu: bool,

    #[arg(long = "whisper-gpu-device", default_value_t = 0)]
    whisper_gpu_device: i32,

    #[arg(long = "whisper-flash-attn")]
    whisper_flash_attn: bool,

    #[arg(long = "whisper-verbose")]
    whisper_verbose: bool,
}

fn split_csv(raw: &[String]) -> Vec<String> {
    raw.iter()
        .flat_map(|s| s.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn resolve_model_file(explicit: Option<PathBuf>, dirs: &RuntimeDirs, candidates: &[&str]) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    let mut roots = vec![dirs.base_dir.join("models")];
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push(dir.join("models"));
    }
    for root in &roots {
        for name in candidates {
            let cand = root.join(name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    roots[0].join(candidates[0])
}

fn collect_media_files_recursive(root: &Path, out: &mut Vec<PathBuf>) {
    if root.is_file() {
        out.push(root.to_path_buf());
        return;
    }
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_media_files_recursive(&p, out);
        } else if p.is_file()
            && p.extension().is_some_and(|e| {
                matches!(
                    e.to_string_lossy().to_lowercase().as_str(),
                    "mp4" | "mkv" | "ts"
                )
            })
        {
            out.push(p);
        }
    }
}

fn import_backlog(root: &Path, dirs: &RuntimeDirs) -> Result<()> {
    let manifest_path = dirs.chunk_dir.join(".backlog_imported.json");
    let mut imported: HashSet<String> = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
        .map(|v| v.into_iter().collect())
        .unwrap_or_default();

    let mut candidates = Vec::new();
    collect_media_files_recursive(root, &mut candidates);

    let mut discovered: Vec<(NaiveDateTime, u32, PathBuf)> = Vec::new();
    let mut generic_files: Vec<PathBuf> = Vec::new();
    for mp4 in candidates {
        if let Some((start_dt, seq)) = parse_catchup_15m_start_dt(&mp4) {
            discovered.push((start_dt, seq, mp4));
        } else {
            generic_files.push(mp4);
        }
    }

    discovered.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.file_name().cmp(&b.2.file_name()))
    });

    if !generic_files.is_empty() {
        let mut cursor_dt = discovered
            .last()
            .map(|(dt, _, _)| *dt + Duration::minutes(15))
            .unwrap_or_else(|| {
                NaiveDate::from_ymd_opt(2026, 1, 1)
                    .unwrap()
                    .and_hms_opt(0, 0, 0)
                    .unwrap()
            });
        for (idx, mp4) in generic_files.into_iter().enumerate() {
            let dur = probe_media_duration_cached(&mp4, 900.0).max(60.0);
            discovered.push((cursor_dt, (idx + 1) as u32, mp4));
            cursor_dt += Duration::seconds(dur.ceil() as i64 + 1);
        }
    }

    let pending: Vec<_> = discovered
        .iter()
        .filter(|(_, _, p)| {
            let key = fs::canonicalize(p)
                .unwrap_or_else(|_| p.clone())
                .to_string_lossy()
                .into_owned();
            !imported.contains(&key)
        })
        .collect();
    println!(
        "[Backlog] Found {} input file(s) ({} pending import).",
        discovered.len(),
        pending.len()
    );

    for (start_dt, _, mp4) in pending {
        let fname = mp4
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file");
        println!(
            "[Backlog] Splitting {fname} ({})...",
            start_dt.format("%Y-%m-%d %H:%M")
        );
        let (prom, skip) = split_15m_to_chunks(mp4, *start_dt, dirs)?;
        if (prom + skip) > 0 {
            let key = fs::canonicalize(mp4)
                .unwrap_or_else(|_| mp4.clone())
                .to_string_lossy()
                .into_owned();
            imported.insert(key);
            let mut sorted: Vec<String> = imported.iter().cloned().collect();
            sorted.sort();
            atomic_write_text(&manifest_path, &serde_json::to_string_pretty(&sorted)?)?;
            println!("[Backlog] {fname} -> promoted {prom} chunk(s) ({skip} existing).");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let dirs = RuntimeDirs::default_from_env();
    dirs.ensure_dirs()?;

    let vp_dir = cli
        .voiceprints_dir
        .clone()
        .unwrap_or_else(default_voiceprints_dir);
    let cut_actors = split_csv(&cli.cut_actors);
    let keep_actors = split_csv(&cli.keep_actors);
    let identify_speakers =
        cli.identify_speakers || !cut_actors.is_empty() || !keep_actors.is_empty();

    let cfg = TrimmerConfig {
        filler_dir: dirs.base_dir.join("filler_cams"),
        dirs: dirs.clone(),
        voiceprints_dir: vp_dir.clone(),
        burn: cli.burn,
        merge_batch_size: cli.merge,
        flush_merge: cli.flush_merge,
        allow_mixed_res: cli.allow_mixed_res,
        beam_size: cli.beam_size.max(1),
        no_mute: cli.no_mute,
        identify_speakers,
        cut_actors,
        keep_actors,
        keep_actor_gap: cli.keep_actor_gap,
        keep_actor_solo: cli.keep_actor_solo,
        speaker_min_sim: cli.speaker_min_sim,
        speaker_margin: cli.speaker_margin,
        speaker_merge_gap: cli.speaker_merge_gap,
        cut_overlap: cli.cut_overlap,
        overlap_cfg: OverlapConfig {
            prob_threshold: cli.overlap_threshold,
            min_overlap_sec: cli.overlap_min_sec,
            merge_gap_sec: cli.overlap_gap,
            min_solo_sec: cli.overlap_min_solo,
            max_chunk_ratio: cli.overlap_max_chunk_ratio,
            ..Default::default()
        },
    };

    if let Some(backlog) = cli.backlog_dir.or(cli.input_path) {
        if backlog.exists() {
            import_backlog(&backlog, &dirs)?;
        } else {
            eprintln!("[Backlog Warning] Input path not found: {}", backlog.display());
        }
    }

    let model_path = resolve_model_file(
        cli.whisper_model,
        &dirs,
        &[
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo-q8_0.bin",
            "ggml-large-v3-turbo.bin",
        ],
    );
    let vad_path = resolve_model_file(cli.silero_vad_onnx, &dirs, &["silero_vad.onnx"]);

    let whisper_cfg = NativeWhisperConfig {
        model_path,
        vad_model_path: Some(vad_path),
        use_gpu: !cli.whisper_cpu,
        gpu_device: cli.whisper_gpu_device,
        flash_attn: cli.whisper_flash_attn,
        verbose_logs: cli.whisper_verbose,
        ..Default::default()
    };
    let transcriber = Arc::new(NativeWhisperTranscriber::new(whisper_cfg));
    let sid = Arc::new(SpeakerIdentifier::new(vp_dir, "english", cli.wespeaker_onnx));
    let overlap_model: Option<Box<dyn OverlapModel<Error = anyhow::Error> + Send>> =
        if cli.cut_overlap {
            let ov_rel = default_overlap_model_path();
            let ov_path = if dirs.base_dir.join(&ov_rel).is_file() {
                dirs.base_dir.join(&ov_rel)
            } else if let Ok(exe) = env::current_exe()
                && let Some(dir) = exe.parent()
                && dir.join(&ov_rel).is_file()
            {
                dir.join(&ov_rel)
            } else {
                dirs.base_dir.join(&ov_rel)
            };
            Some(Box::new(OrtOverlapModel::load(&ov_path)?))
        } else {
            None
        };
    let engine = TrimmerEngine::new(cfg, transcriber, sid, overlap_model);

    let already_processed = engine.load_existing_index();
    let rx = chunk_name_regex();
    let ep_rx = episode_scene_chunk_re();
    let mut chunks: Vec<PathBuf> = fs::read_dir(&dirs.chunk_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| {
                    rx.is_match(n) && !ep_rx.is_match(n) && !already_processed.contains(n)
                })
                && fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0)
        })
        .collect();
    chunks.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

    println!(
        "[Trimmer] Indexed {} ready chunk(s); found {} unprocessed chunk(s) in {}.",
        already_processed.len(),
        chunks.len(),
        dirs.chunk_dir.display()
    );
    for chunk in chunks {
        let name = chunk
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("chunk.mp4");
        match engine.process_chunk(&chunk) {
            Ok(()) => println!("[Trimmer] Processed {name}"),
            Err(e) => eprintln!("[Trimmer Error] {name}: {e}"),
        }
    }

    if engine.cfg.merge_batch_size.is_some() {
        let merged = engine.merge_available_batches(engine.cfg.flush_merge)?;
        if !merged.is_empty() {
            println!("[Merger] Created {} merged batch file(s).", merged.len());
        }
    }

    let st = engine.stats.lock().unwrap().clone();
    println!(
        "[Trimmer] Complete. Processed={} | Mutes={} ({:.1}s) | Events={} | Swears={} | Drama={}",
        st.processed, st.mute_count, st.mute_seconds, st.cam_events, st.swear_count, st.drama_count
    );
    Ok(())
}