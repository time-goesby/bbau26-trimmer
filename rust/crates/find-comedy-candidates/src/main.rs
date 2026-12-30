use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chrono::Local;
use clap::{Parser, ValueEnum};
use serde_json::{Value, json};

use find_comedy_candidates::gemini::{
    GeminiCallConfig, GeminiResolveConfig, build_gemini_sliding_windows,
    build_gemini_windows_from_candidates, build_tagged_transcript_index,
    call_gemini_refine_windows, resolve_gemini_scenes, write_line_index_json,
};
use find_comedy_candidates::{
    AudioBlock, CandidateItem, ChunkSelectArgs, RmsConfig, SAMPLE_RATE,
    build_chunk_audio_block_with_probe, build_single_file_block, collect_block_cues,
    deduplicate_candidates, detect_rms_spikes, detect_transcript_cues, episode_scene_chunk_re,
    filter_triggers_by_exclusions, group_chunks_into_blocks_with_probe, is_chunk_fully_excluded,
    load_episode_exclusion_windows, merge_block_triggers, probe_media_duration, round1,
    select_chunks, write_highlights_spec,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeviceChoice {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum GeminiMode {
    Candidates,
    Windows,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ExcludeMode {
    Scene,
    Cue,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SpecFormat {
    Wallclock,
    Chunk,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SortMode {
    Time,
    Score,
}

#[derive(Parser, Debug)]
#[command(
    about = "Chunk-aware comedy & drama candidate detector with RMS spikes, 6-category SRT scoring, episode exclusions, AI Studio prompt/line_index export, and Gemini API refinement."
)]
struct Args {
    #[arg(long = "segments-dir", default_value = "segments")]
    segments_dir: PathBuf,

    #[arg(long = "burned-dir", default_value = "burned")]
    burned_dir: PathBuf,

    #[arg(short = 'i', long)]
    input: Option<PathBuf>,

    #[arg(long)]
    srt: Option<PathBuf>,

    #[arg(long, num_args = 1..)]
    chunks: Option<Vec<String>>,

    #[arg(long)]
    after: Option<String>,

    #[arg(long)]
    since: Option<String>,

    #[arg(long)]
    until: Option<String>,

    #[arg(long)]
    day: Option<String>,

    #[arg(long)]
    date: Option<String>,

    #[arg(long)]
    hours: Option<f64>,

    #[arg(long)]
    last: Option<usize>,

    #[arg(long)]
    burned: bool,

    #[arg(long, value_enum, default_value_t = DeviceChoice::Auto)]
    device: DeviceChoice,

    #[arg(long = "hf-token")]
    hf_token: Option<String>,

    #[arg(long = "skip-panns")]
    skip_panns: bool,

    #[arg(long = "skip-pyannote")]
    skip_pyannote: bool,

    #[arg(long = "skip-rms")]
    skip_rms: bool,

    #[arg(long = "skip-srt")]
    skip_srt: bool,

    #[arg(long)]
    fast: bool,

    #[arg(long = "srt-only")]
    srt_only: bool,

    #[arg(long = "prefilter-banter")]
    prefilter_banter: bool,

    #[arg(long = "block-minutes", default_value_t = 30.0)]
    block_minutes: f64,

    #[arg(long = "max-chunk-gap", default_value_t = 90.0)]
    max_chunk_gap: f64,

    #[arg(long = "laugh-prob", default_value_t = 0.20)]
    laugh_prob: f64,

    #[arg(long = "rms-jump-db", default_value_t = 11.0)]
    rms_jump_db: f64,

    #[arg(long = "rms-min-db", default_value_t = -20.0)]
    rms_min_db: f64,

    #[arg(long = "min-turns", default_value_t = 12)]
    min_turns: usize,

    #[arg(long = "min-overlap", default_value_t = 4.0)]
    min_overlap: f64,

    #[arg(long = "pad-before", default_value_t = 8.0)]
    pad_before: f64,

    #[arg(long = "pad-after", default_value_t = 8.0)]
    pad_after: f64,

    #[arg(long = "merge-gap", default_value_t = 5.0)]
    merge_gap: f64,

    #[arg(long = "min-score", default_value_t = 2.0)]
    min_score: f64,

    #[arg(long = "keep-weak")]
    keep_weak: bool,

    #[arg(long = "gemini-refine")]
    gemini_refine: bool,

    #[arg(long = "gemini-mode", value_enum, default_value_t = GeminiMode::Candidates)]
    gemini_mode: GeminiMode,

    #[arg(long = "gemini-model", default_value = "gemini-4-hydrogen")]
    gemini_model: String,

    #[arg(long = "gemini-api-key")]
    gemini_api_key: Option<String>,

    #[arg(long = "gemini-thinking", default_value = "MEDIUM")]
    gemini_thinking: String,

    #[arg(long = "gemini-temperature", default_value_t = 0.2)]
    gemini_temperature: f64,

    #[arg(long = "gemini-context-sec", default_value_t = 90.0)]
    gemini_context_sec: f64,

    #[arg(long = "gemini-window-min", default_value_t = 30.0)]
    gemini_window_min: f64,

    #[arg(long = "gemini-overlap-min", default_value_t = 5.0)]
    gemini_overlap_min: f64,

    #[arg(long = "gemini-batch-chars", default_value_t = 45000)]
    gemini_batch_chars: usize,

    #[arg(long = "gemini-pad-before", default_value_t = 5.0)]
    gemini_pad_before: f64,

    #[arg(long = "gemini-pad-after", default_value_t = 6.0)]
    gemini_pad_after: f64,

    #[arg(long = "gemini-min-rating", default_value_t = 3)]
    gemini_min_rating: u32,

    #[arg(long = "gemini-rpm", default_value_t = 4.0)]
    gemini_rpm: f64,

    #[arg(long = "gemini-max-requests", default_value_t = 18)]
    gemini_max_requests: usize,

    #[arg(long = "gemini-dump-prompts")]
    gemini_dump_prompts: Option<PathBuf>,

    #[arg(long = "gemini-dry-run")]
    gemini_dry_run: bool,

    #[arg(long = "exclude-episodes", num_args = 1..)]
    exclude_episodes: Option<Vec<PathBuf>>,

    #[arg(long = "exclude-mode", value_enum, default_value_t = ExcludeMode::Scene)]
    exclude_mode: ExcludeMode,

    #[arg(long = "keep-extended", default_value_t = 0.0)]
    keep_extended: f64,

    #[arg(long = "exclude-merge-gap", default_value_t = 60.0)]
    exclude_merge_gap: f64,

    #[arg(long = "exclude-pad", default_value_t = 5.0)]
    exclude_pad: f64,

    #[arg(short = 'o', long = "out-json", default_value = "candidates.json")]
    out_json: PathBuf,

    #[arg(long = "out-spec")]
    out_spec: Option<PathBuf>,

    #[arg(long = "spec-format", value_enum, default_value_t = SpecFormat::Wallclock)]
    spec_format: SpecFormat,

    #[arg(long = "chronological-spec")]
    chronological_spec: bool,

    #[arg(long, value_enum, default_value_t = SortMode::Time)]
    sort: SortMode,

    #[arg(long = "merge-existing")]
    merge_existing: bool,

    #[arg(long = "dedup-tolerance", default_value_t = 5.0)]
    dedup_tolerance: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let use_rms = !(args.skip_rms || args.srt_only);
    let use_srt = !args.skip_srt;
    let wants_panns = !(args.skip_panns || args.fast || args.srt_only);
    let wants_pyannote = !(args.skip_pyannote || args.fast || args.srt_only);
    if wants_panns || wants_pyannote {
        println!(
            "[Notice] Native Rust binary runs CPU RMS + SRT + Gemini stages; \
             PANNs/Pyannote are skipped (pass --fast or --srt-only to silence)."
        );
    }
    let needs_audio_decode = use_rms;

    let out_spec = args.out_spec.clone().unwrap_or_else(|| {
        if args.gemini_refine {
            args.out_json.with_file_name("moments.txt")
        } else {
            let stem = args
                .out_json
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("candidates");
            args.out_json.with_file_name(format!("{stem}_moments.txt"))
        }
    });

    let wants_gemini_stage =
        args.gemini_refine || args.gemini_dry_run || args.gemini_dump_prompts.is_some();
    let effective_dry_run = args.gemini_dry_run || !args.gemini_refine;
    let total_stages = if wants_gemini_stage { 5 } else { 4 };

    let exclude_mode_str = match args.exclude_mode {
        ExcludeMode::Scene => "scene",
        ExcludeMode::Cue => "cue",
    };

    let mut exclude_windows = Vec::new();
    let mut kept_extended_count = 0usize;
    if let Some(ref ep_paths) = args.exclude_episodes {
        let (wins, kept_ext) = load_episode_exclusion_windows(
            ep_paths,
            exclude_mode_str,
            args.keep_extended,
            args.exclude_merge_gap,
            args.exclude_pad,
        )?;
        println!(
            "[Exclude] Loaded {} exclusion window(s) from {} episode file(s) (kept_extended={kept_ext}).",
            wins.len(),
            ep_paths.len()
        );
        exclude_windows = wins;
        kept_extended_count = kept_ext;
    }

    let mut blocks: Vec<AudioBlock> = Vec::new();
    if let Some(ref input_path) = args.input {
        if !input_path.exists() {
            bail!("Input media not found: {}", input_path.display());
        }
        println!(
            "[1/{total_stages}] Preparing single file {}...",
            input_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("input")
        );
        blocks.push(build_single_file_block(
            input_path,
            args.srt.as_deref(),
            needs_audio_decode,
        )?);
    } else {
        let burned_dir = args.burned_dir.exists().then_some(args.burned_dir.clone());
        let sel_args = ChunkSelectArgs {
            segments_dir: args.segments_dir.clone(),
            burned_dir,
            prefer_burned: args.burned,
            explicit_chunks: args.chunks.clone(),
            after: args.after.clone(),
            day: args.day.clone(),
            date: args.date.clone(),
            since: args.since.clone(),
            until: args.until.clone(),
            hours: args.hours,
            last: args.last,
        };
        let mut chunks = select_chunks(&sel_args)?;
        if chunks.is_empty() {
            println!("[Info] No matching chunks found to analyze.");
            return Ok(());
        }

        let probe_fn = |p: &std::path::Path| probe_media_duration(p, 60.0);

        if args.exclude_episodes.is_some() {
            let before_cnt = chunks.len();
            chunks.retain(|c| {
                c.file_name()
                    .and_then(|n| n.to_str())
                    .is_none_or(|n| !episode_scene_chunk_re().is_match(n))
            });
            let ep_scene_dropped = before_cnt - chunks.len();
            let aired_dropped = if !exclude_windows.is_empty() {
                let before_win = chunks.len();
                chunks.retain(|c| !is_chunk_fully_excluded(c, &exclude_windows, &probe_fn));
                before_win - chunks.len()
            } else {
                0
            };
            println!(
                "[Exclude] Skipped {aired_dropped} fully aired chunk(s) \
                 and {ep_scene_dropped} merged episode-scene chunk(s); {} chunk(s) remain.",
                chunks.len()
            );
            if chunks.is_empty() {
                println!("[Info] All chunks were excluded.");
                return Ok(());
            }
        }

        let block_mins = if needs_audio_decode {
            args.block_minutes
        } else {
            1440.0
        };
        let chunk_groups = group_chunks_into_blocks_with_probe(
            &chunks,
            args.max_chunk_gap,
            block_mins,
            &probe_fn,
        );
        let action_label = if needs_audio_decode {
            "Decoding audio for"
        } else {
            "Indexing SRTs for"
        };
        println!(
            "[1/{total_stages}] {action_label} {} chunk(s) into {} contiguous block(s)...",
            chunks.len(),
            chunk_groups.len()
        );
        for (b_idx, group) in chunk_groups.iter().enumerate() {
            if let Some(blk) = build_chunk_audio_block_with_probe(
                b_idx,
                group,
                &args.segments_dir,
                needs_audio_decode,
                &probe_fn,
            ) {
                blocks.push(blk);
            }
        }
    }

    if blocks.is_empty() {
        println!("[Info] No valid audio/subtitle blocks could be built.");
        return Ok(());
    }

    let mut block_cues_map = HashMap::new();
    let mut triggers_by_block = HashMap::new();
    let rms_cfg = RmsConfig {
        min_jump_db: args.rms_jump_db,
        min_peak_db: args.rms_min_db,
        ..Default::default()
    };

    // Stage 2: Fast CPU pass (RMS rolling-median spikes + SRT cue/beat scan)
    println!("[2/{total_stages}] Running CPU heuristics (RMS spikes + SRT cue/beat scan)...");
    for blk in &blocks {
        let cues = collect_block_cues(blk, &exclude_windows);
        let mut blk_triggers = Vec::new();

        if use_srt && !cues.is_empty() {
            let srt_hits = detect_transcript_cues(&cues, 10.0, 10.0);
            println!(
                "  [SRT] Block {}: {} cue/beat trigger(s) from {} lines",
                blk.block_index,
                srt_hits.len(),
                cues.len()
            );
            blk_triggers.extend(srt_hits);
        }

        if use_rms
            && let Some(ref audio) = blk.audio
        {
            let rms_hits = detect_rms_spikes(audio, SAMPLE_RATE, &rms_cfg);
            println!(
                "  [RMS] Block {}: {} loudness spike(s)",
                blk.block_index,
                rms_hits.len()
            );
            blk_triggers.extend(rms_hits);
        }

        if !exclude_windows.is_empty() {
            blk_triggers = filter_triggers_by_exclusions(blk, blk_triggers, &exclude_windows);
        }

        block_cues_map.insert(blk.block_index, cues);
        triggers_by_block.insert(blk.block_index, blk_triggers);
    }

    println!("[3/{total_stages}] PANNs skipped.");
    println!("[4/{total_stages}] Pyannote skipped.");

    let mut local_candidates = Vec::new();
    for blk in &blocks {
        let blk_cands = merge_block_triggers(
            blk,
            &triggers_by_block[&blk.block_index],
            &block_cues_map[&blk.block_index],
            args.merge_gap,
            args.min_score,
            args.keep_weak,
        );
        local_candidates.extend(blk_cands);
    }

    // Stage 5: Optional Gemini prompt dump / API refinement
    let mut refined_scenes: Option<Vec<CandidateItem>> = None;
    let mut gemini_meta: Option<Value> = None;

    if wants_gemini_stage {
        let mode_str = match args.gemini_mode {
            GeminiMode::Candidates => "candidates",
            GeminiMode::Windows => "windows",
        };
        println!(
            "[5/{total_stages}] Building numbered + audio-tagged windows for Gemini ({mode_str} mode)..."
        );
        let (lines_by_block, line_lookup) =
            build_tagged_transcript_index(&blocks, &block_cues_map, &triggers_by_block, 1.5);
        if let Some(ref dump_dir) = args.gemini_dump_prompts {
            write_line_index_json(dump_dir, &line_lookup, &blocks)?;
        }

        let windows = if args.gemini_mode == GeminiMode::Candidates {
            if local_candidates.is_empty() {
                println!(
                    "[Gemini] No local candidates to refine; falling back to full transcript windows."
                );
                build_gemini_sliding_windows(
                    &blocks,
                    &lines_by_block,
                    args.gemini_overlap_min,
                    args.gemini_batch_chars,
                )
            } else {
                build_gemini_windows_from_candidates(
                    &blocks,
                    &local_candidates,
                    &lines_by_block,
                    args.gemini_context_sec,
                    args.gemini_batch_chars,
                )
            }
        } else {
            build_gemini_sliding_windows(
                &blocks,
                &lines_by_block,
                args.gemini_overlap_min,
                args.gemini_batch_chars,
            )
        };

        let call_cfg = GeminiCallConfig {
            api_key: args.gemini_api_key.clone(),
            model_id: args.gemini_model.clone(),
            thinking_level: args.gemini_thinking.clone(),
            temperature: args.gemini_temperature,
            rpm: args.gemini_rpm,
            max_requests: args.gemini_max_requests,
            max_retries: 3,
            dump_prompts_dir: args.gemini_dump_prompts.clone(),
            dry_run: effective_dry_run,
        };
        let raw_gemini_scenes = call_gemini_refine_windows(&windows, &call_cfg)?;

        let resolved = if !effective_dry_run {
            let r_cfg = GeminiResolveConfig {
                pad_before: args.gemini_pad_before,
                pad_after: args.gemini_pad_after,
                min_rating: args.gemini_min_rating,
                ..Default::default()
            };
            resolve_gemini_scenes(
                &raw_gemini_scenes,
                &blocks,
                &line_lookup,
                &lines_by_block,
                &r_cfg,
            )
        } else {
            Vec::new()
        };

        gemini_meta = Some(json!({
            "enabled": true,
            "mode": mode_str,
            "model": args.gemini_model,
            "thinking_level": args.gemini_thinking,
            "windows_built": windows.len(),
            "dry_run": effective_dry_run,
            "pad_before_sec": args.gemini_pad_before,
            "pad_after_sec": args.gemini_pad_after,
            "min_rating": args.gemini_min_rating,
            "refined_scene_count": resolved.len(),
        }));
        refined_scenes = Some(resolved);
    }

    let use_refined_as_primary = refined_scenes.is_some() && !effective_dry_run;
    let mut primary_items = if use_refined_as_primary {
        refined_scenes.clone().unwrap_or_default()
    } else {
        local_candidates.clone()
    };

    if args.merge_existing
        && args.out_json.exists()
        && fs::metadata(&args.out_json).is_ok_and(|m| m.len() > 0)
        && let Ok(raw) = fs::read_to_string(&args.out_json)
        && let Ok(prev_val) = serde_json::from_str::<Value>(&raw)
    {
        let prev_key = if use_refined_as_primary {
            "refined_scenes"
        } else {
            "candidates"
        };
        let prev_arr = prev_val
            .get(prev_key)
            .or_else(|| prev_val.get("candidates"))
            .or(Some(&prev_val))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let prev_items: Vec<CandidateItem> = prev_arr
            .into_iter()
            .filter_map(|v| serde_json::from_value(v).ok())
            .collect();
        let (merged, added) =
            deduplicate_candidates(prev_items, primary_items, args.dedup_tolerance);
        println!(
            "[Dedup] Merged into existing JSON: +{added} new item(s) ({} total).",
            merged.len()
        );
        primary_items = merged;
    }

    match args.sort {
        SortMode::Score => primary_items.sort_by(|a, b| {
            b.score.total_cmp(&a.score).then_with(|| {
                let ta = a.wallclock_start.as_deref().unwrap_or(&a.start_hms);
                let tb = b.wallclock_start.as_deref().unwrap_or(&b.start_hms);
                ta.cmp(tb)
            })
        }),
        SortMode::Time => primary_items.sort_by(|a, b| {
            let ta = a.wallclock_start.as_deref().unwrap_or("");
            let tb = b.wallclock_start.as_deref().unwrap_or("");
            ta.cmp(tb)
                .then_with(|| a.block_index.cmp(&b.block_index))
                .then_with(|| a.start_sec.total_cmp(&b.start_sec))
        }),
    }

    let total_audio_sec = round1(blocks.iter().map(|b| b.duration_sec).sum());
    let mut meta = json!({
        "generated_at": Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "mode": if args.input.is_some() { "single_file" } else { "chunks" },
        "blocks_analyzed": blocks.len(),
        "total_audio_sec": total_audio_sec,
        "detectors": {
            "rms": use_rms,
            "srt": use_srt,
            "panns": false,
            "pyannote": false,
        },
        "min_score": args.min_score,
        "local_candidate_count": local_candidates.len(),
        "candidate_count": primary_items.len(),
    });
    if let Some(ref gm) = gemini_meta {
        meta["gemini"] = gm.clone();
    }
    if let Some(ref ep_paths) = args.exclude_episodes {
        meta["excluded_episodes"] = json!({
            "files": ep_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "mode": exclude_mode_str,
            "keep_extended": args.keep_extended,
            "window_count": exclude_windows.len(),
            "kept_extended_count": kept_extended_count,
        });
    }

    let mut payload = json!({
        "meta": meta,
        "candidates": if use_refined_as_primary { &local_candidates } else { &primary_items },
    });
    if gemini_meta.is_some() {
        payload["refined_scenes"] = if use_refined_as_primary {
            serde_json::to_value(&primary_items)?
        } else {
            json!([])
        };
    }

    if let Some(parent) = args.out_json.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.out_json, serde_json::to_string_pretty(&payload)?)
        .with_context(|| format!("failed to write {}", args.out_json.display()))?;

    let spec_fmt_str = match args.spec_format {
        SpecFormat::Wallclock => "wallclock",
        SpecFormat::Chunk => "chunk",
    };
    let spec_lines = write_highlights_spec(
        &primary_items,
        &out_spec,
        spec_fmt_str,
        !args.chronological_spec,
    )?;

    let label = if use_refined_as_primary {
        "refined scene(s)"
    } else {
        "candidate(s)"
    };
    println!(
        "[Done] {} {label} -> {} | {spec_lines} highlight spec line(s) -> {}",
        primary_items.len(),
        args.out_json.display(),
        out_spec.display()
    );

    Ok(())
}