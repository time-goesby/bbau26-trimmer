use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use speaker_id::default_voiceprints_dir;

use episode_align::align::{AlignConfig, align_episode_to_livestream, print_alignment_table};
use episode_align::merge::{MergeCodec, MergeConfig, MergeMode, apply_merge};
use episode_align::redbee::{SidecarOptions, build_or_load_sidecar};
use episode_align::unseen::{
    ExcludeConfig, ExcludeMode, UnseenExportRequest, collect_livestream_chunks, collect_mute_gaps,
    export_unseen_only, parse_days_range, revert_merge,
};
use episode_align::{clean_abs_path, normalize_ep_id, parse_iso_dt};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliExcludeMode {
    Scene,
    Cue,
}

impl From<CliExcludeMode> for ExcludeMode {
    fn from(v: CliExcludeMode) -> Self {
        match v {
            CliExcludeMode::Scene => Self::Scene,
            CliExcludeMode::Cue => Self::Cue,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMergeMode {
    Scene,
    Cue,
}

impl From<CliMergeMode> for MergeMode {
    fn from(v: CliMergeMode) -> Self {
        match v {
            CliMergeMode::Scene => Self::Scene,
            CliMergeMode::Cue => Self::Cue,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCodec {
    #[value(name = "h264_nvenc")]
    H264Nvenc,
    #[value(name = "libx264")]
    Libx264,
}

impl From<CliCodec> for MergeCodec {
    fn from(v: CliCodec) -> Self {
        match v {
            CliCodec::H264Nvenc => Self::H264Nvenc,
            CliCodec::Libx264 => Self::Libx264,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    about = "Align broadcast BBAU episodes against livestream segments/, reversibly merge them chronologically, or export unseen-only livestream scenes."
)]
struct Args {
    #[arg(long = "segments-dir", default_value = "segments")]
    segments_dir: PathBuf,

    #[arg(long = "mute-dir")]
    mute_dir: Option<PathBuf>,

    #[arg(long = "burned-dir", default_value = "burned")]
    burned_dir: PathBuf,

    #[arg(long = "replaced-dir", default_value = "replaced_by_ep")]
    replaced_dir: PathBuf,

    #[arg(long)]
    episode: Option<String>,

    #[arg(long)]
    video: Option<PathBuf>,

    #[arg(long)]
    srt: Option<PathBuf>,

    #[arg(long)]
    days: Option<String>,

    #[arg(long = "ep-start-iso")]
    ep_start_iso: Option<String>,

    #[arg(long)]
    sidecar: Option<PathBuf>,

    #[arg(long = "out-align")]
    out_align: Option<PathBuf>,

    #[arg(long = "srt-only")]
    srt_only: bool,

    #[arg(long = "skip-blackdetect")]
    skip_blackdetect: bool,

    #[arg(long = "force-sidecar")]
    force_sidecar: bool,

    #[arg(long = "beam-size", default_value_t = 5)]
    beam_size: usize,

    #[arg(long = "speakers-dir", alias = "voiceprints-dir")]
    speakers_dir: Option<PathBuf>,

    #[arg(long = "speaker-min-sim", default_value_t = 0.45)]
    speaker_min_sim: f64,

    #[arg(long = "speaker-margin", default_value_t = 0.03)]
    speaker_margin: f64,

    #[arg(long = "wespeaker-onnx")]
    wespeaker_onnx: Option<PathBuf>,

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

    #[arg(long = "min-cue-score", default_value_t = 72.0)]
    min_cue_score: f64,

    #[arg(long = "min-match-cues", default_value_t = 3)]
    min_match_cues: usize,

	/// Never touch spoken livestream chunks; extract only unmatched DR, blackout, and mid-conversation-mute spans.
    #[arg(long = "exclusive-cues")]
    exclusive_cues: bool,

    /// Global fuzzy-match cutoff (%) used to suppress already-aired cues in --exclusive-cues mode.
    #[arg(long = "exclusive-match-score", default_value_t = 76.0)]
    exclusive_match_score: f64,

    /// Minimum duration (seconds) for an extracted exclusive span in --exclusive-cues mode.
    #[arg(long = "min-exclusive-sec", default_value_t = 5.0)]
    min_exclusive_sec: f64,

    #[arg(long = "apply-merge", value_name = "ALIGN_JSON")]
    apply_merge: Option<PathBuf>,

    #[arg(long, value_name = "EP_ID")]
    revert: Option<String>,

    #[arg(long, value_enum, default_value_t = CliCodec::H264Nvenc)]
    codec: CliCodec,

    #[arg(long, default_value_t = 21)]
    cq: u32,

    #[arg(long = "include-wrappers")]
    include_wrappers: bool,

    #[arg(long = "merge-mode", value_enum, default_value_t = CliMergeMode::Scene)]
    merge_mode: CliMergeMode,

    #[arg(long = "merge-cue-gap", default_value_t = 60.0)]
    merge_cue_gap: f64,

    #[arg(long = "merge-cue-pad", default_value_t = 3.0)]
    merge_cue_pad: f64,

    #[arg(long = "exclude-episodes", num_args = 1..)]
    exclude_episodes: Option<Vec<PathBuf>>,

    #[arg(long = "exclude-mode", value_enum, default_value_t = CliExcludeMode::Scene)]
    exclude_mode: CliExcludeMode,

    #[arg(long = "keep-extended", default_value_t = 0.0)]
    keep_extended: f64,

    #[arg(long = "exclude-merge-gap", default_value_t = 60.0)]
    exclude_merge_gap: f64,

    #[arg(long = "exclude-pad", default_value_t = 5.0)]
    exclude_pad: f64,

    #[arg(long = "filter-moments")]
    filter_moments: Option<PathBuf>,

    #[arg(short = 'o', long = "out", default_value = "unseen_moments.txt")]
    out: PathBuf,

    #[arg(long = "out-exclude-json", default_value = "unseen_exclude_spans.json")]
    out_exclude_json: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();

    if let Some(ref ep_raw) = args.revert {
        return revert_merge(ep_raw, &args.replaced_dir);
    }

    if let Some(ref align_path) = args.apply_merge {
        let cfg = MergeConfig {
            codec: args.codec.into(),
            cq: args.cq,
            include_wrappers: args.include_wrappers,
            min_remainder_sec: 2.0,
            merge_mode: args.merge_mode.into(),
            merge_cue_gap: args.merge_cue_gap,
            merge_cue_pad: args.merge_cue_pad,
            keep_extended_ratio: args.keep_extended,
            exclusive_cues: args.exclusive_cues,
        };
        return apply_merge(align_path, &args.segments_dir, &args.replaced_dir, &cfg);
    }

    if let Some(ref align_paths) = args.exclude_episodes {
        let cfg = ExcludeConfig {
            exclude_mode: args.exclude_mode.into(),
            keep_extended_ratio: args.keep_extended,
            merge_gap_sec: args.exclude_merge_gap,
            cue_pad_sec: args.exclude_pad,
            min_slice_sec: 2.0,
        };
        let req = UnseenExportRequest {
            align_paths,
            segments_dir: &args.segments_dir,
            out_spec: &args.out,
            out_exclude_json: Some(&args.out_exclude_json),
            days_spec: args.days.as_deref(),
            filter_moments: args.filter_moments.as_deref(),
            cfg: &cfg,
        };
        return export_unseen_only(&req);
    }

    let Some(ref raw_ep) = args.episode else {
        bail!(
            "Specify --episode <epNN>, --apply-merge <ALIGN_JSON>, --revert <epNN>, or --exclude-episodes <ALIGN_JSON>..."
        );
    };

    let ep_id = normalize_ep_id(raw_ep);
    let sidecar_path = args
        .sidecar
        .unwrap_or_else(|| PathBuf::from(format!("{ep_id}_sidecar.json")));
    let align_path = args
        .out_align
        .unwrap_or_else(|| PathBuf::from(format!("{ep_id}_alignment.json")));

    let sidecar = build_or_load_sidecar(
        &ep_id,
        args.video.as_deref(),
        args.srt.as_deref(),
        &sidecar_path,
        SidecarOptions {
            srt_only: args.srt_only,
            skip_blackdetect: args.skip_blackdetect,
            force_rebuild: args.force_sidecar,
            beam_size: args.beam_size.max(1),
            voiceprints_dir: args.speakers_dir.unwrap_or_else(default_voiceprints_dir),
            whisper_model: args.whisper_model,
            silero_vad_onnx: args.silero_vad_onnx,
            whisper_cpu: args.whisper_cpu,
            whisper_gpu_device: args.whisper_gpu_device,
            whisper_flash_attn: args.whisper_flash_attn,
            whisper_verbose: args.whisper_verbose,
            wespeaker_onnx: args.wespeaker_onnx,
            speaker_min_sim: args.speaker_min_sim,
            speaker_margin: args.speaker_margin,
        },
    )?;

    let mute_dir = args.mute_dir.unwrap_or_else(|| {
        let nested = args.segments_dir.join("mute");
        if nested.exists() {
            nested
        } else {
            PathBuf::from("mute")
        }
    });
    let burned_dir = args.burned_dir.exists().then_some(args.burned_dir.as_path());

    let (s_dt, e_dt) = parse_days_range(args.days.as_deref())?;
    let live_chunks =
        collect_livestream_chunks(&args.segments_dir, burned_dir, s_dt, e_dt, false);
    let mut mute_gaps = collect_mute_gaps(&live_chunks, &mute_dir, s_dt, e_dt, 45.0);
    let ep_start_override = args
        .ep_start_iso
        .as_deref()
        .map(parse_iso_dt)
        .transpose()?;

    let cfg = AlignConfig {
        min_cue_score: args.min_cue_score,
        min_match_cues: args.min_match_cues,
        ep_start_override,
        exclusive_cues: args.exclusive_cues,
        exclusive_match_score: args.exclusive_match_score,
        min_exclusive_sec: args.min_exclusive_sec,
        ..Default::default()
    };

    let mut alignment =
        align_episode_to_livestream(&sidecar, &live_chunks, &mut mute_gaps, &cfg);
    alignment.sidecar_path = Some(clean_abs_path(&sidecar_path));

    fs::write(&align_path, serde_json::to_string_pretty(&alignment)?)
        .with_context(|| format!("failed to write {}", align_path.display()))?;

    print_alignment_table(&alignment);
    println!("[Saved] Alignment plan -> {}", align_path.display());
    println!(
        "[Next]  Review/edit {}, then run: episode-align --apply-merge {}",
        align_path.display(),
        align_path.display()
    );
    Ok(())
}