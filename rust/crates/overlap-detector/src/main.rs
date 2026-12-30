use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;

use overlap_detector::ffmpeg::decode_pcm_16k;
use overlap_detector::inference::{OrtOverlapModel, default_model_path};
use overlap_detector::srt::parse_srt_file;
use overlap_detector::{OverlapConfig, Span, detect_overlaps};

#[derive(Parser, Debug)]
#[command(about = "Preview overlapped-speech cuts on any video/audio file.")]
struct Args {
    /// Path to .mp4/.mkv/.wav file.
    media: PathBuf,

    /// Overlap probability threshold.
    #[arg(long, default_value_t = 0.50)]
    threshold: f64,

    /// Minimum actual overlap seconds per cut.
    #[arg(long = "min-sec", default_value_t = 0.6)]
    min_sec: f64,

    /// Max gap seconds to bridge bursts.
    #[arg(long, default_value_t = 2.5)]
    gap: f64,

    /// Absorb solo islands shorter than N seconds.
    #[arg(long = "min-solo", default_value_t = 4.0)]
    min_solo: f64,

    /// Cut full 60s window when actual overlap ratio >= R (0 disables).
    #[arg(long = "max-chunk-ratio", default_value_t = 0.25)]
    max_chunk_ratio: f64,

    /// Disable SRT cue-boundary snapping.
    #[arg(long = "no-snap")]
    no_snap: bool,

    /// Max spans to print (0 = all).
    #[arg(long, default_value_t = 40)]
    limit: usize,

    /// Custom path to pyannote-segmentation-3.0 model.onnx.
    #[arg(long)]
    model: Option<PathBuf>,
}

fn format_mm_ss(sec: f64) -> String {
    let mins = (sec / 60.0).floor() as u64;
    let rem = sec % 60.0;
    format!("{mins:02}:{rem:05.2}")
}

fn main() -> Result<()> {
    let args = Args::parse();

    let pcm = decode_pcm_16k(&args.media)?;
    let dur = pcm.len() as f64 / 16_000.0;

    let srt_path = args.media.with_extension("srt");
    let cues = if srt_path.exists() {
        parse_srt_file(&srt_path)?
    } else {
        Vec::new()
    };
    let cue_spans: Vec<Span> = cues.iter().map(|c| c.as_span()).collect();

    let model_path = args.model.unwrap_or_else(default_model_path);
    let mut model = OrtOverlapModel::load(&model_path)?;

    let cfg = OverlapConfig {
        prob_threshold: args.threshold,
        min_overlap_sec: args.min_sec,
        merge_gap_sec: args.gap,
        min_solo_sec: args.min_solo,
        max_chunk_ratio: args.max_chunk_ratio,
        ..Default::default()
    };

    let cuts = detect_overlaps(
        &mut model,
        &pcm,
        dur,
        if args.no_snap { None } else { Some(&cue_spans) },
        &cfg,
    )?;

    // Compute surviving solo segments for jump-cut comfort stats.
    let mut solos = Vec::new();
    let mut cursor = 0.0_f64;
    for cut in &cuts {
        if cut.start > cursor + 0.05 {
            solos.push(cut.start - cursor);
        }
        cursor = cursor.max(cut.end);
    }
    if dur > cursor + 0.05 {
        solos.push(dur - cursor);
    }

    let total_cut: f64 = cuts.iter().map(|c| c.dur).sum();
    let pct = 100.0 * total_cut / dur.max(1.0);
    let solo_summary = if solos.is_empty() {
        "surviving solo spans=0".to_string()
    } else {
        let min_s = solos.iter().copied().fold(f64::INFINITY, f64::min);
        let avg_s = solos.iter().sum::<f64>() / solos.len() as f64;
        format!(
            "surviving solo spans={} (min={min_s:.1}s, avg={avg_s:.1}s)",
            solos.len()
        )
    };

    println!(
        "{} overlap cut(s) ({total_cut:.1}s / {dur:.1}s = {pct:.1}%) | {solo_summary}:",
        cuts.len()
    );

    let shown = if args.limit == 0 {
        &cuts[..]
    } else {
        &cuts[..cuts.len().min(args.limit)]
    };

    for cut in shown {
        let preview: String = cues
            .iter()
            .filter(|c| c.end > cut.start && c.start < cut.end)
            .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(" / ")
            .chars()
            .take(120)
            .collect();

        println!(
            "  {}-{} ({:5.1}s) | {preview}",
            format_mm_ss(cut.start),
            format_mm_ss(cut.end),
            cut.dur
        );
    }

    Ok(())
}