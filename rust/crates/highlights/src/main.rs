use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use highlights::{RenderConfig, SplitConfig, parse_spec_file, render_highlights, resolve_chapter_plans};
use media_core::RuntimeDirs;

#[derive(Parser, Debug)]
#[command(
    name = "highlights",
    about = "Render chaptered Plex-ready highlight reels from studio_moments.txt / moments.txt."
)]
struct Cli {
    /// Spec file containing timestamps and # chapter headers.
    #[arg(short = 'f', long = "file", default_value = "studio_moments.txt")]
    file: PathBuf,

    /// Output MP4 path.
    #[arg(short = 'o', long = "output", default_value = "highlights.mp4")]
    output: PathBuf,

    /// NVENC VBR CQ quality (lower = higher quality).
    #[arg(long, default_value_t = 21)]
    cq: u32,

    /// NVENC preset (e.g. p1, p4, p7).
    #[arg(long, default_value = "p1")]
    preset: String,

    /// Prefer burned-in chunks from burned/ when available.
    #[arg(long = "prefer-burned")]
    prefer_burned: bool,

    /// Disable hybrid stream-copy reuse and re-encode all slices.
    #[arg(long = "no-hybrid-copy")]
    no_hybrid_copy: bool,

    /// Padding before each moment in seconds.
    #[arg(long = "pad-before", default_value_t = 0.0)]
    pad_before: f64,

    /// Padding after each moment in seconds.
    #[arg(long = "pad-after", default_value_t = 0.0)]
    pad_after: f64,

    /// Split output into N balanced parts at chapter boundaries.
    #[arg(long)]
    parts: Option<usize>,

    /// Hard ceiling per part in minutes (splits at chapter boundaries).
    #[arg(long = "max-part-minutes")]
    max_part_minutes: Option<f64>,

    /// Soft target per part in minutes for multi-part reels.
    #[arg(long = "target-part-minutes")]
    target_part_minutes: Option<f64>,

    /// Print chapter & part plan without encoding.
    #[arg(long = "dry-run")]
    dry_run: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let dirs = RuntimeDirs::default_from_env();
    dirs.ensure_dirs()?;

    let entries = parse_spec_file(&cli.file)?;
    let cfg = RenderConfig {
        cq: cli.cq,
        preset: cli.preset,
        prefer_burned: cli.prefer_burned,
        hybrid_copy: !cli.no_hybrid_copy,
        pad_before: cli.pad_before,
        pad_after: cli.pad_after,
        split: SplitConfig {
            parts: cli.parts,
            max_part_minutes: cli.max_part_minutes,
            target_part_minutes: cli.target_part_minutes,
        },
        ..Default::default()
    };

    let chapters = resolve_chapter_plans(&entries, &dirs, &cfg);
    println!(
        "[Highlights] Resolved {} chapter(s) from {}.",
        chapters.len(),
        cli.file.display()
    );

    let outputs = render_highlights(&chapters, &cli.output, &dirs, &cfg, cli.dry_run)?;
    for out in outputs {
        println!(
            "[Highlights] Part {}/{}: {} ({:.1}s)",
            out.part_index,
            out.total_parts,
            out.mp4_path.display(),
            out.duration_sec
        );
    }
    Ok(())
}