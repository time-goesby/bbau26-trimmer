use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use map_studio_moments::{MapConfig, MapRequest, map_studio_moments};

#[derive(Parser, Debug)]
#[command(
    about = "Map AI Studio / Gemini [L####]-[L####], JSON, or HH:MM:SS picks to highlights.py chunk specs."
)]
struct Args {
    /// Text or JSON file containing pasted AI Studio / Gemini output.
    studio_file: PathBuf,

    /// Folder containing line_index.json and/or batch .txt files.
    #[arg(long = "dump-dir", default_value = "dump")]
    dump_dir: PathBuf,

    /// Optional explicit path to line_index.json (defaults to <dump-dir>/line_index.json).
    #[arg(long = "line-index")]
    line_index: Option<PathBuf>,

    /// Segments directory used to refresh exact chunk durations or scan legacy SRTs.
    #[arg(long = "segments-dir", default_value = "segments")]
    segments_dir: PathBuf,

    /// Optional burned chunks directory.
    #[arg(long = "burned-dir", default_value = "burned")]
    burned_dir: PathBuf,

    /// Output spec file for highlights.py.
    #[arg(short = 'o', long = "out", default_value = "studio_moments.txt")]
    out: PathBuf,

    /// Max lead-in pad in seconds before start line/time (auto-clamped to previous line).
    #[arg(long = "pad-before", default_value_t = 4.0)]
    pad_before: f64,

    /// Max tail pad in seconds after end line/time (auto-clamped to next line).
    #[arg(long = "pad-after", default_value_t = 5.0)]
    pad_after: f64,

    /// Buffer in seconds kept clear of adjacent unselected lines when clamping padding.
    #[arg(long = "neighbor-margin", default_value_t = 0.15)]
    neighbor_margin: f64,

    /// Disable stopping --pad-before/--pad-after at adjacent unselected lines.
    #[arg(long = "no-neighbor-clamp")]
    no_neighbor_clamp: bool,

    /// Prefer burned/ chunks when available.
    #[arg(long)]
    burned: bool,

    /// Preserve exact input order instead of sorting chronologically.
    #[arg(long = "keep-input-order")]
    keep_input_order: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let cfg = MapConfig {
        pad_before: args.pad_before,
        pad_after: args.pad_after,
        neighbor_margin: args.neighbor_margin,
        clamp_neighbors: !args.no_neighbor_clamp,
        prefer_burned: args.burned,
        keep_input_order: args.keep_input_order,
    };
    let burned_dir = args.burned_dir.exists().then_some(args.burned_dir.as_path());
    let req = MapRequest {
        studio_file: &args.studio_file,
        dump_dir: &args.dump_dir,
        line_index: args.line_index.as_deref(),
        segments_dir: &args.segments_dir,
        burned_dir,
        out_path: &args.out,
        cfg: &cfg,
    };
    map_studio_moments(&req)?;
    Ok(())
}