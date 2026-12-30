use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use serde::Serialize;

use duplicates::{
    MatchConfig, assign_chapters, build_scene_clusters, build_units, collect_cast_names,
    find_line_matches, load_chapters_from_text, load_chapters_from_video, parse_subtitles,
};

#[derive(Parser, Debug)]
#[command(
    about = "Find duplicated scenes across chapters in a highlights SRT/VTT (ignores [Speaker] tags)."
)]
struct Args {
    /// Path to highlights .srt or .vtt.
    subtitle_file: PathBuf,

    /// Optional MP4/MKV for ffprobe chapters.
    #[arg(long)]
    video: Option<PathBuf>,

    /// Optional MediaInfo text file.
    #[arg(long)]
    chapters: Option<PathBuf>,

    /// Min similarity 0.0-1.0.
    #[arg(short = 't', long, default_value_t = 0.72)]
    threshold: f64,

    /// Min spoken words excluding [Speaker].
    #[arg(short = 'w', long = "min-words", default_value_t = 4)]
    min_words: usize,

    /// Min non-filler words per match.
    #[arg(long = "min-content-words", default_value_t = 2)]
    min_content_words: usize,

    /// Max adjacent cues to merge.
    #[arg(long, default_value_t = 2)]
    window: usize,

    /// Min chronological matching lines to report a scene.
    #[arg(long = "min-cluster", default_value_t = 2)]
    min_cluster: usize,

    /// Max seconds between matched lines in one scene.
    #[arg(long = "max-scene-gap", default_value_t = 180.0)]
    max_scene_gap: f64,

    /// Also scan inside the same chapter.
    #[arg(long = "include-same-chapter")]
    include_same_chapter: bool,

    /// Skip phrases repeating in >N chapters.
    #[arg(long = "max-repeats", default_value_t = 4)]
    max_repeats: usize,

    /// Also print isolated 1-line matches.
    #[arg(long = "show-singles")]
    show_singles: bool,

    /// Export matched scene lines to CSV.
    #[arg(long)]
    csv: Option<PathBuf>,
}

#[derive(Serialize)]
struct CsvRow<'a> {
    block_id: usize,
    block_lines: usize,
    similarity: f64,
    gap_fmt: &'a str,
    a_ch_num: usize,
    a_chapter: &'a str,
    a_time: &'a str,
    a_text: &'a str,
    b_ch_num: usize,
    b_chapter: &'a str,
    b_time: &'a str,
    b_text: &'a str,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let chapters = if let Some(ref chap_path) = args.chapters {
        load_chapters_from_text(chap_path)?
    } else {
        let video_path = args.video.clone().or_else(|| {
            ["mp4", "mkv"]
                .into_iter()
                .map(|ext| args.subtitle_file.with_extension(ext))
                .find(|p| p.exists())
        });
        match video_path {
            Some(ref vp) if vp.exists() => load_chapters_from_video(vp),
            _ => Vec::new(),
        }
    };

    let mut cues = parse_subtitles(&args.subtitle_file)?;
    assign_chapters(&mut cues, &chapters);
    let units = build_units(
        &cues,
        args.min_words,
        args.min_content_words,
        args.window.max(1),
        2.5,
    );

    println!(
        "Loaded {} cues ({} units) | {} chapters | rapidfuzz",
        cues.len(),
        units.len(),
        chapters.len()
    );
    println!(
        "Settings: threshold={:.0}%, min_words={} (excluding [Speaker]), min_cluster={}\n",
        args.threshold * 100.0,
        args.min_words,
        args.min_cluster
    );

    let cast_names = collect_cast_names(&cues);
    let mut conflicts = Vec::new();
    let cfg = MatchConfig {
        threshold: args.threshold,
        cross_chapter_only: !args.include_same_chapter,
        max_repeats: args.max_repeats,
        ..Default::default()
    };

    let matches = find_line_matches(
        &units,
        &chapters,
        &cfg,
        Some(&cast_names),
        Some(&mut conflicts),
    );
    let clusters = build_scene_clusters(
        &matches,
        args.max_scene_gap,
        args.min_cluster,
        &conflicts,
        Some(&cues),
        Some(&cast_names),
    );

    println!("=== DUPLICATE SCENE BLOCKS ({} found) ===", clusters.len());
    for (idx, cl) in clusters.iter().enumerate() {
        println!(
            "\n[Block #{} | {} chronological lines | avg {:.1}%]",
            idx + 1,
            cl.count,
            cl.avg_sim
        );
        println!("  Ch {:02} ({}): {}", cl.a_ch_num, cl.a_range, cl.a_chapter);
        println!("  Ch {:02} ({}): {}", cl.b_ch_num, cl.b_range, cl.b_chapter);
        for m in &cl.lines {
            println!("    [{:5.1}%] {} {}", m.similarity, m.a_time, m.a_text);
            println!("             {} {}", m.b_time, m.b_text);
        }
    }

    if args.show_singles {
        let clustered_ids: HashSet<(&str, &str)> = clusters
            .iter()
            .flat_map(|cl| cl.lines.iter().map(|m| (m.a_ids.as_str(), m.b_ids.as_str())))
            .collect();
        let singles: Vec<_> = matches
            .iter()
            .filter(|m| !clustered_ids.contains(&(m.a_ids.as_str(), m.b_ids.as_str())))
            .collect();
        println!("\n=== ISOLATED 1-LINE MATCHES ({} found) ===", singles.len());
        for m in singles {
            println!(
                "[{:5.1}%] Ch {:02} ({}): {}  ||  Ch {:02} ({}): {}",
                m.similarity, m.a_ch_num, m.a_time, m.a_text, m.b_ch_num, m.b_time, m.b_text
            );
        }
    }

    if let Some(ref csv_path) = args.csv {
        let mut wtr = csv::Writer::from_path(csv_path)
            .with_context(|| format!("failed to create CSV {}", csv_path.display()))?;
        let mut total_rows = 0usize;
        for (idx, cl) in clusters.iter().enumerate() {
            for m in &cl.lines {
                wtr.serialize(CsvRow {
                    block_id: idx + 1,
                    block_lines: cl.count,
                    similarity: m.similarity,
                    gap_fmt: &m.gap_fmt,
                    a_ch_num: m.a_ch_num,
                    a_chapter: &m.a_chapter,
                    a_time: &m.a_time,
                    a_text: &m.a_text,
                    b_ch_num: m.b_ch_num,
                    b_chapter: &m.b_chapter,
                    b_time: &m.b_time,
                    b_text: &m.b_text,
                })?;
                total_rows += 1;
            }
        }
        wtr.flush()?;
        println!("\nSaved {total_rows} clustered lines to {}", csv_path.display());
    }

    Ok(())
}