use std::fs;

use highlights::{
    ChapterPlan, RenderConfig, SplitConfig, parse_spec_file, partition_chapters_into_parts,
    render_highlights, resolve_chapter_plans,
};
use media_core::{MediaSlice, RuntimeDirs};
use tempfile::TempDir;

#[test]
fn test_01_parse_spec_and_resolve_wallclock_chapters() {
    let td = TempDir::new().unwrap();
    let dirs = RuntimeDirs::from_base(td.path());
    dirs.ensure_dirs().unwrap();

    fs::write(
        dirs.chunk_dir.join("chunk_20261105_120000.mp4"),
        b"fake-mp4-1",
    )
    .unwrap();
    fs::write(
        dirs.chunk_dir.join("chunk_20261105_120100.mp4"),
        b"fake-mp4-2",
    )
    .unwrap();

    let spec = td.path().join("studio_moments.txt");
    fs::write(
        &spec,
        "\
# Comedy Candidates
# Kitchen Chaos
20261105:12:00:20-12:01:20  # score=5.0

# Storyline & Game Beats
# Nomination Twist
chunk_20261105_120100.mp4:10.0-30.0  # score=4.2
",
    )
    .unwrap();

    let entries = parse_spec_file(&spec).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].chapter, "Kitchen Chaos");
    assert_eq!(entries[0].section, "Comedy Candidates");
    assert_eq!(entries[1].chapter, "Nomination Twist");

    let cfg = RenderConfig::default();
    let plans = resolve_chapter_plans(&entries, &dirs, &cfg);
    assert_eq!(plans.len(), 2);
    assert_eq!(plans[0].slices.len(), 2);
    assert_eq!(plans[1].slices.len(), 1);
}

#[test]
fn test_02_partition_into_parts_and_dry_run_srt() {
    let td = TempDir::new().unwrap();
    let dirs = RuntimeDirs::from_base(td.path());
    dirs.ensure_dirs().unwrap();

    let chapters: Vec<ChapterPlan> = (1..=4)
        .map(|i| ChapterPlan {
            index: i,
            title: format!("Chapter {i}"),
            section: "Comedy".into(),
            slices: vec![MediaSlice::new(
                dirs.chunk_dir.join("chunk_20261105_120000.mp4"),
                0.0,
                120.0,
            )],
            duration_sec: 120.0,
        })
        .collect();

    let parts = partition_chapters_into_parts(
        &chapters,
        SplitConfig {
            parts: Some(2),
            max_part_minutes: None,
            target_part_minutes: None,
        },
    );
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].len(), 2);
    assert_eq!(parts[1].len(), 2);

    let out_mp4 = td.path().join("day11_highlights.mp4");
    let rendered = render_highlights(&chapters, &out_mp4, &dirs, &RenderConfig::default(), true).unwrap();
    assert_eq!(rendered.len(), 1);
    assert_eq!(rendered[0].duration_sec, 480.0);
}