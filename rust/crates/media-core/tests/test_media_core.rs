use std::fs;
use std::path::Path;

use media_core::srt::{build_concat_srt, build_ffmeta_chapters, format_srt_time, group_chapter_spans};
use media_core::{
    MediaSlice, RuntimeDirs, collect_chunks, escape_ffmeta_value, filter_after_last_chunk,
    infer_default_date, parse_chunk_start_dt, parse_cutoff_dt,
};
use tempfile::TempDir;

#[test]
fn test_01_chunk_discovery_episode_names_and_cutoffs() {
    let td = TempDir::new().unwrap();
    let dirs = RuntimeDirs::from_base(td.path());
    dirs.ensure_dirs().unwrap();

    let c1 = dirs.chunk_dir.join("chunk_20261105_120000.mp4");
    let c2 = dirs.chunk_dir.join("chunk_20261105_120100_ep11_01.mp4");
    let c3 = dirs.burned_dir.join("chunk_20261105_120200.mp4");
    let c1_burned = dirs.burned_dir.join("chunk_20261105_120000.mp4");

    for p in [&c1, &c2, &c3, &c1_burned] {
        fs::write(p, b"mp4").unwrap();
    }

    let found = collect_chunks(&dirs, true, false);
    assert_eq!(found.len(), 3);
    assert_eq!(found[0], c1);
    assert_eq!(infer_default_date(&found), "20261105");

    let after = filter_after_last_chunk(&found, "chunk_20261105_120000").unwrap();
    assert_eq!(after.len(), 2);
    assert_eq!(after[0], c2);

    let dt = parse_cutoff_dt("14:30:15", "20261105").unwrap();
    assert_eq!(dt.format("%Y%m%d_%H%M%S").to_string(), "20261105_143015");
    assert_eq!(
        parse_chunk_start_dt(&c2)
            .format("%Y%m%d_%H%M%S")
            .to_string(),
        "20261105_120100"
    );
}

#[test]
fn test_02_concat_srt_and_ffmeta_chapters() {
    let td = TempDir::new().unwrap();
    let dirs = RuntimeDirs::from_base(td.path());
    dirs.ensure_dirs().unwrap();

    let mp4_a = dirs.chunk_dir.join("chunk_20261105_100000.mp4");
    let mp4_b = dirs.chunk_dir.join("chunk_20261105_100100.mp4");
    fs::write(&mp4_a, b"a").unwrap();
    fs::write(&mp4_b, b"b").unwrap();

    fs::write(
        mp4_a.with_extension("srt"),
        "\
1
00:00:05,000 --> 00:00:09,000
Before cut

2
00:00:12,000 --> 00:00:16,000
Inside slice A
",
    )
    .unwrap();

    fs::write(
        mp4_b.with_extension("srt"),
        "\
1
00:00:02,000 --> 00:00:05,500
Inside slice B
",
    )
    .unwrap();

    let slices = vec![
        MediaSlice {
            src_mp4: mp4_a,
            start_sec: 10.0,
            duration_sec: 10.0,
            label: "Custard Trap".into(),
            section: "Drama".into(),
        },
        MediaSlice {
            src_mp4: mp4_b,
            start_sec: 0.0,
            duration_sec: 8.0,
            label: "Custard Trap".into(),
            section: "Drama".into(),
        },
    ];

    let out_srt = td.path().join("out.srt");
    let count = build_concat_srt(&slices, &out_srt, &dirs, 0.20).unwrap();
    assert_eq!(count, 2);
    let srt_txt = fs::read_to_string(&out_srt).unwrap();
    assert!(!srt_txt.contains("Before cut"));
    assert!(srt_txt.contains("00:00:02,000 --> 00:00:06,000\nInside slice A"));
    assert!(srt_txt.contains("00:00:12,000 --> 00:00:15,500\nInside slice B"));

    let spans = group_chapter_spans(&slices);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0], (0, 18_000, "Drama - Custard Trap".to_string()));

    let meta_path = td.path().join("chapters.ffmeta");
    let ch_count = build_ffmeta_chapters(&slices, &meta_path).unwrap();
    assert_eq!(ch_count, 1);
    let meta_txt = fs::read_to_string(&meta_path).unwrap();
    assert!(meta_txt.contains("title=Drama - Custard Trap"));
    assert_eq!(escape_ffmeta_value("a=b;c#d\ne"), r"a\=b\;c\#d e");
    assert_eq!(format_srt_time(3661.25), "01:01:01,250");
    assert!(Path::new(&out_srt).exists());
}