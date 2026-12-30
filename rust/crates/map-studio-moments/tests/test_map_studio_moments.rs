use std::fs;
use std::path::Path;

use map_studio_moments::{
    MapConfig, MapRequest, map_studio_moments_with_probe, parse_studio_output,
    probe_mp4_mvhd_duration,
};
use tempfile::TempDir;

fn make_minimal_mp4_v0(timescale: u32, duration: u32) -> Vec<u8> {
    let mut mvhd = Vec::new();
    mvhd.extend_from_slice(&32u32.to_be_bytes()); // box size: 8 + 4 + 16 + 4pad = 32
    mvhd.extend_from_slice(b"mvhd");
    mvhd.extend_from_slice(&[0u8, 0, 0, 0]); // version 0 + flags
    mvhd.extend_from_slice(&0u32.to_be_bytes()); // creation_time
    mvhd.extend_from_slice(&0u32.to_be_bytes()); // modification_time
    mvhd.extend_from_slice(&timescale.to_be_bytes());
    mvhd.extend_from_slice(&duration.to_be_bytes());
    mvhd.extend_from_slice(&[0u8; 4]);

    let moov_size = (8 + mvhd.len()) as u32;
    let mut out = Vec::new();
    // Dummy ftyp box first to verify top-level skipping
    out.extend_from_slice(&16u32.to_be_bytes());
    out.extend_from_slice(b"ftyp");
    out.extend_from_slice(b"isom\0\0\0\0");
    // moov container
    out.extend_from_slice(&moov_size.to_be_bytes());
    out.extend_from_slice(b"moov");
    out.extend_from_slice(&mvhd);
    out
}

fn make_minimal_mp4_v1(timescale: u32, duration: u64) -> Vec<u8> {
    let mut mvhd = Vec::new();
    mvhd.extend_from_slice(&44u32.to_be_bytes()); // 8 + 4 + 28 + 4
    mvhd.extend_from_slice(b"mvhd");
    mvhd.extend_from_slice(&[1u8, 0, 0, 0]); // version 1 + flags
    mvhd.extend_from_slice(&0u64.to_be_bytes());
    mvhd.extend_from_slice(&0u64.to_be_bytes());
    mvhd.extend_from_slice(&timescale.to_be_bytes());
    mvhd.extend_from_slice(&duration.to_be_bytes());
    mvhd.extend_from_slice(&[0u8; 4]);

    let moov_size = (8 + mvhd.len()) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(&moov_size.to_be_bytes());
    out.extend_from_slice(b"moov");
    out.extend_from_slice(&mvhd);
    out
}

#[test]
fn test_01_parse_markdown_and_json_formats() {
    let md = "\
### **Kitchen Chaos**
Lines: `[L0010]`–`[L0018]` (12:01:05 - 12:01:42)

2. **Midnight Custard Heist**:
- [L0040] to [L0045]

3. Backyard *Skink* Debate: L0050-L0055
4. (23:59:50 - 00:00:12)
";
    let picks = parse_studio_output(md);
    assert_eq!(picks.len(), 4);
    assert_eq!(picks[0].header, "Kitchen Chaos");
    assert_eq!(picks[0].start_line, Some(10));
    assert_eq!(picks[0].end_line, Some(18));
    assert_eq!(picks[0].start_hms.as_deref(), Some("12:01:05"));

    assert_eq!(picks[1].header, "Midnight Custard Heist");
    assert_eq!(picks[1].start_line, Some(40));
    assert_eq!(picks[1].end_line, Some(45));

    assert_eq!(picks[2].header, "Backyard Skink Debate");
    assert_eq!(picks[2].start_line, Some(50));
    assert_eq!(picks[2].end_line, Some(55));

    assert_eq!(picks[3].header, "Midnight Custard Heist");
    assert_eq!(picks[3].start_line, None);
    assert_eq!(picks[3].start_hms.as_deref(), Some("23:59:50"));
    assert_eq!(picks[3].end_hms.as_deref(), Some("00:00:12"));

    // Fenced JSON payload
    let fenced_json = r#"```json
{
  "scenes": [
    {"category": "Comedy", "title": "Custard Trial", "start_line": 12, "end_line": 25},
    {"category": "Drama", "title": "Drama: Bed Making", "start_line": "30", "end_line": "42"}
  ]
}
```"#;
    let json_picks = parse_studio_output(fenced_json);
    assert_eq!(json_picks.len(), 2);
    assert_eq!(json_picks[0].header, "Comedy: Custard Trial");
    assert_eq!(json_picks[0].start_line, Some(12));
    assert_eq!(json_picks[1].header, "Drama: Bed Making");
    assert_eq!(json_picks[1].end_line, Some(42));
}

#[test]
fn test_02_line_index_neighbor_clamp_episode_guard_and_overlap_split() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let dump_dir = root.join("dump");
    let seg_dir = root.join("segments");
    fs::create_dir_all(&dump_dir).unwrap();
    fs::create_dir_all(&seg_dir).unwrap();

    // Two contiguous live chunks (12:00:00, 12:01:00) followed by an inserted _ep11_05.mp4 scene
    // whose wall clock overlaps 12:01:30 — episode boundary must prevent pad spill!
    let index_json = serde_json::json!({
        "chunks": [
            {
                "chunk": "chunk_20261105_120000.mp4",
                "start_iso": "2026-11-05T12:00:00",
                "end_iso": "2026-11-05T12:01:00",
                "duration_sec": 60.0
            },
            {
                "chunk": "chunk_20261105_120100.mp4",
                "start_iso": "2026-11-05T12:01:00",
                "end_iso": "2026-11-05T12:02:00",
                "duration_sec": 60.0
            },
            {
                "chunk": "chunk_20261105_120130_ep11_05.mp4",
                "start_iso": "2026-11-05T12:01:30",
                "end_iso": "2026-11-05T12:02:10",
                "duration_sec": 40.0
            }
        ],
        "lines": {
            "1": {"line_id": 1, "wall_time": "12:00:10", "text": "Unselected prev", "chunk": "chunk_20261105_120000.mp4", "chunk_start": 10.0, "chunk_end": 12.0, "wall_iso": "2026-11-05T12:00:10", "end_iso": "2026-11-05T12:00:12"},
            "2": {"line_id": 2, "wall_time": "12:00:13", "text": "Pick 1 start",    "chunk": "chunk_20261105_120000.mp4", "chunk_start": 13.0, "chunk_end": 18.0, "wall_iso": "2026-11-05T12:00:13", "end_iso": "2026-11-05T12:00:18"},
            "3": {"line_id": 3, "wall_time": "12:00:22", "text": "Pick 2 start",    "chunk": "chunk_20261105_120000.mp4", "chunk_start": 22.0, "chunk_end": 26.0, "wall_iso": "2026-11-05T12:00:22", "end_iso": "2026-11-05T12:00:26"},
            "4": {"line_id": 4, "wall_time": "12:01:01", "text": "Spills into c0",  "chunk": "chunk_20261105_120100.mp4", "chunk_start": 1.0,  "chunk_end": 58.0, "wall_iso": "2026-11-05T12:01:01", "end_iso": "2026-11-05T12:01:58"},
            "5": {"line_id": 5, "wall_time": "12:01:31", "text": "Episode line",    "chunk": "chunk_20261105_120130_ep11_05.mp4", "chunk_start": 1.0, "chunk_end": 39.0, "wall_iso": "2026-11-05T12:01:31", "end_iso": "2026-11-05T12:02:09"}
        }
    });
    fs::write(dump_dir.join("line_index.json"), index_json.to_string()).unwrap();

    // Picks 1 and 2 have adjacent lines (2 and 3) with a 4s gap; with --no-neighbor-clamp they would
    // overlap, and with clamping enabled pick 1 clamps lead-in against line 1 (12.0 + 0.15 = 12.15)
    // and pick 3 spills lead-in from chunk 1 (1.0 - 4.0) back into chunk 0 (57.0..60.0), while NOT
    // spilling tail (58.0 + 5.0) across the _ep11_05 boundary!
    let studio_file = root.join("studio.txt");
    fs::write(
        &studio_file,
        "\
## Scene A
[L0002]-[L0002]
## Scene B
[L0003]-[L0003]
## Cross-Chunk Spill
[L0004]-[L0004]
## Episode Exclusive
[L0005]-[L0005]
",
    )
    .unwrap();

    let out_path = root.join("out.txt");
    let cfg = MapConfig::default();
    let req = MapRequest {
        studio_file: &studio_file,
        dump_dir: &dump_dir,
        line_index: None,
        segments_dir: &seg_dir,
        burned_dir: None,
        out_path: &out_path,
        cfg: &cfg,
    };

    let summary = map_studio_moments_with_probe(&req, &|_| 60.0).unwrap();
    assert_eq!(summary.chapters, 4);
    assert_eq!(summary.total_slices, 5); // Cross-Chunk Spill emits 2 slices (c0 tail + c1)

    let body = fs::read_to_string(&out_path).unwrap();
    // Pick 1 lead-in clamped to line 1 end (12.0) + 0.15 = 12.15; tail clamped to line 3 start (22.0) - 0.15 = 21.85 -> midpoint split with Pick 2 at 20.0
    assert!(body.contains("chunk_20261105_120000.mp4:12.15-20"));
    assert!(body.contains("chunk_20261105_120000.mp4:20-31"));
    // Line 4 spills lead-in into chunk 0 (57..60), stops at 60 without spilling into _ep11_05
    assert!(body.contains("chunk_20261105_120000.mp4:57-60"));
    assert!(body.contains("chunk_20261105_120100.mp4:0-60"));
    // Line 5 is isolated inside _ep11_05 (0..40), never spilling back into live chunk 1
    assert!(body.contains("chunk_20261105_120130_ep11_05.mp4:0-40"));
}

#[test]
fn test_03_legacy_fallback_midnight_rollover_and_keep_input_order() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let dump_dir = root.join("dump");
    let seg_dir = root.join("segments");
    fs::create_dir_all(&dump_dir).unwrap();
    fs::create_dir_all(&seg_dir).unwrap();

    let c1 = seg_dir.join("chunk_20261105_235900.mp4");
    let c2 = seg_dir.join("chunk_20261106_000000.mp4");
    fs::write(&c1, b"x").unwrap();
    fs::write(&c2, b"x").unwrap();

    fs::write(
        c1.with_extension("srt"),
        "1\n00:00:50,000 --> 00:00:54,000\nLate night joke\n",
    )
    .unwrap();
    fs::write(
        c2.with_extension("srt"),
        "1\n00:00:05,000 --> 00:00:09,000\nAfter midnight punchline\n",
    )
    .unwrap();

    fs::write(
        dump_dir.join("01_batch.txt"),
        "[L0001] 23:59:50 [LAUGH] Late night joke\n[L0002] 00:00:05 After midnight punchline\n",
    )
    .unwrap();

    // Reverse order in input + --keep-input-order
    let studio_file = root.join("studio.txt");
    fs::write(
        &studio_file,
        "## Second First\n[L0002]-[L0002]\n## First Second\n[L0001]-[L0001]\n",
    )
    .unwrap();

    let out_path = root.join("out.txt");
    let cfg = MapConfig {
        pad_before: 2.0,
        pad_after: 2.0,
        keep_input_order: true,
        ..Default::default()
    };
    let req = MapRequest {
        studio_file: &studio_file,
        dump_dir: &dump_dir,
        line_index: None,
        segments_dir: &seg_dir,
        burned_dir: None,
        out_path: &out_path,
        cfg: &cfg,
    };

    let summary = map_studio_moments_with_probe(&req, &|_| 60.0).unwrap();
    assert_eq!(summary.chapters, 2);

    let body = fs::read_to_string(&out_path).unwrap();
    let pos_second = body.find("# Second First").unwrap();
    let pos_first = body.find("# First Second").unwrap();
    assert!(pos_second < pos_first);
    assert!(body.contains("chunk_20261106_000000.mp4:3-11"));
    assert!(body.contains("chunk_20261105_235900.mp4:48-56"));
}

#[test]
fn test_04_pure_rust_mp4_mvhd_duration_probe() {
    let td = TempDir::new().unwrap();
    let v0 = td.path().join("v0.mp4");
    let v1 = td.path().join("v1.mp4");
    fs::write(&v0, make_minimal_mp4_v0(1000, 61_500)).unwrap();
    fs::write(&v1, make_minimal_mp4_v1(90_000, 5_400_000)).unwrap();

    let d0 = probe_mp4_mvhd_duration(&v0).unwrap();
    let d1 = probe_mp4_mvhd_duration(&v1).unwrap();
    assert!((d0 - 61.5).abs() < 1e-6);
    assert!((d1 - 60.0).abs() < 1e-6);
    assert!(probe_mp4_mvhd_duration(Path::new("nonexistent.mp4")).is_none());
}