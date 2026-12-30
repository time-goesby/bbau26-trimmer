use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;

use chrono::NaiveDate;
use find_comedy_candidates::gemini::{
    GeminiResolveConfig, RawGeminiScene, build_gemini_sliding_windows,
    build_tagged_transcript_index, resolve_gemini_scenes, write_line_index_json,
};
use find_comedy_candidates::{
    AudioBlock, ChunkSegment, RawTrigger, RmsConfig, SAMPLE_RATE, build_chunk_audio_block_with_probe,
    collect_block_cues, detect_rms_spikes, detect_transcript_cues,
    group_chunks_into_blocks_with_probe, load_episode_exclusion_windows, merge_block_triggers,
    write_highlights_spec,
};
use tempfile::TempDir;

#[test]
fn test_01_group_chunks_isolates_episode_only_and_splits_gaps() {
    let td = TempDir::new().unwrap();
    let root = td.path();

    let c1 = root.join("chunk_20261105_120000.mp4");
    let c2 = root.join("chunk_20261105_120100.mp4");
    let ep_only = root.join("chunk_20261105_120200_ep11_05.mp4");
    let c3 = root.join("chunk_20261105_120300.mp4");
    let ep_matched = root.join("chunk_20261105_120400_ep11_06.mp4");
    let c4_gap = root.join("chunk_20261105_121000.mp4");

    for p in [&c1, &c2, &ep_only, &c3, &ep_matched, &c4_gap] {
        fs::write(p, b"x").unwrap();
    }
    fs::write(
        ep_only.with_extension("json"),
        r#"{"chunk":"chunk_20261105_120200_ep11_05.mp4","is_episode":true,"episode_status":"EPISODE_ONLY"}"#,
    )
    .unwrap();
    fs::write(
        ep_matched.with_extension("json"),
        r#"{"chunk":"chunk_20261105_120400_ep11_06.mp4","is_episode":true,"episode_status":"MATCHED_LIVE"}"#,
    )
    .unwrap();

    let chunks = vec![c1, c2, ep_only, c3, ep_matched, c4_gap];
    let groups = group_chunks_into_blocks_with_probe(&chunks, 90.0, 30.0, &|_| 60.0);

    // Expected 4 blocks:
    // [c1, c2], [ep_only] (isolated!), [c3, ep_matched] (contiguous MATCHED_LIVE stays together), [c4_gap] (>90s gap)
    assert_eq!(groups.len(), 4);
    assert_eq!(groups[0].len(), 2);
    assert_eq!(groups[1].len(), 1);
    assert!(groups[1][0].to_string_lossy().contains("_ep11_05"));
    assert_eq!(groups[2].len(), 2);
    assert_eq!(groups[3].len(), 1);
}

#[test]
fn test_02_rms_spike_detection_and_cooldown() {
    let sr = SAMPLE_RATE;
    let total_sec = 20usize;
    let mut audio = vec![0.02_f32; sr as usize * total_sec]; // ~ -34 dBFS quiet dialogue

    // Loud spike at 8.0s - 8.5s (~ -6 dBFS, +28 dB jump over rolling median)
    for sample in &mut audio[(sr as usize * 8)..(sr as usize * 8 + sr as usize / 2)] {
        *sample = 0.5;
    }
    // Second spike 2s later at 10.0s (within 10s cooldown -> suppressed)
    for sample in &mut audio[(sr as usize * 10)..(sr as usize * 10 + sr as usize / 2)] {
        *sample = 0.5;
    }

    let hits = detect_rms_spikes(&audio, sr, &RmsConfig::default());
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].signal_type, "rms_spike");
    assert!((hits[0].raw_start_sec - 7.5).abs() < 0.1);
}

#[test]
fn test_03_srt_cues_scoring_tagged_index_and_line_index_json() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let seg_dir = root.join("segments");
    let dump_dir = root.join("dump");
    fs::create_dir_all(&seg_dir).unwrap();

    let ep_chunk = seg_dir.join("chunk_20261105_140000_ep11_08.mp4");
    fs::write(&ep_chunk, b"x").unwrap();
    fs::write(
        ep_chunk.with_extension("json"),
        r#"{"chunk":"chunk_20261105_140000_ep11_08.mp4","is_episode":true,"episode_status":"EPISODE_ONLY"}"#,
    )
    .unwrap();
    fs::write(
        ep_chunk.with_extension("srt"),
        "\
1
00:00:05,000 --> 00:00:08,000
That was hilarious, you are kidding me!

2
00:00:10,000 --> 00:00:14,000
He is a fake liar and a snake, stop gaslighting me!

3
00:00:40,000 --> 00:00:44,000
Just grabbing a cup of water.
",
    )
    .unwrap();

    let blk = build_chunk_audio_block_with_probe(0, &[ep_chunk], &seg_dir, false, &|_| 60.0)
        .unwrap();
    let cues = collect_block_cues(&blk, &[]);
    let mut triggers = detect_transcript_cues(&cues, 10.0, 10.0);

    // Add an orphan laughter burst at 52s (no nearby SRT cue -> becomes virtual marker)
    triggers.push(RawTrigger {
        start_sec: 44.0,
        end_sec: 60.0,
        raw_start_sec: 52.0,
        raw_end_sec: 54.0,
        signal_type: "laughter".to_string(),
        tag: "laughter(0.82)".to_string(),
        strength: 0.82,
    });

    let cands = merge_block_triggers(&blk, &triggers, &cues, 5.0, 2.0, false);
    assert_eq!(cands.len(), 2);
    // First candidate combines comedy_cue + drama_cue + story_cue ("gaslighting") -> comedy_drama
    assert_eq!(cands[0].category, "comedy_drama");
    assert!(cands[0].score >= 5.0);

    let mut cues_map = HashMap::new();
    cues_map.insert(0usize, cues);
    let mut trig_map = HashMap::new();
    trig_map.insert(0usize, triggers);

    let (lines_by_block, line_lookup) =
		build_tagged_transcript_index(std::slice::from_ref(&blk), &cues_map, &trig_map, 1.5);
    // 3 real cues + 1 virtual non-speech reaction
    assert_eq!(line_lookup.len(), 4);
    assert!(lines_by_block[&0][0].format_for_prompt().contains("[EP11-ONLY]"));
    assert!(lines_by_block[&0][3].is_virtual);
    assert!(lines_by_block[&0][3].format_for_prompt().contains("[LAUGH 0.82]"));

    let idx_path =
    write_line_index_json(&dump_dir, &line_lookup, std::slice::from_ref(&blk)).unwrap();
    let idx_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(idx_path).unwrap()).unwrap();
    assert_eq!(idx_val["line_count"], 4);
    assert_eq!(idx_val["chunk_count"], 1);

    let windows = build_gemini_sliding_windows(&[blk], &lines_by_block, 5.0, 45_000);
    assert_eq!(windows.len(), 1);
    assert!(windows[0].prompt_text.contains("[L0001] 14:00:05 [EP11-ONLY]"));
}

#[test]
fn test_04_episode_exclusions_and_gemini_scene_resolution() {
    let td = TempDir::new().unwrap();
    let root = td.path();

    let align_path = root.join("ep11_alignment.json");
    fs::write(
        &align_path,
        serde_json::json!({
            "episode_id": "ep11",
            "aired_live_spans": [
                {
                    "live_start_iso": "2026-11-05T12:00:10.000",
                    "live_end_iso": "2026-11-05T12:00:30.000",
                    "live_coverage_ratio": 0.80,
                    "matched_cue_spans": []
                },
                {
                    "live_start_iso": "2026-11-05T13:00:00.000",
                    "live_end_iso": "2026-11-05T13:10:00.000",
                    "live_coverage_ratio": 0.10,
                    "matched_cue_spans": []
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    // With keep_extended = 0.25, the 0.10-coverage extended scene is kept (not excluded)
    let (wins, kept_ext) =
        load_episode_exclusion_windows(&[align_path], "scene", 0.25, 60.0, 5.0).unwrap();
    assert_eq!(wins.len(), 1);
    assert_eq!(kept_ext, 1);

    // Build a block + tagged lines and test resolve_gemini_scenes midpoint splitting & spec export
    let start_dt = NaiveDate::from_ymd_opt(2026, 11, 5)
        .unwrap()
        .and_hms_opt(15, 0, 0)
        .unwrap();
    let blk = AudioBlock {
        block_index: 0,
        duration_sec: 60.0,
        segments: vec![ChunkSegment {
            src_path: PathBuf::from("chunk_20261105_150000.mp4"),
            start_dt: Some(start_dt),
            timeline_start: 0.0,
            timeline_end: 60.0,
            srt_path: None,
            cues: vec![
                (10.0, 14.0, "Setup line one".to_string()),
                (15.0, 18.0, "Punchline one".to_string()),
                (22.0, 26.0, "Second scene starts".to_string()),
                (27.0, 31.0, "Second scene ends".to_string()),
            ],
        }],
        audio: None,
        is_chunk_mode: true,
    };
    let cues = collect_block_cues(&blk, &[]);
    let mut cues_map = HashMap::new();
    cues_map.insert(0, cues);
    let trig_map = HashMap::new();
    let (lines_by_block, line_lookup) =
		build_tagged_transcript_index(std::slice::from_ref(&blk), &cues_map, &trig_map, 1.5);

    let valid_ids: HashSet<usize> = [1, 2, 3, 4].into_iter().collect();
    let raw_scenes = vec![
        RawGeminiScene {
            category: "Comedy".to_string(),
            title: "Comedy: Joke One".to_string(), // duplicate prefix must be stripped
            start_line: 1,
            end_line: 2,
            rating: 4,
            reason: "Great banter".to_string(),
            source_window: "window_batch_01".to_string(),
            valid_line_ids: valid_ids.clone(),
        },
        RawGeminiScene {
            category: "Heartfelt".to_string(),
            title: "Quiet Pivot".to_string(),
            start_line: 3,
            end_line: 4,
            rating: 5,
            reason: "Tonal shift".to_string(),
            source_window: "window_batch_01".to_string(),
            valid_line_ids: valid_ids,
        },
    ];

    let resolved = resolve_gemini_scenes(
        &raw_scenes,
        &[blk],
        &line_lookup,
        &lines_by_block,
        &GeminiResolveConfig::default(),
    );
    assert_eq!(resolved.len(), 2);
    assert_eq!(resolved[0].title.as_deref(), Some("Joke One"));
    // Scene 1 ends at 18 + 6 = 24, Scene 2 starts at 22 - 5 = 17 -> cleanly midpoint split at 20.0!
    assert_eq!(resolved[0].end_sec, 20.0);
    assert_eq!(resolved[1].start_sec, 20.0);

    let spec_path = root.join("moments.txt");
    let count = write_highlights_spec(&resolved, &spec_path, "chunk", false).unwrap();
    assert_eq!(count, 2);
    let spec_txt = fs::read_to_string(&spec_path).unwrap();
    assert!(spec_txt.contains("# Comedy: Joke One"));
    assert!(spec_txt.contains("chunk_20261105_150000.mp4:5.00-20.00"));
    assert!(spec_txt.contains("# Heartfelt: Quiet Pivot"));
    assert!(spec_txt.contains("chunk_20261105_150000.mp4:20.00-37.00"));
}