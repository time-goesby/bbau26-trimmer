use episode_align::merge::{
    MergeConfig, MergeMode, apply_merge_with_ops, plan_cue_mode_scene,
};
use episode_align::redbee::parse_blackdetect_stderr;
use episode_align::{MatchedCueSpan, SceneMatch};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use episode_align::align::{
    AlignConfig, LiveIndex, align_episode_to_livestream, build_ep_search_units,
    consolidate_aligned_scenes, match_scene_to_livestream,
};
use episode_align::redbee::{
    build_or_load_sidecar_srt_only, fuse_whisper_and_redbee, parse_redbee_srt,
    partition_episode_scenes, write_srt_cues,
};
use episode_align::unseen::{
    ExcludeConfig, ExcludeMode, UnseenExportRequest, collect_exclusion_windows,
    export_unseen_only_with_probe, revert_merge,
};
use episode_align::{
    AlignedScene, EpisodeCue, EpisodeScene, EpisodeSidecar, LiveChunkInfo, LiveCue, MuteGap,
    is_boilerplate_anchor, parse_iso_dt, strip_boilerplate_prefix, td_secs, tokenize,
};
use tempfile::TempDir;
use text_match::{has_number_conflict, normalize_text};

fn dt(y: i32, m: u32, d: u32, hh: u32, mm: u32, ss: u32) -> chrono::NaiveDateTime {
    NaiveDate::from_ymd_opt(y, m, d)
        .unwrap()
        .and_hms_opt(hh, mm, ss)
        .unwrap()
}

fn write_srt(path: &Path, cues: &[(f64, f64, &str)]) -> PathBuf {
    let owned: Vec<(f64, f64, String)> = cues
        .iter()
        .map(|&(s, e, t)| (s, e, t.to_string()))
        .collect();
    write_srt_cues(&owned, path).unwrap();
    path.to_path_buf()
}

fn make_sample_alignment_json(path: &Path) -> PathBuf {
    let payload = r#"{
  "schema_version": 1,
  "episode_id": "ep09",
  "aired_live_spans": [
    {
      "scene_id": 1,
      "live_start_iso": "2026-11-03T18:00:00",
      "live_end_iso": "2026-11-03T18:02:00",
      "live_coverage_ratio": 0.90,
      "confidence": 91.0,
      "matched_cue_spans": [
        {
          "chunk": "chunk_20261103_180000.mp4",
          "start_sec": 10.0,
          "end_sec": 15.0,
          "wall_iso": "2026-11-03T18:00:10",
          "end_iso": "2026-11-03T18:00:15",
          "score": 92.0
        },
        {
          "chunk": "chunk_20261103_180000.mp4",
          "start_sec": 20.0,
          "end_sec": 25.0,
          "wall_iso": "2026-11-03T18:00:20",
          "end_iso": "2026-11-03T18:00:25",
          "score": 90.0
        },
        {
          "chunk": "chunk_20261103_180100.mp4",
          "start_sec": 0.0,
          "end_sec": 5.0,
          "wall_iso": "2026-11-03T18:01:00",
          "end_iso": "2026-11-03T18:01:05",
          "score": 91.0
        }
      ]
    },
    {
      "scene_id": 2,
      "live_start_iso": "2026-11-03T18:10:00",
      "live_end_iso": "2026-11-03T18:20:00",
      "live_coverage_ratio": 0.10,
      "confidence": 88.0,
      "matched_cue_spans": [
        {
          "chunk": "chunk_20261103_181200.mp4",
          "start_sec": 0.0,
          "end_sec": 5.0,
          "wall_iso": "2026-11-03T18:12:00",
          "end_iso": "2026-11-03T18:12:05",
          "score": 88.0
        }
      ]
    }
  ],
  "scenes": [
    {
      "scene_id": 3,
      "ep_start_sec": 600.0,
      "ep_end_sec": 645.0,
      "ep_duration_sec": 45.0,
      "kind": "DIARY_ROOM",
      "status": "EPISODE_ONLY",
      "match": null,
      "insert_dt_iso": "2026-11-03T18:03:00.000",
      "placement_reason": "mute_gap(mute_dir)",
      "out_of_order": false,
      "target_chunk_name": "chunk_20261103_180300_ep09_03.mp4"
    }
  ]
}"#;
    fs::write(path, payload).unwrap();
    path.to_path_buf()
}

fn make_live_cues(
    base_dt: chrono::NaiveDateTime,
    entries: &[(f64, f64, &str, Option<&str>)],
) -> Vec<LiveCue> {
    entries
        .iter()
        .enumerate()
        .map(|(i, &(s, e, txt, spk))| {
            let norm = normalize_text(txt);
            let toks = tokenize(&norm);
            LiveCue {
                idx: i,
                chunk_name: "chunk_20261104_140000.mp4".to_string(),
                chunk_path: "chunk_20261104_140000.mp4".to_string(),
                chunk_start: s,
                chunk_end: e,
                wall_dt: base_dt + td_secs(s),
                end_dt: base_dt + td_secs(e),
                speaker: spk.map(String::from),
                text: txt.to_string(),
                norm_text: norm,
                tokens: toks,
            }
        })
        .collect()
}

fn ep_cue(idx: usize, start: f64, end: f64, text: &str, speaker: Option<&str>, is_bb: bool) -> EpisodeCue {
    EpisodeCue {
        idx,
        start,
        end,
        text: text.to_string(),
        speaker: speaker.map(String::from),
        is_big_brother: is_bb,
        ..Default::default()
    }
}

#[test]
fn test_02_parse_redbee_srt_recap_and_ad_replay_thresholds() {
    let td = TempDir::new().unwrap();
    let srt_path = write_srt(
        &td.path().join("ep09.srt"),
        &[
            (0.0, 3.0, "Previously on Big Brother Australia"),
            (3.5, 6.5, "Tonight everything changes inside the house"),
            (16.5, 20.0, "We are definitely going to win this challenge together"),
            (20.5, 24.0, "Keep your eyes on the red button right over there"),
            (24.5, 28.0, "Wait until Big Brother blows the starting whistle now"),
            (38.0, 41.5, "We are definitely going to win this challenge together"),
            (42.0, 45.5, "Keep your eyes on the red button right over there"),
            (46.0, 49.5, "Wait until Big Brother blows the starting whistle now"),
        ],
    );
    let cues = parse_redbee_srt(&srt_path).unwrap();
    assert!(cues.len() >= 8);
    assert!(cues[0].is_recap);
    assert!(cues[1].is_recap);
    assert!(!cues[2].is_recap);
    assert!(cues[5].is_ad_replay);
    assert!(cues[6].is_ad_replay);
    assert!(cues[7].is_ad_replay);
}

#[test]
fn test_02b_parse_redbee_srt_spares_6s_dramatic_pause() {
    let td = TempDir::new().unwrap();
    let srt_path = write_srt(
        &td.path().join("ep09_pause.srt"),
        &[
            (10.0, 13.5, "I am nominating the housemate standing right next to me"),
            (14.0, 17.5, "This was the hardest decision I have ever made tonight"),
            (18.0, 21.5, "Please do not take this personally after we leave here"),
            (27.5, 31.0, "I am nominating the housemate standing right next to me"),
            (31.5, 35.0, "This was the hardest decision I have ever made tonight"),
            (35.5, 39.0, "Please do not take this personally after we leave here"),
        ],
    );
    let cues = parse_redbee_srt(&srt_path).unwrap();
    assert!(!cues.iter().any(|c| c.is_ad_replay));
}

#[test]
fn test_02d_sidecar_caching_vs_force_rebuild() {
    let td = TempDir::new().unwrap();
    let srt_path = write_srt(&td.path().join("ep09.srt"), &[(5.0, 8.0, "Welcome to day nine")]);
    let sidecar_path = td.path().join("ep09_sidecar.json");

    let sc1 = build_or_load_sidecar_srt_only("ep09", None, Some(&srt_path), &sidecar_path, true).unwrap();
    assert!(sidecar_path.exists());
    assert_eq!(sc1.episode_id, "ep09");

    // Mutate generated_at on disk to verify cache reuse vs force rebuild
    let mut cached: EpisodeSidecar =
        serde_json::from_str(&fs::read_to_string(&sidecar_path).unwrap()).unwrap();
    cached.generated_at = "CACHED_MARKER".to_string();
    fs::write(&sidecar_path, serde_json::to_string(&cached).unwrap()).unwrap();

    let sc2 = build_or_load_sidecar_srt_only("ep09", None, Some(&srt_path), &sidecar_path, false).unwrap();
    assert_eq!(sc2.generated_at, "CACHED_MARKER");

    let sc3 = build_or_load_sidecar_srt_only("ep09", None, Some(&srt_path), &sidecar_path, true).unwrap();
    assert_ne!(sc3.generated_at, "CACHED_MARKER");
}

#[test]
fn test_04_and_05_exclusion_windows_scene_vs_cue_gap() {
    let td = TempDir::new().unwrap();
    let align_path = make_sample_alignment_json(&td.path().join("ep09_alignment.json"));

    let (scene_wins, scene_kept) = collect_exclusion_windows(
        std::slice::from_ref(&align_path),
        &ExcludeConfig {
            exclude_mode: ExcludeMode::Scene,
            keep_extended_ratio: 0.15,
            merge_gap_sec: 60.0,
            cue_pad_sec: 5.0,
            min_slice_sec: 2.0,
        },
    )
    .unwrap();
    assert_eq!(scene_wins.len(), 1);
    assert_eq!(scene_kept.len(), 1);

    let (cue_wins_8, _) = collect_exclusion_windows(
        std::slice::from_ref(&align_path),
        &ExcludeConfig {
            exclude_mode: ExcludeMode::Cue,
            keep_extended_ratio: 0.0,
            merge_gap_sec: 8.0,
            cue_pad_sec: 1.5,
            min_slice_sec: 2.0,
        },
    )
    .unwrap();
    assert_eq!(cue_wins_8.len(), 3);

    let (cue_wins_35, _) = collect_exclusion_windows(
        std::slice::from_ref(&align_path),
        &ExcludeConfig {
            exclude_mode: ExcludeMode::Cue,
            keep_extended_ratio: 0.0,
            merge_gap_sec: 35.0,
            cue_pad_sec: 1.5,
            min_slice_sec: 2.0,
        },
    )
    .unwrap();
    assert_eq!(cue_wins_35.len(), 2);
}

#[test]
fn test_08_revert_merge_roundtrip() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let seg_dir = root.join("segments");
    let replaced_root = root.join("replaced_by_ep");
    let bak_dir = replaced_root.join("ep09");
    fs::create_dir_all(&seg_dir).unwrap();
    fs::create_dir_all(&bak_dir).unwrap();

    let merged_ep = seg_dir.join("chunk_20261103_180000_ep09_0.mp4");
    fs::write(&merged_ep, b"ep09").unwrap();
    let orig_path = seg_dir.join("chunk_20261103_180000.mp4");
    let bak_path = bak_dir.join("chunk_20261103_180000.mp4");
    fs::write(&bak_path, b"orig_live").unwrap();

    let manifest = serde_json::json!({
        "episode_id": "ep09",
        "created_files": [merged_ep.display().to_string()],
        "moved_files": [{"original": orig_path.display().to_string(), "backup": bak_path.display().to_string()}],
    });
    fs::write(bak_dir.join("manifest.json"), manifest.to_string()).unwrap();

    revert_merge("ep09", &replaced_root).unwrap();
    assert!(!merged_ep.exists());
    assert!(orig_path.exists());
    assert_eq!(fs::read(&orig_path).unwrap(), b"orig_live");
    assert!(!bak_dir.join("manifest.json").exists());
}

#[test]
fn test_11_sdh_bridge_consolidation_and_slotting() {
    // 1. SDH cue bridges a 10s speech gap
    let cues = vec![
        ep_cue(0, 10.0, 14.0, "I like what you are wearing", None, false),
        ep_cue(1, 24.0, 28.0, "Why did I press that button", None, false),
    ];
    let split = partition_episode_scenes(&cues, &[], 40.0, 6.5, None);
    let bridged = partition_episode_scenes(&cues, &[], 40.0, 6.5, Some(&[[14.5, 23.5]]));
    assert_eq!(split.len(), 2);
    assert_eq!(bridged.len(), 1);

    // 2. Short <= 10s lead-in before post-ad replay absorbed into is_ad_replay
    let td = TempDir::new().unwrap();
    let srt_path = write_srt(
        &td.path().join("ep10_lead.srt"),
        &[
            (10.0, 14.0, "Do not speak to me disrespectfully like that again"),
            (14.5, 18.5, "You keep doing the exact same thing over and over"),
            (19.0, 23.0, "I have trouble getting my voice heard around everyone"),
            (35.0, 38.0, "Just let it play out right now"),
            (38.5, 42.5, "Do not speak to me disrespectfully like that again"),
            (43.0, 47.0, "You keep doing the exact same thing over and over"),
            (47.5, 51.5, "I have trouble getting my voice heard around everyone"),
        ],
    );
    let rb_cues = parse_redbee_srt(&srt_path).unwrap();
    assert!(rb_cues[3].is_ad_replay);

    // 3. consolidate_aligned_scenes absorbs <= 6s EPISODE_ONLY tail into MATCHED_LIVE
    let plan = vec![
        AlignedScene {
            scene_id: 1,
            ep_start_sec: 100.0,
            ep_end_sec: 200.0,
            ep_duration_sec: 100.0,
            status: "MATCHED_LIVE".to_string(),
            speakers: vec!["Ebony".to_string()],
            ..Default::default()
        },
        AlignedScene {
            scene_id: 2,
            ep_start_sec: 212.0,
            ep_end_sec: 213.5,
            ep_duration_sec: 1.5,
            status: "EPISODE_ONLY".to_string(),
            ..Default::default()
        },
    ];
    let c0 = ep_cue(0, 100.0, 200.0, "Shopping line", None, false);
    let c1 = ep_cue(1, 212.0, 213.5, "No-one will know.", None, false);
    let mut ep_map = HashMap::new();
    ep_map.insert(0, &c0);
    ep_map.insert(1, &c1);
    let mut sc_cues = HashMap::new();
    sc_cues.insert(1, vec![0]);
    sc_cues.insert(2, vec![1]);
    let (merged_plan, _) = consolidate_aligned_scenes(plan, &sc_cues, &ep_map, &[], 18.0);
    assert_eq!(merged_plan.len(), 1);
    assert_eq!(merged_plan[0].ep_end_sec, 213.5);

    // 4. Sub-allocatable MuteGap slots multiple EPISODE_ONLY scenes monotonically inside one blackout
    let root = td.path();
    let c_a = root.join("chunk_20261104_165000.mp4");
    let c_b = root.join("chunk_20261104_201600.mp4");
    fs::write(&c_a, b"a").unwrap();
    fs::write(&c_b, b"b").unwrap();
    write_srt(
        &c_a.with_extension("srt"),
        &[
            (5.0, 9.0, "We unpacked all the rice and capsicum from the weekly shop"),
            (10.0, 14.0, "Everyone is thrilled that the pantry is finally stocked again"),
            (15.0, 19.0, "Nobody noticed the hidden snacks tucked inside the skirt"),
        ],
    );
    write_srt(
        &c_b.with_extension("srt"),
        &[
            (5.0, 9.0, "This chickpea soup smells terrible and nobody wants to eat it"),
            (10.0, 14.0, "Pressing that flashing red button ruined our entire roast dinner"),
            (15.0, 19.0, "We should have left the mystery button completely untouched tonight"),
        ],
    );
    let live_chunks = vec![
        LiveChunkInfo {
            name: c_a.file_name().unwrap().to_str().unwrap().to_string(),
            path: c_a,
            start_dt: dt(2026, 11, 4, 16, 50, 0),
            end_dt: dt(2026, 11, 4, 16, 51, 0),
            duration_sec: 60.0,
        },
        LiveChunkInfo {
            name: c_b.file_name().unwrap().to_str().unwrap().to_string(),
            path: c_b,
            start_dt: dt(2026, 11, 4, 20, 16, 0),
            end_dt: dt(2026, 11, 4, 20, 17, 0),
            duration_sec: 60.0,
        },
    ];
    let mut mute_gaps = vec![MuteGap {
        start_dt: dt(2026, 11, 4, 19, 24, 0),
        end_dt: dt(2026, 11, 4, 20, 15, 0),
        duration_sec: 3060.0,
        source: "mute_dir".to_string(),
        claimed: false,
        cursor_dt: None,
    }];
    let sidecar = EpisodeSidecar {
        schema_version: 1,
        episode_id: "ep10".to_string(),
        generated_at: String::new(),
        video_path: None,
        srt_path: None,
        duration_sec: 320.0,
        srt_only: true,
        black_breaks: Vec::new(),
        sdh_spans: Vec::new(),
        cues: vec![
            ep_cue(0, 10.0, 14.0, "We unpacked all the rice and capsicum from the weekly shop", None, false),
            ep_cue(1, 15.0, 19.0, "Everyone is thrilled that the pantry is finally stocked again", None, false),
            ep_cue(2, 20.0, 24.0, "Nobody noticed the hidden snacks tucked inside the skirt", None, false),
            ep_cue(3, 100.0, 140.0, "Preparing honey carrots and barbecue chicken for dinner tonight", None, false),
            ep_cue(4, 150.0, 210.0, "Surrendering every cooked dinner plate inside the diary room tub", None, false),
            ep_cue(5, 300.0, 304.0, "This chickpea soup smells terrible and nobody wants to eat it", None, false),
            ep_cue(6, 305.0, 309.0, "Pressing that flashing red button ruined our entire roast dinner", None, false),
            ep_cue(7, 310.0, 314.0, "We should have left the mystery button completely untouched tonight", None, false),
        ],
        scenes: vec![
            EpisodeScene { scene_id: 1, start_sec: 10.0, end_sec: 24.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![0, 1, 2], speech_sec: 12.0, preview: "Shop".into(), ..Default::default() },
            EpisodeScene { scene_id: 2, start_sec: 100.0, end_sec: 140.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![3], speech_sec: 40.0, preview: "Dinner".into(), ..Default::default() },
            EpisodeScene { scene_id: 3, start_sec: 150.0, end_sec: 210.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![4], speech_sec: 60.0, preview: "Button".into(), ..Default::default() },
            EpisodeScene { scene_id: 4, start_sec: 300.0, end_sec: 314.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![5, 6, 7], speech_sec: 12.0, preview: "Soup".into(), ..Default::default() },
        ],
    };

    let aligned = align_episode_to_livestream(&sidecar, &live_chunks, &mut mute_gaps, &AlignConfig::default());
    let sc_by_id: HashMap<usize, &AlignedScene> =
        aligned.scenes.iter().map(|s| (s.scene_id, s)).collect();
    assert_eq!(sc_by_id[&1].status, "MATCHED_LIVE");
    assert_eq!(sc_by_id[&4].status, "MATCHED_LIVE");
    let t2 = parse_iso_dt(sc_by_id[&2].insert_dt_iso.as_deref().unwrap()).unwrap();
    let t3 = parse_iso_dt(sc_by_id[&3].insert_dt_iso.as_deref().unwrap()).unwrap();
    assert!(t2 >= dt(2026, 11, 4, 19, 24, 0));
    assert!(t2 < t3);
    assert!(t3 < dt(2026, 11, 4, 20, 15, 0));
}

#[test]
fn test_13_filter_moments_mode_a_strips_episode_clips_and_keeps_unseen() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let seg_dir = root.join("segments");
    fs::create_dir_all(&seg_dir).unwrap();
    let align_path = make_sample_alignment_json(&root.join("ep09_alignment.json"));
    let moments_in = root.join("combined_moments.txt");
    let moments_out = root.join("unseen_filtered.txt");

    for name in [
        "chunk_20261103_183000.mp4",
        "chunk_20261103_180000.mp4",
        "chunk_20261103_180300_ep09_03.mp4",
        "chunk_20261103_180000_ep09_head.mp4",
    ] {
        fs::write(seg_dir.join(name), b"xxxxxxxxxxxxxxxx").unwrap();
    }

    fs::write(
        &moments_in,
        "\
# Combined Day 9
chunk_20261103_180300_ep09_03.mp4:0-40
chunk_20261103_180300_ep09_99.mp4:0-10
chunk_20261103_180000_ep09_head.mp4:0-30
chunk_20261103_183000.mp4:0-30
chunk_20261103_190000.mp4:0-20
",
    )
    .unwrap();

    let cfg = ExcludeConfig::default();
    let req = UnseenExportRequest {
        align_paths: std::slice::from_ref(&align_path),
        segments_dir: &seg_dir,
        out_spec: &moments_out,
        out_exclude_json: None,
        days_spec: None,
        filter_moments: Some(&moments_in),
        cfg: &cfg,
    };
    export_unseen_only_with_probe(&req, &|_| 60.0).unwrap();

    let out_text = fs::read_to_string(&moments_out).unwrap();
    assert!(!out_text.contains("_ep09_03.mp4"));
    assert!(!out_text.contains("_ep09_99.mp4"));
    assert!(!out_text.contains("_ep09_head.mp4"));
    assert!(out_text.contains("chunk_20261103_183000.mp4:0-30"));
    assert!(out_text.contains("chunk_20261103_190000.mp4:0-20"));
}

#[test]
fn test_14_redbee_whisper_divergence_fusion_and_fallback_matching() {
    let wc = ep_cue(0, 10.2, 13.4, "wait are you serious mate we just won 50 000 today", None, false);
    let mut rc = ep_cue(0, 10.0, 13.5, "Wait—are you SERIOUS, mate?! We just won ¤50,000 today!", None, true);
    rc.redbee_speaker = Some("BIG BROTHER".to_string());
    let fused = fuse_whisper_and_redbee(vec![wc], &[rc], 1.2);
    assert!(fused[0].is_big_brother);
    assert_eq!(fused[0].redbee_speaker.as_deref(), Some("BIG BROTHER"));

    // Spelling/filler tolerance
    let base_dt = dt(2026, 11, 3, 18, 0, 0);
    let ep_cues = [ep_cue(0, 0.0, 3.0, "I mean, like, we are definitely going to win this", None, false),
        ep_cue(1, 5.0, 8.0, "I can't believe you actually did that", None, false),
        ep_cue(2, 10.0, 13.0, "Look at that favourite colour right there", None, false)];
    let ep_map: HashMap<usize, &EpisodeCue> = ep_cues.iter().map(|c| (c.idx, c)).collect();
    let live_cues = make_live_cues(
        base_dt,
        &[
            (0.0, 3.0, "we are definitely going to win this", None),
            (5.0, 8.0, "I cannot believe you actually did that", None),
            (10.0, 13.0, "Look at that favorite color right there", None),
        ],
    );
    let live = LiveIndex::build(live_cues, Some(&ep_map));
    let scene = EpisodeScene { cue_indices: vec![0, 1, 2], speech_sec: 9.0, ..Default::default() };
    let m = match_scene_to_livestream(&scene, &ep_map, &live, &AlignConfig::default()).unwrap();
    assert_eq!(m.matched_cue_count, 3);

    // Single middle-word Whisper substitution (0 shared 3-grams) matches via fallback index
    let ep_drift = [ep_cue(0, 0.0, 3.0, "you should really stop talking", None, false),
        ep_cue(1, 6.0, 9.0, "we never agreed to split the food rations", None, false),
        ep_cue(2, 12.0, 15.0, "everyone saw the chocolate stashed under the pillow", None, false)];
    let ep_drift_map: HashMap<usize, &EpisodeCue> = ep_drift.iter().map(|c| (c.idx, c)).collect();
    let live_drift = make_live_cues(
        base_dt,
        &[
            (0.0, 3.0, "you should definitely stop talking", None),
            (6.0, 9.0, "we never agreed to divide the food rations", None),
            (12.0, 15.0, "everyone saw the chocolates stashed under the pillow", None),
        ],
    );
    let live_idx = LiveIndex::build(live_drift, Some(&ep_drift_map));
    let dm = match_scene_to_livestream(&scene, &ep_drift_map, &live_idx, &AlignConfig::default()).unwrap();
    assert_eq!(dm.matched_cue_count, 3);
}

#[test]
fn test_15_prefix_stripping_split_cues_topk_and_outlier_trim() {
    let base_dt = dt(2026, 11, 4, 14, 0, 0);
    let live_cues = make_live_cues(
        base_dt,
        &[
            (0.0, 4.0, "Your next customer requires some lawn maintenance.", Some("Big Brother")),
            (10.0, 14.0, "Keep me focused because I get distracted.", Some("Anita")),
            (20.0, 22.0, "Where do you", Some("Austin")),
            (22.5, 24.5, "want the scraps right now?", Some("Austin")),
            (30.0, 34.0, "No fluffing around Anita.", Some("Austin")),
            (950.0, 954.0, "I get distracted when I'm working with a hot guy.", Some("Anita")),
            (7200.0, 7204.0, "No fluffing around Anita.", Some("Austin")),
        ],
    );
    let ep_cues = [ep_cue(0, 0.0, 4.0, "This is Big Brother. Your next customer requires some lawn maintenance.", Some("Big Brother"), true),
        ep_cue(1, 5.0, 7.0, "This is Big Brother. Please leave the Big Brother house.", Some("Big Brother"), true),
        ep_cue(2, 10.0, 11.5, "Keep me focused.", Some("Anita"), false),
        ep_cue(3, 12.0, 13.5, "I get distracted.", Some("Anita"), false),
        ep_cue(4, 18.0, 21.0, "Where do you want the scraps right now?", Some("Austin"), false),
        ep_cue(5, 25.0, 28.0, "No fluffing around, Anita.", Some("Austin"), false),
        ep_cue(6, 32.0, 36.0, "I get distracted when I'm working with a hot guy.", Some("Anita"), false)];

    assert_eq!(
        strip_boilerplate_prefix(&normalize_text("This is Big Brother. Your next customer requires some lawn maintenance.")),
        "your next customer requires some lawn maintenance"
    );
    assert!(is_boilerplate_anchor(&strip_boilerplate_prefix(&normalize_text(
        "This is Big Brother. Please leave the Big Brother house."
    ))));

    let ep_map: HashMap<usize, &EpisodeCue> = ep_cues.iter().map(|c| (c.idx, c)).collect();
    let live = LiveIndex::build(live_cues, Some(&ep_map));
    let scene = EpisodeScene {
        cue_indices: (0..ep_cues.len()).collect(),
        speech_sec: 22.0,
        ..Default::default()
    };
    let m = match_scene_to_livestream(&scene, &ep_map, &live, &AlignConfig::default()).unwrap();
    assert_eq!(m.matched_cue_count, 4);
    assert_eq!(parse_iso_dt(&m.live_start_iso).unwrap(), base_dt);
    assert_eq!(parse_iso_dt(&m.live_end_iso).unwrap(), base_dt + td_secs(34.0));
}

#[test]
fn test_16_apostrophe_normalization_and_min_content_words() {
    assert_eq!(
        normalize_text("Don't worry, they’re not going."),
        normalize_text("Dont worry, theyre not going.")
    );
    assert_eq!(tokenize("I'm sure it's fine"), vec!["im", "sure", "its", "fine"]);

    let cues = [ep_cue(0, 0.0, 2.0, "Yeah, I don't know what it is.", None, false),
        ep_cue(1, 5.0, 7.0, "Oh my God, yeah, I know.", None, false),
        ep_cue(2, 10.0, 12.0, "It is what it is.", None, false),
        ep_cue(3, 15.0, 17.5, "Oh my god, they're so small.", None, false),
        ep_cue(4, 20.0, 22.5, "You literally have to do it with scissors.", None, false)];
    let refs: Vec<&EpisodeCue> = cues.iter().collect();
    let units = build_ep_search_units(&refs, 2.0, 2);
    let kept: Vec<Vec<usize>> = units.into_iter().map(|u| u.cue_indices).collect();
    assert_eq!(kept, vec![vec![3], vec![4]]);
}

#[test]
fn test_17_number_conflict_30cm_vs_5cm_and_pa_boundary_trim() {
    assert!(has_number_conflict(
        &normalize_text("would like it cut down to 30 centimeters high"),
        &normalize_text("would like it cut down to five centimetres high"),
    ));

    let base_dt = dt(2026, 11, 4, 14, 44, 42);
    let live_cues = make_live_cues(
        base_dt,
        &[
            (0.0, 4.0, "Your next customer requires some lawn maintenance.", Some("Big Brother")),
            (11.0, 17.0, "The customer is very particular about their lawn and would like it cut down to 30 centimeters high.", Some("Big Brother")),
            (28.0, 34.0, "So he doesn't want these little overgrowths gone.", Some("Austin")),
            (71.0, 73.5, "You literally have to know it was scissors.", Some("Austin")),
            (74.0, 76.5, "Oh my god, they're so small.", Some("Anita")),
            (109.0, 111.5, "No fluffing around Anita.", Some("Austin")),
            (113.0, 116.5, "Keep me focused because I get distracted.", Some("Anita")),
            (117.0, 118.5, "Where do you want the scraps?", Some("Austin")),
            (118.0, 121.0, "I get distracted when I'm working with a hot guy.", Some("Anita")),
        ],
    );
    let ep_cues = vec![
        ep_cue(0, 0.0, 4.0, "This is Big Brother. Your next customer requires some lawn maintenance.", Some("Big Brother"), true),
        ep_cue(1, 5.5, 11.5, "The customer is very particular about their lawn and would like it cut down to five centimetres high.", Some("Big Brother"), true),
        ep_cue(2, 13.5, 16.0, "You literally have to do it with scissors.", Some("Big Brother"), false),
        ep_cue(3, 21.5, 23.0, "Oh my god, they're so small.", Some("Anita"), false),
        ep_cue(4, 23.1, 25.0, "No fluffing around, Anita.", Some("Austin"), false),
        ep_cue(5, 28.4, 29.6, "Keep me focused.", Some("Anita"), false),
        ep_cue(6, 29.8, 30.8, "I get distracted.", Some("Anita"), false),
        ep_cue(7, 31.0, 32.0, "Where do you want the scraps?", Some("Austin"), false),
        ep_cue(8, 32.1, 34.5, "I get distracted when I'm working with a hot guy.", Some("Anita"), false),
    ];
    let ep_map: HashMap<usize, &EpisodeCue> = ep_cues.iter().map(|c| (c.idx, c)).collect();
    let live = LiveIndex::build(live_cues, Some(&ep_map));
    let scene = EpisodeScene {
        cue_indices: (0..ep_cues.len()).collect(),
        speech_sec: 34.0,
        ..Default::default()
    };

    let m = match_scene_to_livestream(&scene, &ep_map, &live, &AlignConfig::default()).unwrap();
    assert_eq!(parse_iso_dt(&m.live_start_iso).unwrap(), base_dt + td_secs(71.0));
    assert_eq!(parse_iso_dt(&m.live_end_iso).unwrap(), base_dt + td_secs(121.0));
    assert_eq!(m.pa_boundary_trimmed, 1);
}

#[test]
fn test_18_pa_cast_conflict_monotonicity_stutter_and_wide_gap() {
    let base_dt = dt(2026, 11, 4, 15, 0, 0);

    // 1. PA-template-only scene calling different housemates is rejected
    let live_pa = make_live_cues(
        base_dt,
        &[
            (0.0, 2.0, "Austin and Anita.", Some("Big Brother")),
            (2.5, 5.5, "Your shift at the Hire a Housemate workshop begins now.", Some("Big Brother")),
            (6.0, 9.0, "Please put on your uniforms and report to the workshop.", Some("Big Brother")),
            (9.5, 12.0, "Your tools will be waiting inside the workshop room.", Some("Big Brother")),
        ],
    );
    let ep_pa = [ep_cue(0, 0.0, 2.0, "Talia and Matthew.", Some("Big Brother"), true),
        ep_cue(1, 2.5, 5.5, "Your shift at the Hire a Housemate workshop begins now.", Some("Big Brother"), true),
        ep_cue(2, 6.0, 9.0, "Please put on your uniforms and report to the workshop.", Some("Big Brother"), true),
        ep_cue(3, 9.5, 12.0, "Your tools will be waiting inside the workshop room.", Some("Big Brother"), true)];
    let ep_pa_map: HashMap<usize, &EpisodeCue> = ep_pa.iter().map(|c| (c.idx, c)).collect();
    let mut live_idx = LiveIndex::build(live_pa, Some(&ep_pa_map));
    live_idx.cast_names = ["austin", "anita", "tahlia", "matthew"]
        .into_iter()
        .map(String::from)
        .collect::<HashSet<_>>();
    let scene_4 = EpisodeScene { cue_indices: vec![0, 1, 2, 3], speech_sec: 12.0, ..Default::default() };
    assert!(match_scene_to_livestream(&scene_4, &ep_pa_map, &live_idx, &AlignConfig::default()).is_none());

    // 2. Reverse-order scrambled hits fail monotonicity floor
    let rev_entries = [
        (0.0, 3.0, "Everyone ran outside to watch the helicopter landing", Some("Ryan")),
        (60.0, 63.0, "Nobody remembered to lock the pantry door after lunch", Some("Ebony")),
        (120.0, 123.0, "Somebody hid three chocolate bars underneath the pillow", Some("Matthew")),
        (180.0, 183.0, "The entire backyard smelled like burnt chickpea soup", Some("Anita")),
    ];
    let rev_live = make_live_cues(base_dt, &rev_entries);
    let ep_rev = [ep_cue(0, 0.0, 3.0, rev_entries[3].2, None, false),
        ep_cue(1, 5.0, 8.0, rev_entries[2].2, None, false),
        ep_cue(2, 10.0, 13.0, rev_entries[1].2, None, false),
        ep_cue(3, 15.0, 18.0, rev_entries[0].2, None, false)];
    let ep_rev_map: HashMap<usize, &EpisodeCue> = ep_rev.iter().map(|c| (c.idx, c)).collect();
    let rev_idx = LiveIndex::build(rev_live, Some(&ep_rev_map));
    assert!(match_scene_to_livestream(&scene_4, &ep_rev_map, &rev_idx, &AlignConfig::default()).is_none());

    // 3. Single-word repeated stutter fails unique content-word gate
    let stutter = ep_cue(0, 0.0, 2.0, "scissors scissors scissors scissors", None, false);
    assert!(build_ep_search_units(&[&stutter], 2.0, 2).is_empty());

    // 4. Wide internal livestream gap (> 240s, low coverage) sets has_wide_live_gap
    let mut wide_entries: Vec<(f64, f64, String, Option<&str>)> = vec![
        (0.0, 3.0, rev_entries[0].2.to_string(), Some("Ryan")),
        (5.0, 8.0, rev_entries[1].2.to_string(), Some("Ebony")),
        (320.0, 323.0, rev_entries[2].2.to_string(), Some("Matthew")),
        (325.0, 328.0, rev_entries[3].2.to_string(), Some("Anita")),
    ];
    for k in (20..300).step_by(5) {
        wide_entries.push((k as f64, (k + 4) as f64, format!("Unrelated livestream chatter number {k} in kitchen"), Some("Heath")));
    }
    let wide_refs: Vec<(f64, f64, &str, Option<&str>)> = wide_entries
        .iter()
        .map(|(s, e, t, spk)| (*s, *e, t.as_str(), *spk))
        .collect();
    let wide_live = make_live_cues(base_dt, &wide_refs);
    let ep_wide = [ep_cue(0, 0.0, 3.0, rev_entries[0].2, None, false),
        ep_cue(1, 5.0, 8.0, rev_entries[1].2, None, false),
        ep_cue(2, 12.0, 15.0, rev_entries[2].2, None, false),
        ep_cue(3, 17.0, 20.0, rev_entries[3].2, None, false)];
    let ep_wide_map: HashMap<usize, &EpisodeCue> = ep_wide.iter().map(|c| (c.idx, c)).collect();
    let wide_idx = LiveIndex::build(wide_live, Some(&ep_wide_map));
    let wm = match_scene_to_livestream(&scene_4, &ep_wide_map, &wide_idx, &AlignConfig::default()).unwrap();
    assert!(wm.has_wide_live_gap);
    assert!(wm.max_internal_live_gap_sec > 240.0);
}

#[test]
fn test_19_sdh_outro_speaker_cut_weak_island_and_sparse_cluster_guards() {
    // 1. Parenthesized Red Bee outro credit triggers is_outro via sdh_tags
    let td = TempDir::new().unwrap();
    let srt_path = write_srt(
        &td.path().join("ep11_outro.srt"),
        &[
            (10.0, 14.0, "Everyone headed back inside after the challenge."),
            (20.0, 23.0, "(CAPTIONS BY RED BEE MEDIA)"),
        ],
    );
    let rb = parse_redbee_srt(&srt_path).unwrap();
    assert!(!rb[0].is_outro);
    assert!(rb[1].is_outro);

    // 2. new_speaker_cut splits on >= 4.5s gap with a new speaker when black_breaks is empty
    let spk_cues = [
        ep_cue(0, 0.0, 15.0, "First housemate talking in kitchen", Some("Austin"), false),
        ep_cue(1, 20.0, 35.0, "Different housemate in diary room", Some("Anita"), false),
    ];
    let split_no_black = partition_episode_scenes(&spk_cues, &[], 40.0, 6.5, None);
    let kept_with_black = partition_episode_scenes(&spk_cues, &[[0.0, 0.4]], 40.0, 6.5, None);
    assert_eq!(split_no_black.len(), 2);
    assert_eq!(kept_with_black.len(), 1);

    // 3. Weak 1-hit tail island (< 84 score, > 240s gap) is trimmed from stronger core
    let base_dt = dt(2026, 11, 5, 16, 0, 0);
    let island_live = make_live_cues(
        base_dt,
        &[
            (0.0, 3.0, "Everyone ran outside to watch the helicopter landing", Some("Ryan")),
            (5.0, 8.0, "Nobody remembered to lock the pantry door after lunch", Some("Ebony")),
            (10.0, 13.0, "Somebody hid three chocolate bars underneath the pillow", Some("Matthew")),
            // Weak fuzzy match (~78.2 score, in [72, 84)) 300s later
            (320.0, 323.0, "The whole backyard felt completely awkward right now", Some("Anita")),
        ],
    );
    let island_ep = [
        ep_cue(0, 0.0, 3.0, "Everyone ran outside to watch the helicopter landing", None, false),
        ep_cue(1, 5.0, 8.0, "Nobody remembered to lock the pantry door after lunch", None, false),
        ep_cue(2, 10.0, 13.0, "Somebody hid three chocolate bars underneath the pillow", None, false),
        ep_cue(3, 15.0, 18.0, "The whole backyard felt completely different after dark", None, false),
    ];
    let island_map: HashMap<usize, &EpisodeCue> = island_ep.iter().map(|c| (c.idx, c)).collect();
    let island_idx = LiveIndex::build(island_live, Some(&island_map));
    let scene_4 = EpisodeScene { cue_indices: vec![0, 1, 2, 3], speech_sec: 12.0, ..Default::default() };
    let m = match_scene_to_livestream(&scene_4, &island_map, &island_idx, &AlignConfig::default()).unwrap();
    assert_eq!(m.matched_cue_count, 3);
    assert_eq!(parse_iso_dt(&m.live_end_iso).unwrap(), base_dt + td_secs(13.0));

    // 4. Ultra-brief (< 3.0s matched speech) cluster spread > 120s is rejected
    let sparse_live = make_live_cues(
        base_dt,
        &[
            (0.0, 0.6, "Everyone ran outside to watch the helicopter landing", None),
            (70.0, 70.6, "Nobody remembered to lock the pantry door after lunch", None),
            (140.0, 140.6, "Somebody hid three chocolate bars underneath the pillow", None),
        ],
    );
    let sparse_ep = [
        ep_cue(0, 0.0, 3.0, "Everyone ran outside to watch the helicopter landing", None, false),
        ep_cue(1, 5.0, 8.0, "Nobody remembered to lock the pantry door after lunch", None, false),
        ep_cue(2, 10.0, 13.0, "Somebody hid three chocolate bars underneath the pillow", None, false),
    ];
    let sparse_map: HashMap<usize, &EpisodeCue> = sparse_ep.iter().map(|c| (c.idx, c)).collect();
    let sparse_idx = LiveIndex::build(sparse_live, Some(&sparse_map));
    let scene_3 = EpisodeScene { cue_indices: vec![0, 1, 2], speech_sec: 9.0, ..Default::default() };
    assert!(match_scene_to_livestream(&scene_3, &sparse_map, &sparse_idx, &AlignConfig::default()).is_none());
}

#[test]
fn test_20_two_cue_rescue_ep_spans_and_weak_hint_short_gap_guards() {
    let base_dt = dt(2026, 11, 5, 17, 0, 0);

    // 1. High-precision 2-cue match (>= 92 score, close in time, >= 6 content words with entity)
    //    succeeds even when min_match_cues == 3 and records ep_start_sec / ep_end_sec
    let pair_live = make_live_cues(
        base_dt,
        &[
            (0.0, 4.0, "Austin hid 50 dollars inside the garden shed", Some("Anita")),
            (12.0, 16.0, "Nobody expects the secret double eviction tonight", Some("Austin")),
        ],
    );
    let pair_ep = [
        ep_cue(0, 100.0, 104.0, "Austin hid 50 dollars inside the garden shed", Some("Anita"), false),
        ep_cue(1, 110.0, 114.0, "Nobody expects the secret double eviction tonight", Some("Austin"), false),
    ];
    let pair_map: HashMap<usize, &EpisodeCue> = pair_ep.iter().map(|c| (c.idx, c)).collect();
    let pair_idx = LiveIndex::build(pair_live, Some(&pair_map));
    let pair_scene = EpisodeScene { cue_indices: vec![0, 1], speech_sec: 8.0, ..Default::default() };

    let m = match_scene_to_livestream(&pair_scene, &pair_map, &pair_idx, &AlignConfig::default()).unwrap();
    assert_eq!(m.matched_cue_count, 2);
    assert_eq!(m.matched_cue_spans[0].ep_start_sec, Some(100.0));
    assert_eq!(m.matched_cue_spans[0].ep_end_sec, Some(104.0));
    assert_eq!(m.matched_cue_spans[1].ep_start_sec, Some(110.0));
    assert_eq!(m.matched_cue_spans[1].ep_end_sec, Some(114.0));

    // 2. Weak-hint boilerplate ("three two one on the sound of the klaxon") is ignored,
    //    and short_gap_pen prefers a >= 180s mute gap over a tiny < 180s mute gap
    let td = TempDir::new().unwrap();
    let root = td.path();
    let c_a = root.join("chunk_20261105_180000.mp4");
    let c_mid = root.join("chunk_20261105_181500.mp4");
    let c_b = root.join("chunk_20261105_185000.mp4");
    for p in [&c_a, &c_mid, &c_b] {
        fs::write(p, b"x").unwrap();
    }
    write_srt(
        &c_a.with_extension("srt"),
        &[
            (5.0, 9.0, "We unpacked all the rice and capsicum from the weekly shop"),
            (10.0, 14.0, "Everyone is thrilled that the pantry is finally stocked again"),
            (15.0, 19.0, "Nobody noticed the hidden snacks tucked inside the skirt"),
        ],
    );
    write_srt(
        &c_mid.with_extension("srt"),
        &[(5.0, 9.0, "Three two one on the sound of the klaxon your time starts now")],
    );
    write_srt(
        &c_b.with_extension("srt"),
        &[
            (5.0, 9.0, "This chickpea soup smells terrible and nobody wants to eat it"),
            (10.0, 14.0, "Pressing that flashing red button ruined our entire roast dinner"),
            (15.0, 19.0, "We should have left the mystery button completely untouched tonight"),
        ],
    );

    let live_chunks = vec![
        LiveChunkInfo {
            name: c_a.file_name().unwrap().to_str().unwrap().to_string(),
            path: c_a,
            start_dt: dt(2026, 11, 5, 18, 0, 0),
            end_dt: dt(2026, 11, 5, 18, 1, 0),
            duration_sec: 60.0,
        },
        LiveChunkInfo {
            name: c_mid.file_name().unwrap().to_str().unwrap().to_string(),
            path: c_mid,
            start_dt: dt(2026, 11, 5, 18, 15, 0),
            end_dt: dt(2026, 11, 5, 18, 16, 0),
            duration_sec: 60.0,
        },
        LiveChunkInfo {
            name: c_b.file_name().unwrap().to_str().unwrap().to_string(),
            path: c_b,
            start_dt: dt(2026, 11, 5, 18, 50, 0),
            end_dt: dt(2026, 11, 5, 18, 51, 0),
            duration_sec: 60.0,
        },
    ];
    let mut mute_gaps = vec![
        // Short 60s gap right near midpoint (penalized by +900s without a real hint)
        MuteGap {
            start_dt: dt(2026, 11, 5, 18, 25, 0),
            end_dt: dt(2026, 11, 5, 18, 26, 0),
            duration_sec: 60.0,
            source: "mute_dir".to_string(),
            claimed: false,
            cursor_dt: None,
        },
        // Long 360s blackout 5 minutes later (preferred over the 60s gap)
        MuteGap {
            start_dt: dt(2026, 11, 5, 18, 30, 0),
            end_dt: dt(2026, 11, 5, 18, 36, 0),
            duration_sec: 360.0,
            source: "mute_dir".to_string(),
            claimed: false,
            cursor_dt: None,
        },
    ];
    let sidecar = EpisodeSidecar {
        schema_version: 1,
        episode_id: "ep11".to_string(),
        duration_sec: 320.0,
        srt_only: true,
        cues: vec![
            ep_cue(0, 10.0, 14.0, "We unpacked all the rice and capsicum from the weekly shop", None, false),
            ep_cue(1, 15.0, 19.0, "Everyone is thrilled that the pantry is finally stocked again", None, false),
            ep_cue(2, 20.0, 24.0, "Nobody noticed the hidden snacks tucked inside the skirt", None, false),
            ep_cue(3, 150.0, 190.0, "Three two one on the sound of the klaxon your time starts now", None, false),
            ep_cue(4, 300.0, 304.0, "This chickpea soup smells terrible and nobody wants to eat it", None, false),
            ep_cue(5, 305.0, 309.0, "Pressing that flashing red button ruined our entire roast dinner", None, false),
            ep_cue(6, 310.0, 314.0, "We should have left the mystery button completely untouched tonight", None, false),
        ],
        scenes: vec![
            EpisodeScene { scene_id: 1, start_sec: 10.0, end_sec: 24.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![0, 1, 2], speech_sec: 12.0, ..Default::default() },
            EpisodeScene { scene_id: 2, start_sec: 150.0, end_sec: 190.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![3], speech_sec: 40.0, ..Default::default() },
            EpisodeScene { scene_id: 3, start_sec: 300.0, end_sec: 314.0, kind: "HOUSE_SCENE".into(), cue_indices: vec![4, 5, 6], speech_sec: 12.0, ..Default::default() },
        ],
        ..Default::default()
    };

    let aligned = align_episode_to_livestream(&sidecar, &live_chunks, &mut mute_gaps, &AlignConfig::default());
    let sc2 = &aligned.scenes[1];
    assert_eq!(sc2.status, "EPISODE_ONLY");
    // Must NOT pick +hint (klaxon boilerplate) and must land inside the 18:30-18:36 long blackout
    assert_eq!(sc2.placement_reason.as_deref(), Some("mute_gap(mute_dir)"));
    let t2 = parse_iso_dt(sc2.insert_dt_iso.as_deref().unwrap()).unwrap();
    assert!(t2 >= dt(2026, 11, 5, 18, 30, 0) && t2 < dt(2026, 11, 5, 18, 36, 0));
}

#[test]
fn test_21_blackdetect_stderr_parser() {
    let stderr = "\
[blackdetect @ 000001] black_start:12.345 black_end:13.100 black_duration:0.755
frame= 1200 fps=400 q=-0.0 size=N/A time=00:00:40.00 bitrate=N/A
[blackdetect @ 000001] black_start:645.2 black_end:646.95 black_duration:1.75
";
    let breaks = parse_blackdetect_stderr(stderr);
    assert_eq!(breaks, vec![[12.345, 13.1], [645.2, 646.95]]);
}

#[test]
fn test_22_plan_cue_mode_scene_splits_and_handles_intercutting() {
    let mk = |wall: &str, end: &str, ep_s: f64, ep_e: f64| MatchedCueSpan {
        chunk: "chunk_20261105_180000.mp4".to_string(),
        start_sec: 0.0,
        end_sec: 4.0,
        wall_iso: wall.to_string(),
        end_iso: end.to_string(),
        ep_start_sec: Some(ep_s),
        ep_end_sec: Some(ep_e),
        score: 94.0,
    };

    // 1. Two dense clusters separated by a 120s un-aired live gap + an isolated 1-cue stray
    let sc = AlignedScene {
        scene_id: 5,
        ep_start_sec: 100.0,
        ep_end_sec: 160.0,
        ep_duration_sec: 60.0,
        status: "MATCHED_LIVE".to_string(),
        matched: Some(SceneMatch {
            live_start_iso: "2026-11-05T18:00:00.000".to_string(),
            live_end_iso: "2026-11-05T18:06:00.000".to_string(),
            live_span_sec: 360.0,
            live_speech_sec: 300.0,
            live_coverage_ratio: 0.20,
            matched_cue_count: 5,
            confidence: 94.0,
            max_internal_live_gap_sec: 120.0,
            has_wide_live_gap: false,
            pa_boundary_trimmed: 0,
            matched_cue_spans: vec![
                mk("2026-11-05T18:00:10.000", "2026-11-05T18:00:14.000", 102.0, 106.0),
                mk("2026-11-05T18:00:20.000", "2026-11-05T18:00:24.000", 112.0, 116.0),
                // Isolated 1-cue stray > 60s away -> dropped because multi-cue clusters exist
                mk("2026-11-05T18:02:00.000", "2026-11-05T18:02:03.000", 125.0, 128.0),
                // Second dense cluster
                mk("2026-11-05T18:04:00.000", "2026-11-05T18:04:04.000", 136.0, 140.0),
                mk("2026-11-05T18:04:10.000", "2026-11-05T18:04:14.000", 148.0, 152.0),
            ],
        }),
        ..Default::default()
    };

    let plan = plan_cue_mode_scene(&sc, "ep10", 60.0, 3.0).unwrap();
    assert_eq!(plan.live_spans.len(), 2);
    assert_eq!(plan.ep_slices.len(), 2);
    // Midpoint between cluster 1 ep_hi (116.0) and cluster 2 ep_lo (136.0) is 126.0
    assert_eq!(plan.ep_slices[0].ep_start_sec, 100.0);
    assert_eq!(plan.ep_slices[0].ep_end_sec, 126.0);
    assert_eq!(plan.ep_slices[0].target_name, "chunk_20261105_180010_ep10_0501.mp4");
    assert_eq!(plan.ep_slices[1].ep_start_sec, 126.0);
    assert_eq!(plan.ep_slices[1].ep_end_sec, 160.0);
    assert_eq!(plan.ep_slices[1].target_name, "chunk_20261105_180400_ep10_0502.mp4");

    // 2. Intercutting (later live cluster overlaps earlier episode time) collapses to 1 episode slice
    //    while keeping both live spans replaced
    let mut intercut = sc.clone();
    if let Some(ref mut m) = intercut.matched {
        m.matched_cue_spans = vec![
            mk("2026-11-05T18:00:10.000", "2026-11-05T18:00:14.000", 102.0, 130.0),
            mk("2026-11-05T18:00:20.000", "2026-11-05T18:00:24.000", 131.0, 140.0),
            mk("2026-11-05T18:04:00.000", "2026-11-05T18:04:04.000", 120.0, 124.0),
            mk("2026-11-05T18:04:10.000", "2026-11-05T18:04:14.000", 145.0, 150.0),
        ];
    }
    let ic_plan = plan_cue_mode_scene(&intercut, "ep10", 60.0, 3.0).unwrap();
    assert_eq!(ic_plan.live_spans.len(), 2);
    assert_eq!(ic_plan.ep_slices.len(), 1);
    assert_eq!(ic_plan.ep_slices[0].ep_start_sec, 100.0);
    assert_eq!(ic_plan.ep_slices[0].ep_end_sec, 160.0);
}

#[test]
fn test_23_apply_merge_cue_mode_sidecar_status_crash_guard_and_revert() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let seg_dir = root.join("segments");
    let replaced_root = root.join("replaced_by_ep");
    fs::create_dir_all(&seg_dir).unwrap();

    let ep_video = root.join("ep10.mp4");
    fs::write(&ep_video, b"fake-episode-video").unwrap();

    // Three 60s livestream chunks: 18:00 (matched cluster 1), 18:01 (un-aired middle), 18:02 (matched cluster 2)
    let c0 = seg_dir.join("chunk_20261105_180000.mp4");
    let c1 = seg_dir.join("chunk_20261105_180100.mp4");
    let c2 = seg_dir.join("chunk_20261105_180200.mp4");
    for p in [&c0, &c1, &c2] {
        fs::write(p, b"orig-live-mp4").unwrap();
    }
    write_srt(
        &c0.with_extension("srt"),
        &[
            (2.0, 6.0, "Early livestream line before cluster"),
            (25.0, 35.0, "Cluster one matched line"),
        ],
    );
    fs::write(c0.with_extension("json"), r#"{"chunk":"chunk_20261105_180000.mp4"}"#).unwrap();

    let sidecar_path = root.join("ep10_sidecar.json");
    let sidecar = EpisodeSidecar {
        schema_version: 1,
        episode_id: "ep10".to_string(),
        video_path: Some(ep_video.display().to_string()),
        duration_sec: 300.0,
        cues: vec![
            ep_cue(0, 10.0, 14.0, "Episode cluster one line", Some("Austin"), false),
            ep_cue(1, 35.0, 39.0, "Episode cluster two line", Some("Anita"), false),
            ep_cue(2, 100.0, 110.0, "Exclusive diary room confession", Some("Ryan"), false),
        ],
        ..Default::default()
    };
    fs::write(&sidecar_path, serde_json::to_string_pretty(&sidecar).unwrap()).unwrap();

    let align_path = root.join("ep10_alignment.json");
    let align_json = serde_json::json!({
        "schema_version": 1,
        "episode_id": "ep10",
        "video_path": ep_video.display().to_string(),
        "sidecar_path": sidecar_path.display().to_string(),
        "scenes": [
            {
                "scene_id": 1,
                "ep_start_sec": 8.0,
                "ep_end_sec": 42.0,
                "ep_duration_sec": 34.0,
                "kind": "HOUSE_SCENE",
                "status": "MATCHED_LIVE",
                "insert_dt_iso": "2026-11-05T18:00:25.000",
                "target_chunk_name": "chunk_20261105_180025_ep10_01.mp4",
                "match": {
                    "live_start_iso": "2026-11-05T18:00:25.000",
                    "live_end_iso": "2026-11-05T18:02:45.000",
                    "live_span_sec": 140.0,
                    "live_speech_sec": 120.0,
                    "live_coverage_ratio": 0.20,
                    "matched_cue_count": 4,
                    "confidence": 93.0,
                    "matched_cue_spans": [
                        {"chunk":"chunk_20261105_180000.mp4","start_sec":25.0,"end_sec":30.0,"wall_iso":"2026-11-05T18:00:25.000","end_iso":"2026-11-05T18:00:30.000","ep_start_sec":10.0,"ep_end_sec":14.0,"score":95.0},
                        {"chunk":"chunk_20261105_180000.mp4","start_sec":32.0,"end_sec":36.0,"wall_iso":"2026-11-05T18:00:32.000","end_iso":"2026-11-05T18:00:36.000","ep_start_sec":15.0,"ep_end_sec":18.0,"score":93.0},
                        {"chunk":"chunk_20261105_180200.mp4","start_sec":25.0,"end_sec":30.0,"wall_iso":"2026-11-05T18:02:25.000","end_iso":"2026-11-05T18:02:30.000","ep_start_sec":32.0,"ep_end_sec":36.0,"score":92.0},
                        {"chunk":"chunk_20261105_180200.mp4","start_sec":32.0,"end_sec":36.0,"wall_iso":"2026-11-05T18:02:32.000","end_iso":"2026-11-05T18:02:36.000","ep_start_sec":37.0,"ep_end_sec":40.0,"score":92.0}
                    ]
                }
            },
            {
                "scene_id": 2,
                "ep_start_sec": 98.0,
                "ep_end_sec": 115.0,
                "ep_duration_sec": 17.0,
                "kind": "DIARY_ROOM",
                "status": "EPISODE_ONLY",
                "insert_dt_iso": "2026-11-05T18:03:00.000",
                "target_chunk_name": "chunk_20261105_180300_ep10_02.mp4",
                "match": null
            }
        ]
    });
    fs::write(&align_path, align_json.to_string()).unwrap();

    // 1. Orphan backup file without manifest.json must block apply_merge
    let orphan_dir = replaced_root.join("ep10");
    fs::create_dir_all(&orphan_dir).unwrap();
    fs::write(orphan_dir.join("chunk_20261105_170000.mp4"), b"orphan").unwrap();
    let cfg = MergeConfig {
        merge_mode: MergeMode::Cue,
        merge_cue_gap: 60.0,
        merge_cue_pad: 3.0,
        ..Default::default()
    };
    let fake_encode = |_src: &Path, _s: f64, _d: f64, out: &Path, _codec, _cq| -> bool {
        fs::write(out, b"encoded-slice").is_ok()
    };
    assert!(apply_merge_with_ops(&align_path, &seg_dir, &replaced_root, &cfg, &|_| 60.0, &fake_encode).is_err());
    fs::remove_dir_all(&orphan_dir).unwrap();

    // 2. Clean cue-mode apply_merge preserves untouched middle chunk (18:01), slices head/tail,
    //    and writes episode_status into episode sidecar JSONs
    apply_merge_with_ops(&align_path, &seg_dir, &replaced_root, &cfg, &|_| 60.0, &fake_encode).unwrap();

    assert!(c1.exists(), "un-aired middle chunk 18:01 must remain untouched in segments/");
    assert!(!c0.exists() && replaced_root.join("ep10/chunk_20261105_180000.mp4").exists());
    assert!(!c2.exists() && replaced_root.join("ep10/chunk_20261105_180200.mp4").exists());

    // Head remainder of c0 (0..22s) should exist with is_episode=false and no episode_status
    let head_json_path = seg_dir.join("chunk_20261105_180000_ep10_head.json");
    assert!(head_json_path.exists());
    let head_meta: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&head_json_path).unwrap()).unwrap();
    assert_eq!(head_meta["is_episode"], false);
    assert!(head_meta.get("episode_status").is_none());

    // Cue-mode sub-slices for Scene 1 + Episode-only Scene 2 should carry episode_status
    let ep1_part1 = seg_dir.join("chunk_20261105_180025_ep10_0101.json");
    let ep1_part2 = seg_dir.join("chunk_20261105_180225_ep10_0102.json");
    let ep2_json = seg_dir.join("chunk_20261105_180300_ep10_02.json");
    for (p, expected_status) in [
        (&ep1_part1, "MATCHED_LIVE"),
        (&ep1_part2, "MATCHED_LIVE"),
        (&ep2_json, "EPISODE_ONLY"),
    ] {
        assert!(p.exists(), "missing {}", p.display());
        let meta: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(p).unwrap()).unwrap();
        assert_eq!(meta["is_episode"], true);
        assert_eq!(meta["episode_status"], expected_status);
    }

    // 3. Full revert restores c0/c2 + sidecars and removes every created _ep10_ file
    revert_merge("ep10", &replaced_root).unwrap();
    assert!(c0.exists() && c0.with_extension("srt").exists() && c0.with_extension("json").exists());
    assert!(c1.exists());
    assert!(c2.exists());
    assert!(!ep1_part1.exists());
    assert!(!ep1_part2.exists());
    assert!(!ep2_json.exists());
    assert!(!head_json_path.exists());
}

#[test]
fn test_24_prod_mute_gaps_full_day_topic_anchor_and_exclusive_cues() {
    let td = TempDir::new().unwrap();
    let root = td.path();
    let seg_dir = root.join("segments");
    let replaced_root = root.join("replaced_by_ep");
    fs::create_dir_all(&seg_dir).unwrap();

    // 1. Build full-day livestream chunks:
    //    - 11:00: Heath/Charity/Tahlia religion continuation (displaced target!)
    //    - 11:01..11:04: unrelated chatter minutes (for realistic IDF)
    //    - 14:00: Malteser meeting (spoken)
    //    - 14:01: [PRODUCTION MUTE] silent housemate chunk
    //    - 14:02: Post-meeting Malteser fallout (spoken)
    let make_chunk = |stamp: &str, cues: &[(f64, f64, &str)]| -> LiveChunkInfo {
        let p = seg_dir.join(format!("chunk_{stamp}.mp4"));
        fs::write(&p, b"orig-live").unwrap();
        write_srt(&p.with_extension("srt"), cues);
        fs::write(p.with_extension("json"), format!(r#"{{"chunk":"chunk_{stamp}.mp4"}}"#)).unwrap();
        let c_dt = episode_align::parse_chunk_dt_safe(&p).unwrap();
        LiveChunkInfo {
            name: p.file_name().unwrap().to_str().unwrap().to_string(),
            path: p,
            start_dt: c_dt,
            end_dt: c_dt + td_secs(60.0),
            duration_sec: 60.0,
        }
    };

    let live_chunks = vec![
        make_chunk(
            "20261105_110000",
            &[
                (5.0, 9.0, "[Heath] Horrible tragedies happen to innocent cancer patients everywhere"),
                (10.0, 15.0, "[Charity] Christian faith teaches that heaven removes all sickness forever"),
                (16.0, 22.0, "[Tahlia] Remembering my Catholic grandma makes me believe in reincarnation"),
            ],
        ),
        make_chunk("20261105_111000", &[(5.0, 10.0, "[Austin] Pass the sunscreen bottles for lawn bowls")]),
        make_chunk("20261105_112000", &[(5.0, 10.0, "[Matty] Making porridge and toast in the kitchen now")]),
        make_chunk("20261105_113000", &[(5.0, 10.0, "[Ebony] Hiding biscuits inside the bottom pillowcase")]),
        make_chunk(
            "20261105_140000",
            &[
                (5.0, 10.0, "[Matty] Did you leave the empty bag in there to start this"),
                (12.0, 17.0, "[Marshy] Well done I thought so I was so pissed off"),
                (20.0, 26.0, "[Matthew] People are drinking and gargling custard out there"),
            ],
        ),
        make_chunk("20261105_140100", &[(0.0, 3.0, "[PRODUCTION MUTE]")]),
        make_chunk(
            "20261105_140200",
            &[
                (5.0, 10.0, "[Heath] He puts the Maltesers in the fridge to bait someone"),
                (12.0, 17.0, "[Heath] And then he wants to make out like he is the hero"),
                (19.0, 24.0, "[Marshy] Yeah but he is a gaslighter playing the game"),
            ],
        ),
    ];

    let mut mute_gaps = episode_align::unseen::collect_mute_gaps(
        &live_chunks,
        &seg_dir.join("mute"),
        None,
        None,
        45.0,
    );
    assert!(
        mute_gaps.iter().any(|g| g.source == "prod_mute"),
        "expected [PRODUCTION MUTE] chunk to register as a prod_mute gap"
    );

    // 2. Episode sidecar:
    //    Scene 1 (14:00 montage + embedded Ryan DR + 14:02 Malteser rant)
    //    Scene 2 (displaced morning Heath/Charity/Tahlia religion scene edited into later act)
    let ep_video = root.join("ep11.mp4");
    fs::write(&ep_video, b"fake-ep11").unwrap();
    let sidecar = EpisodeSidecar {
        schema_version: 1,
        episode_id: "ep11".to_string(),
        video_path: Some(ep_video.display().to_string()),
        duration_sec: 300.0,
        cues: vec![
            ep_cue(0, 10.0, 15.0, "Did you leave the empty bag in there to start this", Some("Matty"), false),
            ep_cue(1, 16.0, 20.0, "Well done I thought so I was so pissed off", Some("Marshy"), false),
            // Embedded Diary Room (unmatched on livestream!)
            ep_cue(2, 22.0, 26.0, "Do you think there is some gaslighting happening here", Some("Big Brother"), true),
            ep_cue(3, 27.0, 34.0, "Absolutely Matthew set up the Malteser packet to attack my character", Some("Ryan"), false),
            ep_cue(4, 35.0, 42.0, "He is trying to paint me as a villain inside the house", Some("Ryan"), false),
            // Later livestream beat pulled into the same montage (must be suppressed!)
            ep_cue(5, 44.0, 49.0, "He puts the Maltesers in the fridge to bait someone", Some("Heath"), false),
            ep_cue(6, 50.0, 55.0, "And then he wants to make out like he is the hero", Some("Heath"), false),
            // Scene 2: Displaced morning religion conversation (edited AFTER 14:00 in the episode)
            ep_cue(7, 120.0, 128.0, "My biggest question about faith is why innocent children suffer cancer", Some("Heath"), false),
            ep_cue(8, 129.0, 137.0, "Growing up Christian I never felt prepared for questions about heaven", Some("Charity"), false),
            ep_cue(9, 138.0, 146.0, "Hiding my sexuality from my Catholic grandma broke my heart completely", Some("Tahlia"), false),
        ],
        scenes: vec![
            EpisodeScene {
                scene_id: 1,
                start_sec: 9.0,
                end_sec: 56.0,
                kind: "HOUSE_SCENE".into(),
                cue_indices: vec![0, 1, 2, 3, 4, 5, 6],
                speech_sec: 42.0,
                speakers: vec!["Big Brother".into(), "Heath".into(), "Marshy".into(), "Matty".into(), "Ryan".into()],
                ..Default::default()
            },
            EpisodeScene {
                scene_id: 2,
                start_sec: 119.0,
                end_sec: 147.0,
                kind: "HOUSE_SCENE".into(),
                cue_indices: vec![7, 8, 9],
                speech_sec: 24.0,
                speakers: vec!["Charity".into(), "Heath".into(), "Tahlia".into()],
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let sidecar_path = root.join("ep11_sidecar.json");
    fs::write(&sidecar_path, serde_json::to_string_pretty(&sidecar).unwrap()).unwrap();

    let cfg = AlignConfig {
        exclusive_cues: true,
        ..Default::default()
    };
    let mut plan = align_episode_to_livestream(&sidecar, &live_chunks, &mut mute_gaps, &cfg);
    plan.sidecar_path = Some(sidecar_path.display().to_string());

    // Scene 1 must extract ONLY the embedded Ryan Diary Room (~21.75..42.3s), dropping both live beats
    assert_eq!(plan.scenes[0].exclusive_spans.len(), 1);
    let dr_span = &plan.scenes[0].exclusive_spans[0];
    assert!(dr_span.ep_start_sec >= 20.0 && dr_span.ep_end_sec <= 44.0);
    assert_eq!(dr_span.kind, "DIARY_ROOM");

    // Scene 2 (displaced religion chat) must anchor back to ~11:00 via full_day_topic_anchor
    assert_eq!(plan.scenes[1].exclusive_spans.len(), 1);
    let rel_span = &plan.scenes[1].exclusive_spans[0];
    assert!(rel_span.placement_reason.starts_with("full_day_topic_anchor"));
    let rel_dt = parse_iso_dt(&rel_span.insert_dt_iso).unwrap();
    assert!(rel_dt >= dt(2026, 11, 5, 10, 58, 0) && rel_dt <= dt(2026, 11, 5, 11, 1, 0));

    // 3. Apply exclusive merge and verify ZERO spoken chunks are touched
    let align_path = root.join("ep11_alignment.json");
    fs::write(&align_path, serde_json::to_string_pretty(&plan).unwrap()).unwrap();
    let fake_encode = |_src: &Path, _s: f64, _d: f64, out: &Path, _codec, _cq| -> bool {
        fs::write(out, b"ep-exclusive-slice").is_ok()
    };
    apply_merge_with_ops(
        &align_path,
        &seg_dir,
        &replaced_root,
        &MergeConfig {
            exclusive_cues: true,
            ..Default::default()
        },
        &|_| 60.0,
        &fake_encode,
    )
    .unwrap();

    // Spoken chunks at 11:00, 14:00, and 14:02 must remain completely untouched
    for spoken in ["chunk_20261105_110000.mp4", "chunk_20261105_140000.mp4", "chunk_20261105_140200.mp4"] {
        assert!(seg_dir.join(spoken).exists(), "spoken chunk {spoken} must never be modified");
    }
    assert!(seg_dir.join(&dr_span.target_chunk_name).exists());
    assert!(seg_dir.join(&rel_span.target_chunk_name).exists());

    // Revert cleanly removes all inserted exclusive spans
    revert_merge("ep11", &replaced_root).unwrap();
    assert!(!seg_dir.join(&dr_span.target_chunk_name).exists());
    assert!(!seg_dir.join(&rel_span.target_chunk_name).exists());
}

#[test]
fn test_25_kept_segments_restore_exact_wall_clock_and_trimmed_mapping() {
    let td = TempDir::new().unwrap();
    let seg_dir = td.path().join("segments");
    let ad_trim_dir = seg_dir.join("ad_trim");
    let trim_dir = seg_dir.join("trim");
    fs::create_dir_all(&ad_trim_dir).unwrap();
    fs::create_dir_all(&trim_dir).unwrap();

    // 1. Muted chunk at 08:22:05 with 18.5s opening ad cut -> kept [18.5, 58.3] (39.8s)
    let c_mute_ad = seg_dir.join("chunk_20261105_082205.mp4");
    let c_mute_next = seg_dir.join("chunk_20261105_082303.mp4");
    fs::write(&c_mute_ad, b"trimmed-mute").unwrap();
    fs::write(&c_mute_next, b"full-mute").unwrap();
    write_srt(&c_mute_ad.with_extension("srt"), &[(0.0, 3.0, "[PRODUCTION MUTE]")]);
    write_srt(&c_mute_next.with_extension("srt"), &[(0.0, 3.0, "[PRODUCTION MUTE]")]);
    fs::write(
        ad_trim_dir.join("chunk_20261105_082205.json"),
        r#"{"chunk":"chunk_20261105_082205.mp4","kept_segments":[[18.5, 58.3]]}"#,
    )
    .unwrap();

    // 2. Spoken chunk at 08:52:05 with middle cut [15.0, 30.0] -> kept [0, 15] + [30, 58.3] (43.3s)
    let c_spoken = seg_dir.join("chunk_20261105_085205.mp4");
    fs::write(&c_spoken, b"trimmed-spoken").unwrap();
    write_srt(
        &c_spoken.with_extension("srt"),
        &[
            (5.0, 10.0, "[Heath] Before the middle ad break"),
            (18.0, 22.0, "[Ryan] After the middle ad break"),
        ],
    );
    fs::write(
        trim_dir.join("chunk_20261105_085205.json"),
        r#"{"chunk":"chunk_20261105_085205.mp4","kept_segments":[[0.0, 15.0], [30.0, 58.3]]}"#,
    )
    .unwrap();

    let live_chunks = episode_align::unseen::collect_livestream_chunks_with_probe(
        &seg_dir,
        None,
        None,
        None,
        false,
        &|p| {
            let n = p.file_name().unwrap().to_str().unwrap();
            if n.contains("082205") {
                39.8
            } else if n.contains("085205") {
                43.3
            } else {
                58.0
            }
        },
    );

    // 08:22:05 (kept 18.5..58.3 -> 08:22:23.5..08:23:03.3) must merge cleanly with 08:23:03
    let gaps = episode_align::unseen::collect_mute_gaps(
        &live_chunks,
        &seg_dir.join("mute"),
        None,
        None,
        45.0,
    );
    let prod_gaps: Vec<_> = gaps.iter().filter(|g| g.source == "prod_mute").collect();
    assert_eq!(prod_gaps.len(), 1);
    assert_eq!(prod_gaps[0].start_dt, dt(2026, 11, 5, 8, 22, 23) + td_secs(0.5));
    assert_eq!(prod_gaps[0].end_dt, dt(2026, 11, 5, 8, 24, 1));

    // Spoken cues at trimmed 5..10s and 18..22s must map to original 5..10s and 33..37s
    let cues = episode_align::align::load_livestream_cues(&live_chunks);
    let spoken_cues: Vec<_> = cues
        .iter()
        .filter(|c| c.chunk_name == "chunk_20261105_085205.mp4")
        .collect();
    assert_eq!(spoken_cues.len(), 2);
    assert_eq!(spoken_cues[0].wall_dt, dt(2026, 11, 5, 8, 52, 10));
    assert_eq!(spoken_cues[1].wall_dt, dt(2026, 11, 5, 8, 52, 38));
    assert_eq!(spoken_cues[1].end_dt, dt(2026, 11, 5, 8, 52, 42));

    // Inverse mapping across the middle cut: [08:52:15, 08:52:40] = orig [10, 35] -> trimmed [10, 20]
    let kept = episode_align::load_chunk_kept_segments(&c_spoken);
    let spans_across = episode_align::wall_span_to_trimmed_spans(
        dt(2026, 11, 5, 8, 52, 15),
        dt(2026, 11, 5, 8, 52, 40),
        dt(2026, 11, 5, 8, 52, 5),
        43.3,
        &kept,
    );
    assert_eq!(spans_across, vec![(10.0, 20.0)]);

    // Starting inside the middle cut: [08:52:20, 08:52:45] = orig [15, 40] -> trimmed [15, 25]
    let spans_after = episode_align::wall_span_to_trimmed_spans(
        dt(2026, 11, 5, 8, 52, 20),
        dt(2026, 11, 5, 8, 52, 45),
        dt(2026, 11, 5, 8, 52, 5),
        43.3,
        &kept,
    );
    assert_eq!(spans_after, vec![(15.0, 25.0)]);
}

#[test]
fn test_26_boilerplate_anchor_its_big_brother() {
    assert!(is_boilerplate_anchor("it's big brother"));
    assert!(is_boilerplate_anchor("It's Big Brother"));
    assert!(is_boilerplate_anchor("its big brother"));
    assert!(!is_boilerplate_anchor("it's big brother asking about the groceries"));
}

#[test]
fn test_27_redbee_narrator_continuation_propagation() {
    let tmp = TempDir::new().unwrap();
    let srt = write_srt(
        &tmp.path().join("ep11_narr.srt"),
        &[
            (10.0, 12.0, "NARRATOR: Earlier today in the kitchen"),
            // gap 0.5s <= 1.5s, each continuation prefix
            (12.5, 14.0, "..the housemates argued."),
            (14.4, 16.0, "and nobody backed down."),
            (16.5, 18.0, "However, things soon calmed down."),
            (18.5, 20.0, "In the backyard later"),
            (20.5, 22.0, "That changed everything."),
            (22.5, 24.0, "With dinner on the line."),
            // negative: gap 1.6s > 1.5s breaks propagation
            (25.6, 27.5, "however, this cue follows a long pause."),
            // negative: explicit speaker label must not inherit narrator
            (28.0, 30.0, "NARRATOR: Back to the lounge"),
            (30.4, 32.0, "EBONY: ..still speaking here."),
        ],
    );
    let cues = parse_redbee_srt(&srt).unwrap();
    assert_eq!(cues.len(), 10);
    for idx in 0..=6 {
        assert!(cues[idx].is_narrator, "expected cue {idx} ({:?}) to be narrator", cues[idx].text);
    }
    assert!(!cues[7].is_narrator, "gap > 1.5s must not propagate is_narrator");
    assert!(cues[8].is_narrator);
    assert!(!cues[9].is_narrator, "explicit redbee_speaker must not inherit is_narrator");
}

#[test]
fn test_28_weak_three_cue_wide_gap_rejection_vs_high_conf_keep() {
    let base = dt(2026, 11, 5, 14, 0, 0);
    let live = make_live_cues(
        base,
        &[
            (0.0, 5.0, "we should hide the golden teapot behind the toaster", Some("Anita")),
            (325.0, 330.0, "nobody ever checks the rusty laundry basket outside", Some("Anita")),
            (332.0, 337.0, "if the timer buzzes we sprint straight inside", Some("Anita")),
        ],
    );
    let cfg = AlignConfig {
        min_cue_score: 72.0,
        min_match_cues: 3,
        ..Default::default()
    };

    let scene = EpisodeScene {
        scene_id: 1,
        start_sec: 100.0,
        end_sec: 130.0,
        kind: "HOUSE_SCENE".to_string(),
        cue_indices: vec![0, 1, 2],
        speech_sec: 15.0,
        speakers: vec!["Anita".to_string()],
        ..Default::default()
    };

    let strong_cues = vec![
        ep_cue(0, 100.0, 105.0, "we should hide the golden teapot behind the toaster", Some("Anita"), false),
        ep_cue(1, 110.0, 115.0, "nobody ever checks the rusty laundry basket outside", Some("Anita"), false),
        ep_cue(2, 120.0, 125.0, "if the timer buzzes we sprint straight inside", Some("Anita"), false),
    ];
    let strong_map: HashMap<usize, &EpisodeCue> = strong_cues.iter().map(|c| (c.idx, c)).collect();
    let strong_idx = LiveIndex::build(live.clone(), Some(&strong_map));
    assert!(
        match_scene_to_livestream(&scene, &strong_map, &strong_idx, &cfg).is_some(),
        "high-confidence (>=90%) 3-cue wide-gap match should survive"
    );

    let weak_cues = vec![
        ep_cue(0, 100.0, 105.0, "we should hide the golden teapot behind the toaster", Some("Anita"), false),
        ep_cue(1, 110.0, 115.0, "nobody checked that rusty laundry basket today mate", Some("Anita"), false),
        ep_cue(2, 120.0, 125.0, "when that timer rings we walk back inside", Some("Anita"), false),
    ];
    let weak_map: HashMap<usize, &EpisodeCue> = weak_cues.iter().map(|c| (c.idx, c)).collect();
    let weak_idx = LiveIndex::build(live, Some(&weak_map));
    assert!(
        match_scene_to_livestream(&scene, &weak_map, &weak_idx, &cfg).is_none(),
        "<=3-cue match with max_internal_gap > 300s and avg score < 90 must be rejected"
    );
}

#[test]
fn test_29_exclusive_cues_ep_only_trim_edges() {
    let td = TempDir::new().unwrap();
    let seg_dir = td.path().join("segments");
    fs::create_dir_all(&seg_dir).unwrap();

    let base = dt(2026, 11, 5, 16, 0, 0);
    let chunk_path = seg_dir.join("chunk_20261105_160000.mp4");
    fs::write(&chunk_path, b"orig-live").unwrap();
    write_srt(
        &chunk_path.with_extension("srt"),
        &[(5.0, 10.0, "[Matty] Unrelated kitchen chatter about boiling pasta water")],
    );
    let live_chunks = vec![LiveChunkInfo {
        name: "chunk_20261105_160000.mp4".to_string(),
        path: chunk_path,
        start_dt: base,
        end_dt: base + td_secs(60.0),
        duration_sec: 60.0,
    }];
    let mut mute_gaps = vec![MuteGap {
        start_dt: base + td_secs(65.0),
        end_dt: base + td_secs(160.0),
        duration_sec: 95.0,
        source: "prod_mute".to_string(),
        claimed: false,
        cursor_dt: None,
    }];

    let mut ep_cues = vec![
        ep_cue(0, 10.0, 13.0, "Meanwhile inside the Diary Room", None, false),
        ep_cue(1, 13.5, 15.0, "It's Big Brother", None, true),
        ep_cue(
            2,
            15.5,
            22.0,
            "I honestly felt relieved after hiding the secret envelope behind the couch.",
            Some("Heath"),
            false,
        ),
        ep_cue(3, 22.5, 25.0, "Well done, housemates", None, true),
    ];
    ep_cues[0].is_narrator = true;

    let sidecar = EpisodeSidecar {
        schema_version: 1,
        episode_id: "ep11".to_string(),
        duration_sec: 120.0,
        cues: ep_cues,
        scenes: vec![EpisodeScene {
            scene_id: 1,
            start_sec: 10.0,
            end_sec: 25.0,
            kind: "DIARY_ROOM".to_string(),
            cue_indices: vec![0, 1, 2, 3],
            speech_sec: 15.0,
            speakers: vec!["Heath".to_string()],
            ..Default::default()
        }],
        ..Default::default()
    };
    let cfg = AlignConfig {
        exclusive_cues: true,
        exclusive_match_score: 76.0,
        min_exclusive_sec: 5.0,
        ..Default::default()
    };

    let plan = align_episode_to_livestream(&sidecar, &live_chunks, &mut mute_gaps, &cfg);
    assert_eq!(plan.scenes.len(), 1);
    assert_eq!(plan.scenes[0].status, "EPISODE_ONLY");
    assert_eq!(
        plan.scenes[0].exclusive_spans.len(),
        1,
        "EPISODE_ONLY fast-path must emit exactly 1 trimmed span"
    );
    let span = &plan.scenes[0].exclusive_spans[0];
    assert!(
        span.ep_start_sec > 13.0,
        "leading narrator + 'It's Big Brother' PA must be trimmed (got {})",
        span.ep_start_sec
    );
    assert!(
        span.ep_end_sec < 22.5,
        "trailing 'Well done, housemates' PA must be trimmed (got {})",
        span.ep_end_sec
    );
}