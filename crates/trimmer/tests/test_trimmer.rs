use std::path::Path;

use chrono::NaiveDate;
use speaker_id::TranscriptCue;
use trimmer::ads::{find_ad_intervals, is_ad_transcript};
use trimmer::audio::{
    AudioMetrics, compute_kept_segments, is_dead_or_hallucinated_chunk, should_trim_mute_intervals,
    shrink_mute_cuts_for_reactions,
};
use trimmer::transcribe::{RawSegment, WordStamp, extract_tight_cues};
use trimmer::{parse_catchup_15m_start_dt, remap_transcripts_to_kept_segments};

#[test]
fn test_01_ad_detection_leadin_and_trailing_stub_absorption() {
    let cues = vec![
        TranscriptCue::new(2.0, 5.0, "Normal housemate chat."),
        TranscriptCue::new(10.0, 12.0, "This is Big Brother."),
        TranscriptCue::new(12.5, 16.0, "Big Brother is on Sunday, Monday, Tuesday."),
        TranscriptCue::new(16.2, 16.8, "Hair."),
        TranscriptCue::new(25.0, 29.0, "Back in the living room."),
    ];

    let (intervals, idx_set) = find_ad_intervals(&cues, 60.0);
    // Lead-in (1), promo (2), and trailing 1-word SFX stub (3) all absorbed; normal lines (0, 4) spared
    assert!(idx_set.contains(&1));
    assert!(idx_set.contains(&2));
    assert!(idx_set.contains(&3));
    assert!(!idx_set.contains(&0));
    assert!(!idx_set.contains(&4));
    assert_eq!(intervals.len(), 1);
    assert!(!is_ad_transcript(&cues, Some(&idx_set), 4));
}

#[test]
fn test_02_silence_rules_reaction_shrink_and_dead_guard() {
    let silences = vec![(10.0, 26.0, 16.0)];
    let (should_trim, reason) = should_trim_mute_intervals(&silences);
    assert!(should_trim);
    assert!(reason.contains("Rule A"));

    let shrunk = shrink_mute_cuts_for_reactions(&silences, 60.0, 3.0, 0.5, false);
    assert_eq!(shrunk, vec![(13.0, 25.5, 12.5)]);

    let kept = compute_kept_segments(&shrunk, 60.0);
    assert_eq!(kept, vec![(0.0, 13.0), (25.5, 60.0)]);

    let dead_metrics = AudioMetrics {
        silences: vec![(0.0, 55.0, 55.0)],
        all_silences: vec![(0.0, 55.0, 55.0)],
        rms_p90_db: -55.0,
        active_sec: 0,
        rms_windows: 60,
        rms_sec_db: vec![-60.0; 60],
        audio_16k: None,
    };
    let sparse_cue = vec![TranscriptCue::new(5.0, 7.0, "Thank you.")];
    let (is_dead, _) = is_dead_or_hallucinated_chunk(&sparse_cue, &dead_metrics);
    assert!(is_dead);
}

#[test]
fn test_03_remap_transcripts_tight_cues_and_catchup_name_parser() {
    let start_dt = NaiveDate::from_ymd_opt(2026, 11, 5)
        .unwrap()
        .and_hms_opt(12, 0, 0)
        .unwrap();
    let cues = vec![
        TranscriptCue::new(2.0, 5.0, "First line."),
        TranscriptCue::new(15.0, 18.0, "Cut out line."),
        TranscriptCue::new(32.0, 36.0, "Surviving line."),
    ];
    let kept = vec![(0.0, 10.0), (30.0, 60.0)];
    let (remapped, srt) = remap_transcripts_to_kept_segments(&cues, &kept, start_dt, 60.0);
    assert_eq!(remapped.len(), 2);
    assert_eq!(srt.len(), 2);
    // Second surviving line shifted from 32..36 (offset 30 -> 10) into ~11.7..16.3
    assert!(remapped[1].start >= 11.5 && remapped[1].start <= 12.1);

    let segs = vec![RawSegment {
        start: 0.0,
        end: 3.0,
        text: "Hello. How are you?".into(),
        words: vec![
            WordStamp { start: 0.0, end: 0.5, word: "Hello.".into() },
            WordStamp { start: 0.9, end: 1.2, word: " How".into() },
            WordStamp { start: 1.2, end: 1.5, word: " are".into() },
            WordStamp { start: 1.5, end: 1.9, word: " you?".into() },
        ],
    }];
    let tight = extract_tight_cues(&segs, None);
    assert_eq!(tight.len(), 2);
    assert_eq!(tight[0].text, "Hello.");
    assert_eq!(tight[1].text, "How are you?");

    let (dt, seq) =
        parse_catchup_15m_start_dt(Path::new("13 Nov 2026 - 001 - 12.00 am.mp4")).unwrap();
    assert_eq!(seq, 1);
    assert_eq!(dt.format("%Y%m%d_%H%M%S").to_string(), "20261113_000000");
}