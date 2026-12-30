use std::collections::HashSet;
use std::f32::consts::PI;
use std::fs;
use std::sync::Arc;

use anyhow::Result;
use serde_json::json;
use speaker_id::embedder::VoiceEmbedder;
use speaker_id::fbank::{NUM_MEL_BINS, SAMPLE_RATE, compute_kaldi_fbank};
use speaker_id::intervals::{
    CutActorConfig, IntervalCue, KeepActorConfig, find_cut_actor_intervals,
    find_keep_actor_cut_intervals,
};
use speaker_id::npy::{atomic_write_npy_f32_1d, atomic_write_wav_16k, read_npy_f32_1d};
use speaker_id::{
    EnrollRequest, IdentifyOptions, SpeakerIdentifier, TranscriptCue, l2_normalize,
};
use tempfile::TempDir;

/// Deterministic mock embedder: maps low-frequency spectral tilt -> Alice (axis 0),
/// high-frequency spectral tilt -> Bob (axis 1), and blended spectrum -> mixed vector.
struct MockFreqEmbedder;

impl VoiceEmbedder for MockFreqEmbedder {
    fn embed_fbank(&self, num_frames: usize, fbank: Vec<f32>) -> Result<Vec<f32>> {
        // Symmetric 3-bin windows centered on 500 Hz (bins 14..17) vs 3000 Hz (bins 51..54)
        let mut low_var = 0.0_f64;
        let mut high_var = 0.0_f64;
        for f in 0..num_frames {
            let row = &fbank[f * NUM_MEL_BINS..(f + 1) * NUM_MEL_BINS];
            for &v in &row[14..17] {
                low_var += (v as f64).abs();
            }
            for &v in &row[51..54] {
                high_var += (v as f64).abs();
            }
        }
        let mut emb = vec![0.0_f32; 64];
        emb[0] = low_var as f32;
        emb[1] = high_var as f32;
        Ok(l2_normalize(&emb))
    }

    fn model_name(&self) -> &str {
        "english"
    }
}

fn sine_wave(target_hz: f32, dur_sec: f64, amp: f32) -> Vec<f32> {
    let n = (dur_sec * SAMPLE_RATE as f64).round() as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            // Exact-cycle steady carriers at 500 Hz & 3000 Hz swamp sidelobes so CMN stays ~0 in the inactive band
            let floor = 0.03 * (2.0 * PI * 500.0 * t).sin() + 0.03 * (2.0 * PI * 3000.0 * t).sin();
            // 5 Hz square-wave pulse on only the active speaker's frequency
            let pulse = if (2.0 * PI * 5.0 * t).sin() >= 0.0 { 1.0 } else { 0.0 };
            floor + amp * pulse * (2.0 * PI * target_hz * t).sin()
        })
        .collect()
}
fn write_voiceprint(root: &std::path::Path, actor: &str, slug: &str, axis: usize) {
    let dir = root.join(slug);
    fs::create_dir_all(dir.join("samples")).unwrap();
    let mut vec = vec![0.0_f32; 64];
    vec[axis] = 1.0;
    atomic_write_npy_f32_1d(&dir.join("voiceprint.npy"), &vec).unwrap();
    let meta = json!({
        "schemaVersion": 1,
        "actor": actor,
        "actorSlug": slug,
        "model": "english",
        "sampleCount": 3,
        "speechSecUsed": 9.0,
        "consistencyScore": 0.95,
        "centroid": vec,
    });
    fs::write(dir.join("actor.json"), meta.to_string()).unwrap();
}

#[test]
fn test_01_fbank_and_npy_wav_roundtrip() {
    let tone = sine_wave(440.0, 1.0, 0.25);
    let (frames, feats) = compute_kaldi_fbank(&tone, true);
    assert_eq!(frames, 98); // 1 + (16000 - 400) / 160
    assert_eq!(feats.len(), frames * NUM_MEL_BINS);
    assert!(feats.iter().all(|v| v.is_finite()));

    let td = TempDir::new().unwrap();
    let npy_path = td.path().join("voiceprint.npy");
    let orig: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();
    atomic_write_npy_f32_1d(&npy_path, &orig).unwrap();
    let loaded = read_npy_f32_1d(&npy_path).unwrap();
    assert_eq!(orig, loaded);

    let wav_path = td.path().join("sample.wav");
    let sha = atomic_write_wav_16k(&wav_path, &tone, SAMPLE_RATE as u32).unwrap();
    assert_eq!(sha.len(), 64);
    assert_eq!(fs::metadata(&wav_path).unwrap().len(), 44 + (tone.len() * 2) as u64);
}

#[test]
fn test_02_identify_cues_global_split_and_micro_rescue() {
    let td = TempDir::new().unwrap();
    let vp_dir = td.path().join("voice");
    write_voiceprint(&vp_dir, "Alice", "alice", 0);
    write_voiceprint(&vp_dir, "Bob", "bob", 1);

    // 8 seconds of audio:
    // 0.0-2.0s: Alice (300 Hz)
    // 2.0-3.2s: Alice (300 Hz) + 3.2-4.4s: Bob (2800 Hz) -> merged cue 2.0-4.4s should SPLIT!
    // 4.5-4.8s: Alice tiny backchannel "Yeah." (0.3s) -> Pass 3 micro rescue
    // 5.0-6.5s: Bob (2800 Hz)
    let mut audio: Vec<f32> = (0..SAMPLE_RATE * 7)
     .map(|i| {
         let t = i as f32 / SAMPLE_RATE as f32;
         0.01 * (2.0 * PI * 500.0 * t).sin() + 0.01 * (2.0 * PI * 3000.0 * t).sin()
     })
     .collect();
    let put = |buf: &mut [f32], s: f64, e: f64, freq: f32| {
        let i0 = (s * SAMPLE_RATE as f64) as usize;
        let wave = sine_wave(freq, e - s, 0.2);
        let len = wave.len().min(buf.len() - i0);
        buf[i0..i0 + len].copy_from_slice(&wave[..len]);
    };
	put(&mut audio, 0.0, 2.0, 500.0);
    put(&mut audio, 2.0, 3.2, 500.0);
    put(&mut audio, 3.2, 4.4, 3000.0);
    put(&mut audio, 4.5, 4.8, 500.0);
    put(&mut audio, 5.0, 6.5, 3000.0);

    let mut merged_cue = TranscriptCue::new(2.0, 4.4, "Alice talks first. Bob replies right after.");
    merged_cue.time = Some("12:00:02".to_string());
    merged_cue.words = Some(vec![
        (2.0, 2.4, "Alice ".to_string()),
        (2.4, 2.8, "talks ".to_string()),
        (2.8, 3.18, "first. ".to_string()),
        (3.22, 3.6, "Bob ".to_string()),
        (3.6, 4.0, "replies ".to_string()),
        (4.0, 4.4, "after.".to_string()),
    ]);

    let cues = vec![
        TranscriptCue::new(0.0, 2.0, "Hello everyone."),
        merged_cue,
        TranscriptCue::new(4.5, 4.8, "Yeah."),
        TranscriptCue::new(5.0, 6.5, "Sounds good to me."),
    ];

    let sid = SpeakerIdentifier::with_embedder(vp_dir, Arc::new(MockFreqEmbedder));
    let out = sid.identify_cues(&audio, cues, &IdentifyOptions::default());

    // 4 input cues -> 5 output cues because the merged cue split into Alice + Bob!
    assert_eq!(out.cues.len(), 5);
    assert_eq!(out.cues[0].speaker.as_deref(), Some("Alice"));
    assert_eq!(out.cues[0].speaker_source.as_deref(), Some("global"));

    assert_eq!(out.cues[1].speaker.as_deref(), Some("Alice"));
    assert_eq!(out.cues[1].speaker_source.as_deref(), Some("split"));
    assert_eq!(out.cues[2].speaker.as_deref(), Some("Bob"));
    assert_eq!(out.cues[2].speaker_source.as_deref(), Some("split"));

    assert_eq!(out.cues[3].speaker.as_deref(), Some("Alice"));
    assert_eq!(out.cues[3].speaker_source.as_deref(), Some("micro"));

    assert_eq!(out.cues[4].speaker.as_deref(), Some("Bob"));
    assert_eq!(out.cues[4].speaker_source.as_deref(), Some("global"));
}

#[test]
fn test_03_enroll_and_rebuild_manifest() {
    let td = TempDir::new().unwrap();
    let vp_dir = td.path().join("voice");
    let sid = SpeakerIdentifier::with_embedder(vp_dir.clone(), Arc::new(MockFreqEmbedder));

    let audio = sine_wave(300.0, 4.0, 0.25);
    let m = sid
        .enroll_from_pcm(&EnrollRequest {
            actor: "Ryan",
            audio_16k: &audio,
            start_sec: 0.5,
            end_sec: 3.5,
            chunk_name: "chunk_20261105_120000.mp4",
            text: "G'day everyone",
            series_title: "BBAU Livestream",
            reassigned_from: None,
        })
        .unwrap();

    assert_eq!(m["actor"], "Ryan");
    assert_eq!(m["actorSlug"], "ryan");
    assert_eq!(m["sampleCount"], 1);
    assert!(vp_dir.join("ryan").join("voiceprint.npy").is_file());

    let profiles = sid.load_profiles();
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles["ryan"].actor, "Ryan");
    assert_eq!(profiles["ryan"].centroid.len(), 64);
}

#[test]
fn test_04_cut_and_keep_actor_intervals() {
    let cues = vec![
        IntervalCue { start: 2.0, end: 5.0, text: "Target line 1".into(), speaker_slug: Some("kyrah".into()) },
        IntervalCue { start: 6.0, end: 7.0, text: "Hmm".into(), speaker_slug: None },
        IntervalCue { start: 7.5, end: 11.0, text: "Target line 2".into(), speaker_slug: Some("kyrah".into()) },
        IntervalCue { start: 25.0, end: 30.0, text: "Other speaker".into(), speaker_slug: Some("ryan".into()) },
    ];
    let target: HashSet<String> = ["kyrah".to_string()].into_iter().collect();

    // Cut-actor merges 2..5 and 7.5..11 across the 1.0s unassigned cue, padded away from 25..30
    let (cuts, cut_idxs) = find_cut_actor_intervals(&cues, &target, &CutActorConfig::default());
    assert_eq!(cut_idxs.len(), 2);
    assert_eq!(cuts.len(), 1);
    assert!((cuts[0].0 - 1.75).abs() < 0.01);
    assert!((cuts[0].1 - 11.35).abs() < 0.01);

    // Keep-actor (conversation mode) keeps ~0..13.5 and cuts 13.5..60
    let (keep_cuts, keep_idxs) =
        find_keep_actor_cut_intervals(&cues, &target, &KeepActorConfig::default());
    assert_eq!(keep_idxs.len(), 2);
    assert_eq!(keep_cuts.len(), 1);
    assert!((keep_cuts[0].0 - 13.5).abs() < 0.01);
    assert!((keep_cuts[0].1 - 60.0).abs() < 0.01);
}