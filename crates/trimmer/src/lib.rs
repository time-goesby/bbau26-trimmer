pub mod ads;
pub mod audio;
pub mod filler;
pub mod transcribe;
pub mod vad;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, bail};
use chrono::{Duration, Local, NaiveDateTime};
use media_core::encode::{
    EncodeOptions, burn_chunk, concat_files_copy, encode_and_concat_hybrid,
    encode_and_concat_slices, run_managed_command,
};
use media_core::probe::{
    batch_specs_copy_compatible, probe_audio_sample_rate, probe_keyframe_deltas_cached,
    probe_media_duration_cached, probe_stream_signature_cached,
};
use media_core::srt::{build_concat_srt, build_ffmeta_chapters, format_srt_time};
use media_core::{
    MAX_COPY_KEYFRAME_DELTA_SEC, MediaSlice, RuntimeDirs, chunk_name_regex, parse_chunk_start_dt,
    resolve_ffmpeg_ingest_bin,
};
use overlap_detector::{OverlapConfig, OverlapModel, Span, detect_overlaps};
use regex::Regex;
use serde::Serialize;
use serde_json::{Value, json};
use speaker_id::intervals::{
    CutActorConfig, KeepActorConfig, find_cut_actor_intervals, find_keep_actor_cut_intervals,
};
use speaker_id::npy::atomic_write_text;
use speaker_id::{
    IdentifyOptions, SpeakerIdentifier, TranscriptCue, format_speaker_srt_text, slugify_actor,
};

use crate::ads::{
    AD_LEAD_PAD_SECONDS, AD_PAD_SECONDS, AD_TAIL_PAD_SECONDS,
    UNTRANSCRIBED_AD_ACTIVE_DB, UNTRANSCRIBED_AD_FALLBACK_LEAD_SEC,
    UNTRANSCRIBED_AD_MIN_ACTIVE_SEC, UNTRANSCRIBED_AD_MIN_GAP_SECONDS,
    expand_ad_intervals_over_black_frames, find_ad_intervals, find_black_slate_in_span,
    is_ad_transcript,
};
use crate::audio::{
    AudioMetrics, KEEP_SPEECH_PAD_SECONDS, MIN_KEPT_AUDIO_SECONDS, MIN_REMAPPED_CUE_SECONDS,
    MUTE_MULTI_MIN_GAP_SECONDS, MUTE_ONSET_KEEP_SECONDS, MUTE_RESUME_KEEP_SECONDS,
    NO_MUTE_MIN_SILENCE_SECONDS, SILENCE_NOISE_DB, analyze_chunk_audio, compute_kept_segments,
    is_dead_or_hallucinated_chunk, should_trim_mute_intervals, shrink_mute_cuts_for_reactions,
};
use crate::filler::{
    FILLER_CAM_P60_THRESHOLD, MIN_KEPT_MUTED_HOUSE_SECONDS, detect_filler_cam_intervals,
    filter_filler_cuts_for_silences,
};
use crate::transcribe::{
    TranscribeOptions, Transcriber, build_whisper_initial_prompt, extract_tight_cues,
};

const AD_GAP_PROMPT: &str = "Big Brother is on Sunday, Monday, Tuesday, Wednesday, Thursday, \
and even Friday. Watch it livestream 24/7 on 10. Ooh juicy. I'm always watching.";

pub fn swear_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(fuck\w*|shit\w*|bullshit|asshole|arse\w*|bloody|cunt\w*|bitch\w*|bastard\w*|dick\w*|piss\w*|prick\w*|wank\w*)\b").unwrap()
    })
}

pub fn drama_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(shut up|idiot|fight|argu\w*|scream\w*|crying|nominat\w*|evict\w*|backstab\w*|liar|fake|alliance|betray\w*)\b").unwrap()
    })
}

pub fn episode_scene_chunk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)_ep\d+(?:_(?:\d+|head|tail|keep\d+))?\.mp4$").unwrap()
    })
}

fn catchup_15m_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\s*-\s*(\d+)\s*-\s*(\d{1,2}[.:]\d{2}\s*(?:am|pm))$").unwrap()
    })
}

fn mute_dur_text_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([0-9]+(?:\.[0-9]+)?)s\s+silence").unwrap())
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn merge_intervals(mut spans: Vec<(f64, f64, f64)>) -> Vec<(f64, f64, f64)> {
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64, f64)> = Vec::new();
    for (s, e, _) in spans {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            let ne = last.1.max(e);
            *last = (round3(last.0), round3(ne), round3(ne - last.0));
        } else if e > s {
            merged.push((round3(s), round3(e), round3(e - s)));
        }
    }
    merged
}

fn format_raw_srt(items: &[TranscriptCue]) -> Vec<String> {
    items
        .iter()
        .enumerate()
        .map(|(i, c)| {
            format!(
                "{}\n{} --> {}\n{}\n",
                i + 1,
                format_srt_time(c.start),
                format_srt_time(c.end),
                format_speaker_srt_text(c)
            )
        })
        .collect()
}

fn make_prod_mute_placeholder(
    chunk_name: &str,
    chunk_start_dt: NaiveDateTime,
    clip_dur: f64,
) -> (Vec<TranscriptCue>, Vec<String>) {
    let end_s = round2(clip_dur.clamp(1.0, 3.0));
    let text = "[PRODUCTION MUTE]".to_string();
    let mut extra = BTreeMap::new();
    extra.insert("chunk".into(), Value::String(chunk_name.to_string()));
    extra.insert("type".into(), Value::String("transcript".into()));
    let cue = TranscriptCue {
        time: Some(chunk_start_dt.format("%H:%M:%S").to_string()),
        start: 0.0,
        end: end_s,
        text: text.clone(),
        speaker: None,
        speaker_slug: None,
        speaker_sim: None,
        speaker_source: None,
        extra,
        words: None,
        emb: None,
    };
    let srt_line = format!(
        "1\n{} --> {}\n{text}\n",
        format_srt_time(0.0),
        format_srt_time(end_s)
    );
    (vec![cue], vec![srt_line])
}

/// Parses `'13 Nov 2026 - 001 - 12.00 am.mp4'` -> `(NaiveDateTime(2026-11-13 00:00:00), 1)`.
pub fn parse_catchup_15m_start_dt(mp4_path: &Path) -> Option<(NaiveDateTime, u32)> {
    let stem = mp4_path.file_stem()?.to_str()?.trim();
    let caps = catchup_15m_re().captures(stem)?;
    let date_part = caps[1].split_whitespace().collect::<Vec<_>>().join(" ");
    let seq: u32 = caps[2].parse().ok()?;
    let time_raw = caps[3].trim().replace('.', ":");
    let time_upper = time_raw.to_uppercase();
    let time_norm = if time_upper.ends_with(" AM") || time_upper.ends_with(" PM") {
        time_upper
    } else if let Some(prefix) = time_upper.strip_suffix("AM") {
        format!("{} AM", prefix.trim())
    } else if let Some(prefix) = time_upper.strip_suffix("PM") {
        format!("{} PM", prefix.trim())
    } else {
        time_upper
    };
    let combined = format!("{date_part} {time_norm}");
    let dt = NaiveDateTime::parse_from_str(&combined, "%d %b %Y %I:%M %p").ok()?;
    Some((dt, seq))
}

/// Losslessly splits a 15-min catchup MP4 into ~60s faststart `chunk_YYYYMMDD_HHMMSS.mp4` files.
pub fn split_15m_to_chunks(
    src_mp4: &Path,
    start_dt: NaiveDateTime,
    dirs: &RuntimeDirs,
) -> Result<(usize, usize)> {
    let stage_dir = dirs.chunk_dir.join(".backlog_stage");
    fs::create_dir_all(&stage_dir)?;
    if let Ok(rd) = fs::read_dir(&stage_dir) {
        for ent in rd.flatten() {
            let _ = fs::remove_file(ent.path());
        }
    }

    let stage_pattern = stage_dir.join("part_%06d.mp4");
    let args = vec![
        "-y".into(),
        "-nostdin".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        src_mp4.to_string_lossy().into_owned(),
        "-map".into(),
        "0:v:0".into(),
        "-map".into(),
        "0:a:0?".into(),
        "-c".into(),
        "copy".into(),
        "-avoid_negative_ts".into(),
        "make_zero".into(),
        "-f".into(),
        "segment".into(),
        "-segment_time".into(),
        "60".into(),
        "-segment_format".into(),
        "mp4".into(),
        "-segment_format_options".into(),
        "movflags=+faststart".into(),
        "-reset_timestamps".into(),
        "1".into(),
        stage_pattern.to_string_lossy().into_owned(),
    ];
    let (rc, err_msg) =
        run_managed_command(&resolve_ffmpeg_ingest_bin(), &args, 180, false, "Backlog Split");
    if rc != 0 {
        bail!("Failed splitting {}: {err_msg}", src_mp4.display());
    }

    let existing_dirs = [
        &dirs.chunk_dir,
        &dirs.trim_dir,
        &dirs.mute_dir,
        &dirs.ad_trim_dir,
        &dirs.actor_trim_dir,
        &dirs.corrupt_dir,
    ];
    let mut parts: Vec<PathBuf> = fs::read_dir(&stage_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")))
        .collect();
    parts.sort();

    let mut cursor_dt = start_dt;
    let mut promoted = 0usize;
    let mut skipped = 0usize;

    for part in parts {
        if !fs::metadata(&part).is_ok_and(|m| m.len() > 0) {
            let _ = fs::remove_file(&part);
            continue;
        }
        let dur = probe_media_duration_cached(&part, 0.0);
        if dur < 0.5 {
            let _ = fs::remove_file(&part);
            continue;
        }
        let dest_name = format!("chunk_{}.mp4", cursor_dt.format("%Y%m%d_%H%M%S"));
        if existing_dirs.iter().any(|d| d.join(&dest_name).exists()) {
            let _ = fs::remove_file(&part);
            cursor_dt += Duration::microseconds((dur * 1_000_000.0).round() as i64);
            skipped += 1;
            continue;
        }
        fs::rename(&part, dirs.chunk_dir.join(&dest_name))?;
        cursor_dt += Duration::microseconds((dur * 1_000_000.0).round() as i64);
        promoted += 1;
    }

    Ok((promoted, skipped))
}

/// Shifts transcript cues onto the concatenated `kept_segments` timeline with clamped edge padding.
pub fn remap_transcripts_to_kept_segments(
    transcripts: &[TranscriptCue],
    kept_segments: &[(f64, f64)],
    chunk_start_dt: NaiveDateTime,
    total_dur: f64,
) -> (Vec<TranscriptCue>, Vec<String>) {
    let mut mapped_spans = Vec::new();
    let mut out_cursor = 0.0_f64;
    for &(k_start, k_end) in kept_segments {
        let k_dur = k_end - k_start;
        if k_dur > 0.0 {
            mapped_spans.push((k_start, k_end, out_cursor));
            out_cursor += k_dur;
        }
    }

    let valid_items: Vec<&TranscriptCue> = transcripts
        .iter()
        .filter(|c| c.end > c.start && !c.text.trim().is_empty())
        .collect();

    let mut remapped: Vec<TranscriptCue> = Vec::new();
    let mut srt_lines: Vec<String> = Vec::new();
    let mut idx = 1usize;

    for (i, item) in valid_items.iter().enumerate() {
        let orig_start = item.start;
        let orig_end = item.end;
        let text = item.text.trim();

        let prev_boundary = if i > 0 {
            let prev_end = valid_items[i - 1].end;
            if orig_start >= prev_end {
                (prev_end + orig_start) * 0.5
            } else {
                orig_start
            }
        } else {
            0.0
        };
        let next_boundary = if i + 1 < valid_items.len() {
            let next_start = valid_items[i + 1].start;
            if next_start >= orig_end {
                (orig_end + next_start) * 0.5
            } else {
                orig_end
            }
        } else {
            total_dur
        };

        let padded_start = (orig_start - KEEP_SPEECH_PAD_SECONDS)
            .max(prev_boundary)
            .max(0.0);
        let padded_end = (orig_end + KEEP_SPEECH_PAD_SECONDS)
            .min(next_boundary)
            .min(total_dur);

        let mut shifted_spans: Vec<(f64, f64)> = Vec::new();
        let mut was_clipped = false;
        let mut raw_kept_overlap = 0.0_f64;

        for &(k_start, k_end, o_start) in &mapped_spans {
            let raw_ov = orig_end.min(k_end) - orig_start.max(k_start);
            if raw_ov <= 0.0 {
                continue;
            }
            raw_kept_overlap += raw_ov;
            if orig_start < (k_start - 0.05) || orig_end > (k_end + 0.05) {
                was_clipped = true;
            }
            let ov_start = padded_start.max(k_start);
            let ov_end = padded_end.min(k_end);
            if ov_end > ov_start {
                let ma = round2(o_start + (ov_start - k_start));
                let mb = round2(o_start + (ov_end - k_start));
                if mb > ma {
                    shifted_spans.push((ma, mb));
                }
            }
        }

        if shifted_spans.is_empty() {
            continue;
        }
        shifted_spans.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut merged_spans: Vec<(f64, f64)> = Vec::new();
        for (s, e) in shifted_spans {
            if let Some(last) = merged_spans.last_mut()
                && (s - last.1).abs() <= 0.05
            {
                last.1 = last.1.max(e);
            } else {
                merged_spans.push((s, e));
            }
        }

        let (mut primary_start, primary_end) = merged_spans
            .into_iter()
            .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
            .unwrap();
        if let Some(last) = remapped.last()
            && primary_start < last.end
        {
            primary_start = last.end;
        }
        let min_cue_dur = if was_clipped {
            MIN_REMAPPED_CUE_SECONDS
        } else {
            0.15
        };
        if (was_clipped && raw_kept_overlap < min_cue_dur)
            || (primary_end - primary_start) < min_cue_dur
        {
            continue;
        }

        let line_dt = chunk_start_dt
            + Duration::microseconds((primary_start * 1_000_000.0).round() as i64);
        let mut updated = (*item).clone();
        updated.time = Some(line_dt.format("%H:%M:%S").to_string());
        updated.start = primary_start;
        updated.end = primary_end;
        updated.text = text.to_string();
        updated.words = None;
        updated.emb = None;

        let srt_txt = format_speaker_srt_text(&updated);
        srt_lines.push(format!(
            "{idx}\n{} --> {}\n{srt_txt}\n",
            format_srt_time(primary_start),
            format_srt_time(primary_end)
        ));
        remapped.push(updated);
        idx += 1;
    }

    (remapped, srt_lines)
}

#[derive(Debug, Clone)]
pub struct TrimmerConfig {
    pub dirs: RuntimeDirs,
    pub voiceprints_dir: PathBuf,
    pub filler_dir: PathBuf,
    pub burn: bool,
    pub merge_batch_size: Option<usize>,
    pub flush_merge: bool,
    pub allow_mixed_res: bool,
    pub beam_size: usize,
    pub no_mute: bool,
    pub identify_speakers: bool,
    pub cut_actors: Vec<String>,
    pub keep_actors: Vec<String>,
    pub keep_actor_gap: f64,
    pub keep_actor_solo: bool,
    pub speaker_min_sim: f64,
    pub speaker_margin: f64,
    pub speaker_merge_gap: f64,
    pub cut_overlap: bool,
    pub overlap_cfg: OverlapConfig,
}

impl Default for TrimmerConfig {
    fn default() -> Self {
        let dirs = RuntimeDirs::default_from_env();
        let filler_dir = dirs.base_dir.join("filler_cams");
        Self {
            dirs,
            voiceprints_dir: speaker_id::default_voiceprints_dir(),
            filler_dir,
            burn: false,
            merge_batch_size: None,
            flush_merge: false,
            allow_mixed_res: false,
            beam_size: 5,
            no_mute: false,
            identify_speakers: false,
            cut_actors: Vec::new(),
            keep_actors: Vec::new(),
            keep_actor_gap: 15.0,
            keep_actor_solo: false,
            speaker_min_sim: 0.45,
            speaker_margin: 0.03,
            speaker_merge_gap: 6.0,
            cut_overlap: false,
            overlap_cfg: OverlapConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TrimmerStats {
    #[serde(skip_serializing)]
    pub processed: usize,
    pub mute_count: usize,
    pub mute_seconds: f64,
    pub cam_events: usize,
    pub swear_count: usize,
    pub drama_count: usize,
    pub active_state: String,
}

impl Default for TrimmerStats {
    fn default() -> Self {
        Self {
            processed: 0,
            mute_count: 0,
            mute_seconds: 0.0,
            cam_events: 0,
            swear_count: 0,
            drama_count: 0,
            active_state: "LIVE_HOUSE".to_string(),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct ChunkTailState {
    end_dt: Option<NaiveDateTime>,
    ended_active: bool,
    last_speaker: Option<String>,
    last_speaker_slug: Option<String>,
    active_slugs: HashSet<String>,
    ended_with_kept: bool,
    session_centroids: HashMap<String, Vec<f32>>,
}

type FillerProbeResult = (Vec<(f64, f64, f64)>, bool);

struct MutedChunkCtx<'a> {
    target_chunk: &'a Path,
    cname: &'a str,
    stem: &'a str,
    chunk_start_dt: NaiveDateTime,
    chunk_end_dt: NaiveDateTime,
    total_dur: f64,
    reason_label: &'a str,
    chunk_silences: &'a [(f64, f64, f64)],
    chunk_transcripts: &'a [TranscriptCue],
    ad_cuts: &'a [(f64, f64, f64)],
    actor_cuts: &'a [(f64, f64, f64)],
    overlap_cuts: &'a [(f64, f64, f64)],
    precomputed_filler: Option<FillerProbeResult>,
    tail_spk: (Option<String>, Option<String>),
}

enum MutedOutcome {
    Relocated,
    KeepPlaceholder {
        cues: Vec<TranscriptCue>,
        srt_lines: Vec<String>,
        event: Option<Value>,
        kept_segments: Vec<(f64, f64)>,
    },
}

pub struct TrimmerEngine {
    pub cfg: TrimmerConfig,
    transcriber: Arc<dyn Transcriber>,
    speaker_id: Arc<SpeakerIdentifier>,
    overlap_model: Option<Mutex<Box<dyn OverlapModel<Error = anyhow::Error> + Send>>>,
    tail: Mutex<ChunkTailState>,
    recent_texts: Mutex<VecDeque<String>>,
    pub stats: Mutex<TrimmerStats>,
}

impl TrimmerEngine {
    pub fn new(
        cfg: TrimmerConfig,
        transcriber: Arc<dyn Transcriber>,
        speaker_id: Arc<SpeakerIdentifier>,
        overlap_model: Option<Box<dyn OverlapModel<Error = anyhow::Error> + Send>>,
    ) -> Self {
        Self {
            cfg,
            transcriber,
            speaker_id,
            overlap_model: overlap_model.map(Mutex::new),
            tail: Mutex::new(ChunkTailState::default()),
            recent_texts: Mutex::new(VecDeque::with_capacity(3)),
            stats: Mutex::new(TrimmerStats::default()),
        }
    }

    fn record_state_event(&self, new_state: &str, msg: &str, count_cam_event: bool) -> Value {
        if let Ok(mut st) = self.stats.lock() {
            st.active_state = new_state.to_string();
            if count_cam_event {
                st.cam_events += 1;
            }
        }
        json!({
            "time": Local::now().format("%H:%M:%S").to_string(),
            "text": msg,
            "type": "info",
        })
    }

    fn update_tail(&self, next: ChunkTailState) {
        if let Ok(mut t) = self.tail.lock()
            && (t.end_dt.is_none() || next.end_dt >= t.end_dt)
        {
            *t = next;
        }
    }

    /// Indexes existing `.json`/`.srt` sidecars and archive directories to restore cumulative stats.
    /// Returns the set of chunk filenames in `segments/` that already have complete valid sidecars.
    pub fn load_existing_index(&self) -> HashSet<String> {
        let mut ready: HashSet<String> = HashSet::new();
        let mut existing_keys: HashSet<(String, String, String)> = HashSet::new();
        let mut loaded_mute_count = 0usize;
        let mut loaded_mute_seconds = 0.0_f64;
        let mut latest_stats_mutes: Option<(usize, f64)> = None;
        let mut swears = 0usize;
        let mut dramas = 0usize;
        let mut recent: VecDeque<String> = VecDeque::with_capacity(3);

        let mut accumulate_mute = |m_item: &Value| {
            loaded_mute_count += 1;
            if let Some(d) = m_item.get("duration_sec").and_then(Value::as_f64) {
                loaded_mute_seconds += d;
                return;
            }
            if let Some(txt) = m_item.get("text").and_then(Value::as_str)
                && let Some(caps) = mute_dur_text_re().captures(txt)
                && let Ok(d) = caps[1].parse::<f64>()
            {
                loaded_mute_seconds += d;
            }
        };

        let mut track_stats_obj = |data: &Value| {
            if let Some(st_obj) = data.get("stats").and_then(Value::as_object) {
                let mc = st_obj.get("mute_count").and_then(Value::as_u64).unwrap_or(0) as usize;
                let ms = st_obj
                    .get("mute_seconds")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                latest_stats_mutes = Some(match latest_stats_mutes {
                    None => (mc, ms),
                    Some((pm, ps)) => (pm.max(mc), ps.max(ms)),
                });
            }
        };

        let rx = chunk_name_regex();
        if let Ok(rd) = fs::read_dir(&self.cfg.dirs.chunk_dir) {
            let mut mp4s: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| rx.is_match(n))
                })
                .collect();
            mp4s.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

            for target_chunk in mp4s {
                let Some(cname) = target_chunk.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let json_path = target_chunk.with_extension("json");
                let srt_path = target_chunk.with_extension("srt");
                if !json_path.is_file()
                    || !srt_path.is_file()
                    || fs::metadata(&json_path).is_ok_and(|m| m.len() == 0)
                {
                    continue;
                }
                let Ok(raw) = fs::read_to_string(&json_path) else {
                    continue;
                };
                let data: Value = match serde_json::from_str(&raw) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!(
                            "[Startup Read Error] Corrupt sidecar {} ({e}); removing for backfill.",
                            json_path.display()
                        );
                        let _ = fs::remove_file(&json_path);
                        continue;
                    }
                };
                if let Some(arr) = data.get("transcripts").and_then(Value::as_array) {
                    for t in arr {
                        let ch = t
                            .get("chunk")
                            .and_then(Value::as_str)
                            .unwrap_or(cname)
                            .to_string();
                        let st_s = t
                            .get("start")
                            .and_then(Value::as_f64)
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_default();
                        let text = t
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        if existing_keys.insert((ch, st_s, text.clone())) {
                            if !text.is_empty() {
                                if recent.len() == 3 {
                                    recent.pop_front();
                                }
                                recent.push_back(text.clone());
                            }
                            if swear_re().is_match(&text) {
                                swears += 1;
                            }
                            if drama_re().is_match(&text) {
                                dramas += 1;
                            }
                        }
                    }
                }
                if let Some(mutes) = data.get("new_mutes").and_then(Value::as_array) {
                    for m in mutes {
                        accumulate_mute(m);
                    }
                } else if let Some(m) = data.get("new_mute")
                    && m.is_object()
                {
                    accumulate_mute(m);
                }
                track_stats_obj(&data);
                ready.insert(cname.to_string());
            }
        }

        let mut archived_count = 0usize;
        for archive_dir in [
            &self.cfg.dirs.mute_dir,
            &self.cfg.dirs.trim_dir,
            &self.cfg.dirs.ad_trim_dir,
            &self.cfg.dirs.actor_trim_dir,
        ] {
            let Ok(rd) = fs::read_dir(archive_dir) else {
                continue;
            };
            let mut jfs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.starts_with("chunk_")
                            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"))
                    })
                })
                .collect();
            jfs.sort();
            for jf in jfs {
                let is_trimmed_backup = match fs::read_to_string(&jf)
                    .ok()
                    .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                {
                    Some(meta) => {
                        if let Some(mutes) = meta.get("new_mutes").and_then(Value::as_array) {
                            for m in mutes {
                                accumulate_mute(m);
                            }
                        } else if let Some(m) = meta.get("new_mute")
                            && m.is_object()
                        {
                            accumulate_mute(m);
                        }
                        track_stats_obj(&meta);
                        meta.get("kept_segments").is_some() && meta.get("new_event").is_none()
                    }
                    None => jf
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|stem| {
                            self.cfg.dirs.chunk_dir.join(format!("{stem}.mp4")).is_file()
                        }),
                };
                if !is_trimmed_backup {
                    archived_count += 1;
                }
            }
        }

        if let Ok(mut r) = self.recent_texts.lock() {
            *r = recent;
        }
        if let Ok(mut st) = self.stats.lock() {
            st.processed += ready.len();
            st.swear_count += swears;
            st.drama_count += dramas;
            st.cam_events += archived_count;
            if let Some((lmc, lms)) = latest_stats_mutes {
                st.mute_count = st.mute_count.max(lmc).max(loaded_mute_count);
                st.mute_seconds = round1(st.mute_seconds.max(lms).max(loaded_mute_seconds));
            } else if loaded_mute_count > 0 {
                st.mute_count += loaded_mute_count;
                st.mute_seconds = round1(st.mute_seconds + loaded_mute_seconds);
            }
        }
        ready
    }

    fn archive_relocated(
        &self,
        target_chunk: &Path,
        target_dir: &Path,
        new_state: &str,
        reason: &str,
        transcripts: &[TranscriptCue],
        srt_lines: &[String],
    ) -> Result<()> {
        let stem = target_chunk
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("chunk");
        let cname = target_chunk
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("chunk.mp4");
        println!(
            "[Processor] Matched {reason} for {cname}. Relocating to {}/ ({new_state})...",
            target_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("archive")
        );
        fs::create_dir_all(target_dir)?;

        let stats_snapshot = if let Ok(mut st) = self.stats.lock() {
            st.active_state = new_state.to_string();
            st.cam_events += 1;
            st.processed += 1;
            st.clone()
        } else {
            TrimmerStats::default()
        };
        let meta = json!({
            "chunk": cname,
            "stats": stats_snapshot,
            "transcripts": transcripts,
            "new_event": {
                "time": Local::now().format("%H:%M:%S").to_string(),
                "text": format!("[FEED STATE] Switched to {new_state} ({reason} in {cname})"),
                "type": "info",
            },
        });
        atomic_write_text(
            &target_dir.join(format!("{stem}.json")),
            &serde_json::to_string_pretty(&meta)?,
        )?;
        atomic_write_text(&target_dir.join(format!("{stem}.srt")), &srt_lines.join("\n"))?;

        if target_chunk.exists() {
            fs::rename(target_chunk, target_dir.join(cname))?;
        }
        let _ = fs::remove_file(self.cfg.dirs.chunk_dir.join(format!("{stem}.srt")));
        let _ = fs::remove_file(self.cfg.dirs.chunk_dir.join(format!("{stem}.json")));
        Ok(())
    }

    /// Layer 1: targeted `vad_filter=False` / `no_speech_thold=0.95` Whisper probe on loud `>= 9s`
    /// untranscribed gaps; Layer 2: visual black-slate fallback for music-only bumpers.
    fn detect_untranscribed_ad_gaps(
        &self,
        target_chunk: &Path,
        transcripts: &[TranscriptCue],
        existing_ads: &[(f64, f64, f64)],
        metrics: &AudioMetrics,
        total_dur: f64,
    ) -> (Vec<(f64, f64, f64)>, Vec<TranscriptCue>) {
        if metrics.rms_sec_db.is_empty() || total_dur < UNTRANSCRIBED_AD_MIN_GAP_SECONDS {
            return (Vec::new(), Vec::new());
        }

        let mut covered = existing_ads.to_vec();
        covered.extend_from_slice(&metrics.silences);
        for c in transcripts {
            let s = c.start.max(0.0);
            let e = c.end.min(total_dur);
            if e > s {
                covered.push((s, e, e - s));
            }
        }

        let gaps: Vec<(f64, f64)> = compute_kept_segments(&covered, total_dur)
            .into_iter()
            .filter(|&(a, b)| (b - a) >= UNTRANSCRIBED_AD_MIN_GAP_SECONDS)
            .collect();
        if gaps.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let n_bins = metrics.rms_sec_db.len();
        let mut recovered_intervals = Vec::new();
        let mut recovered_cues = Vec::new();
        let cname = target_chunk
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("chunk.mp4");

        for (gs, ge) in gaps {
            let b0 = (gs as usize).min(n_bins - 1);
            let b1 = (ge.ceil() as usize).clamp(b0 + 1, n_bins);
            let active_bins = metrics.rms_sec_db[b0..b1]
                .iter()
                .filter(|&&db| db > UNTRANSCRIBED_AD_ACTIVE_DB)
                .count();
            if active_bins < UNTRANSCRIBED_AD_MIN_ACTIVE_SEC {
                continue;
            }

            let mut matched_in_gap = false;

            // Layer 1: Whisper probe with vad_filter=False & no_speech_thold=0.95
            let probe_opts = TranscribeOptions {
                beam_size: 1,
                initial_prompt: AD_GAP_PROMPT,
                vad_filter: false,
                start_sec: Some(gs),
                end_sec: Some(ge),
                no_speech_thold: Some(0.95),
                audio_16k: metrics.audio_16k.as_deref(),
            };
            if let Ok(re_segs) = self
                .transcriber
                .transcribe_with_options(target_chunk, &probe_opts)
            {
                let probe_cues: Vec<TranscriptCue> = extract_tight_cues(&re_segs, None)
                    .into_iter()
                    .filter_map(|tc| {
                        let cs = round2(tc.start.clamp(gs, ge));
                        let ce = round2(tc.end.clamp(gs, ge));
                        if tc.text.chars().count() >= 2 && ce > cs {
                            Some(TranscriptCue::new(cs, ce, tc.text))
                        } else {
                            None
                        }
                    })
                    .collect();

                if !probe_cues.is_empty() {
                    let (mut p_intervals, p_idx) = find_ad_intervals(&probe_cues, total_dur);
                    if p_intervals.is_empty() && is_ad_transcript(&probe_cues, Some(&p_idx), 4) {
                        let ps = (probe_cues[0].start - AD_LEAD_PAD_SECONDS).max(gs);
                        let pe = (probe_cues.last().unwrap().end + AD_TAIL_PAD_SECONDS).min(ge);
                        if pe > ps {
                            p_intervals.push((round3(ps), round3(pe), round3(pe - ps)));
                        }
                    }
                    if !p_intervals.is_empty() {
                        for (a, b, _) in p_intervals {
                            let ca = a.max(gs);
                            let cb = b.min(ge);
                            if cb > ca {
                                recovered_intervals.push((round3(ca), round3(cb), round3(cb - ca)));
                            }
                        }
                        if p_idx.is_empty() {
                            recovered_cues.extend(probe_cues);
                        } else {
                            for (i, c) in probe_cues.into_iter().enumerate() {
                                if p_idx.contains(&i) {
                                    recovered_cues.push(c);
                                }
                            }
                        }
                        matched_in_gap = true;
                        println!(
                            "[Ad Gap Recovery] Recovered untranscribed promo in {cname} ({gs:.1}-{ge:.1}s)"
                        );
                    }
                }
            }

            // Layer 2: visual black-slate fallback for music-only bumpers
            if !matched_in_gap
                && let Some((bs, be)) = find_black_slate_in_span(target_chunk, gs, ge, 0.75)
            {
                let pre_s = (bs - UNTRANSCRIBED_AD_FALLBACK_LEAD_SEC).max(gs);
                let pb0 = (pre_s as usize).min(n_bins - 1);
                let pb1 = (bs.ceil() as usize).clamp(pb0 + 1, n_bins);
                let pre_active = metrics.rms_sec_db[pb0..pb1]
                    .iter()
                    .filter(|&&db| db > UNTRANSCRIBED_AD_ACTIVE_DB)
                    .count();
                if pre_active >= 4 && be > pre_s {
                    recovered_intervals.push((round3(pre_s), round3(be), round3(be - pre_s)));
                    println!(
                        "[Ad Gap Recovery] Visual black-slate promo in {cname} ({pre_s:.1}-{be:.1}s)"
                    );
                }
            }
        }

        (recovered_intervals, recovered_cues)
    }

    /// Mirrors `trimmer.py::_keep_or_trim_muted_chunk`: preserves `>= 4s` live muted housemates
    /// when `filler_cams/*.npy` templates are active and `--no-mute` / `--keep-actor` are off.
    fn keep_or_trim_muted_chunk(&self, ctx: MutedChunkCtx<'_>) -> Result<MutedOutcome> {
        let has_ads = !ctx.ad_cuts.is_empty();
        let has_extra = !ctx.actor_cuts.is_empty();
        let has_overlap = !ctx.overlap_cuts.is_empty();
        let pure_actor_cut = has_extra && !has_ads && !has_overlap;
        let pure_overlap_cut = has_overlap && !has_ads && !has_extra;

        let fallback_dir = if has_ads {
            &self.cfg.dirs.ad_trim_dir
        } else if pure_actor_cut {
            &self.cfg.dirs.actor_trim_dir
        } else if has_overlap {
            &self.cfg.dirs.trim_dir
        } else {
            &self.cfg.dirs.mute_dir
        };
        let fallback_state = if has_ads {
            "AD BREAK / CARD"
        } else if pure_actor_cut {
            "ACTOR_CUT"
        } else if pure_overlap_cut {
            "OVERLAP_CUT"
        } else if self.cfg.no_mute || !self.cfg.keep_actors.is_empty() {
            "MUTE"
        } else {
            "FISH_CAM"
        };
        let keep_sidecars = has_ads || has_extra || has_overlap;
        let raw_srt_lines = format_raw_srt(ctx.chunk_transcripts);

        let (filler_intervals, has_templates) =
            if self.cfg.no_mute || !self.cfg.keep_actors.is_empty() {
                (Vec::new(), false)
            } else if let Some(pre) = ctx.precomputed_filler {
                pre
            } else {
                detect_filler_cam_intervals(
                    ctx.target_chunk,
                    &self.cfg.filler_dir,
                    ctx.total_dur,
                    FILLER_CAM_P60_THRESHOLD,
                )
            };

        let archive_and_return = |reason: &str| -> Result<MutedOutcome> {
            let sidecar_cues: &[TranscriptCue] = if keep_sidecars {
                ctx.chunk_transcripts
            } else {
                &[]
            };
            let sidecar_srt: &[String] = if keep_sidecars { &raw_srt_lines } else { &[] };
            self.archive_relocated(
                ctx.target_chunk,
                fallback_dir,
                fallback_state,
                reason,
                sidecar_cues,
                sidecar_srt,
            )?;
            if has_ads || pure_actor_cut || has_overlap {
                let lbl = if has_ads {
                    "ad break"
                } else if pure_actor_cut {
                    "actor cut"
                } else {
                    "overlap cut"
                };
                self.record_state_event(
                    "LIVE_HOUSE",
                    &format!("[FEED STATE] Returned to LIVE_HOUSE after {lbl} ({})", ctx.cname),
                    false,
                );
            }
            self.update_tail(ChunkTailState {
                end_dt: Some(ctx.chunk_end_dt),
                ended_active: false,
                last_speaker: ctx.tail_spk.0.clone(),
                last_speaker_slug: ctx.tail_spk.1.clone(),
                active_slugs: HashSet::new(),
                ended_with_kept: false,
                session_centroids: HashMap::new(),
            });
            Ok(MutedOutcome::Relocated)
        };

        if !has_templates {
            let reason = if !self.cfg.keep_actors.is_empty()
                && !has_ads
                && !pure_actor_cut
                && !has_overlap
            {
                format!("{} (no kept actor)", ctx.reason_label)
            } else {
                ctx.reason_label.to_string()
            };
            return archive_and_return(&reason);
        }

        let mut cut_spans = filler_intervals.clone();
        cut_spans.extend_from_slice(ctx.ad_cuts);
        cut_spans.extend_from_slice(ctx.actor_cuts);
        cut_spans.extend_from_slice(ctx.overlap_cuts);

        let min_seg_dur = if has_ads || has_extra || has_overlap {
            MIN_KEPT_MUTED_HOUSE_SECONDS
        } else {
            MIN_KEPT_AUDIO_SECONDS
        };
        let kept_segments: Vec<(f64, f64)> = compute_kept_segments(&cut_spans, ctx.total_dur)
            .into_iter()
            .filter(|&(a, b)| (b - a) >= min_seg_dur)
            .collect();
        let mut kept_total: f64 = kept_segments.iter().map(|&(a, b)| b - a).sum();

        if kept_total < MIN_KEPT_MUTED_HOUSE_SECONDS {
            let filler_dur = round1(filler_intervals.iter().map(|x| x.2).sum());
            let full_reason = if (has_ads || has_extra || has_overlap) && !filler_intervals.is_empty()
            {
                format!("{} + {filler_dur:.1}s filler cam", ctx.reason_label)
            } else if has_ads || has_extra || has_overlap {
                ctx.reason_label.to_string()
            } else {
                format!("filler cam ({filler_dur:.1}s) / {}", ctx.reason_label)
            };
            return archive_and_return(&full_reason);
        }

        let (event, saved_kept) = if !cut_spans.is_empty() {
            let ad_dur = round1(ctx.ad_cuts.iter().map(|x| x.2).sum());
            let extra_dur = round1(ctx.actor_cuts.iter().map(|x| x.2).sum());
            let overlap_dur = round1(ctx.overlap_cuts.iter().map(|x| x.2).sum());
            let filler_dur = round1(filler_intervals.iter().map(|x| x.2).sum());
            let dest_dir = if has_ads {
                &self.cfg.dirs.ad_trim_dir
            } else if pure_actor_cut {
                &self.cfg.dirs.actor_trim_dir
            } else {
                &self.cfg.dirs.trim_dir
            };
            fs::create_dir_all(dest_dir)?;

            let trimmed_tmp = ctx
                .target_chunk
                .with_file_name(format!("{}.trimmed.mp4", ctx.stem));
            let slices: Vec<MediaSlice> = kept_segments
                .iter()
                .map(|&(a, b)| MediaSlice::new(ctx.target_chunk, a, b - a))
                .collect();
            let enc_opts = EncodeOptions {
                label: "Mute Trim".into(),
                audio_fade_sec: 0.015,
                ..Default::default()
            };
            let ok = encode_and_concat_slices(&slices, &trimmed_tmp, &enc_opts);

            if ok && fs::metadata(&trimmed_tmp).is_ok_and(|m| m.is_file() && m.len() > 0) {
                let archive_mp4 = dest_dir.join(ctx.cname);
                fs::rename(ctx.target_chunk, &archive_mp4)?;
                if let Err(e) = fs::rename(&trimmed_tmp, ctx.target_chunk) {
                    let _ = fs::rename(&archive_mp4, ctx.target_chunk);
                    let _ = fs::remove_file(&trimmed_tmp);
                    return Err(e.into());
                }
                atomic_write_text(
                    &dest_dir.join(format!("{}.json", ctx.stem)),
                    &serde_json::to_string_pretty(&json!({
                        "chunk": ctx.cname,
                        "total_duration": round3(ctx.total_dur),
                        "ad_intervals": ctx.ad_cuts,
                        "actor_cut_intervals": ctx.actor_cuts,
                        "overlap_cut_intervals": ctx.overlap_cuts,
                        "silences": ctx.chunk_silences,
                        "filler_intervals": filler_intervals,
                        "kept_segments": kept_segments,
                        "original_transcripts": ctx.chunk_transcripts,
                    }))?,
                )?;
                atomic_write_text(
                    &dest_dir.join(format!("{}.srt", ctx.stem)),
                    &raw_srt_lines.join("\n"),
                )?;

                let mut parts_desc = Vec::new();
                let mut tag_parts = Vec::new();
                if ad_dur > 0.0 {
                    parts_desc.push(format!("{ad_dur:.1}s ad"));
                    tag_parts.push("AD");
                }
                if extra_dur > 0.0 {
                    parts_desc.push(format!("{extra_dur:.1}s cut-actor"));
                    tag_parts.push("ACTOR");
                }
                if overlap_dur > 0.0 {
                    parts_desc.push(format!("{overlap_dur:.1}s overlap"));
                    tag_parts.push("OVERLAP");
                }
                if filler_dur > 0.0 {
                    parts_desc.push(format!("{filler_dur:.1}s filler cam"));
                    tag_parts.push("FILLER");
                }
                let tag = format!("{} TRIM", tag_parts.join("+"));
                let msg = format!(
                    "[{tag}] Removed {} from muted {}; kept {kept_total:.1}s live housemates",
                    parts_desc.join(" + "),
                    ctx.cname
                );
                let ev = self.record_state_event("LIVE_HOUSE", &msg, true);
                println!("[Processor] {msg}");
                (Some(ev), kept_segments)
            } else {
                let _ = fs::remove_file(&trimmed_tmp);
                if has_ads || has_extra || has_overlap {
                    return archive_and_return(ctx.reason_label);
                }
                kept_total = ctx.total_dur;
                (None, Vec::new())
            }
        } else {
            let msg = format!(
                "[PROD MUTE] Kept live muted housemate chunk {} ({})",
                ctx.cname, ctx.reason_label
            );
            let ev = self.record_state_event("LIVE_HOUSE", &msg, false);
            println!("[Processor] {msg}");
            (Some(ev), Vec::new())
        };

        let (cues, srt_lines) =
            make_prod_mute_placeholder(ctx.cname, ctx.chunk_start_dt, kept_total);
        Ok(MutedOutcome::KeepPlaceholder {
            cues,
            srt_lines,
            event,
            kept_segments: saved_kept,
        })
    }

    pub fn process_chunk(&self, target_chunk: &Path) -> Result<()> {
        let cname = target_chunk
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("chunk.mp4")
            .to_string();
        let stem = target_chunk
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("chunk")
            .to_string();
        if !fs::metadata(target_chunk).is_ok_and(|m| m.len() > 0) {
            bail!("Chunk {cname} is empty (0 bytes)");
        }
        if let Some(sig) = probe_stream_signature_cached(target_chunk)
            && sig.audio.is_none()
        {
            bail!("Missing audio stream in {cname}");
        }

        let total_dur = probe_media_duration_cached(target_chunk, 0.0);
        if total_dur <= 0.0 {
            bail!("Non-positive duration for {cname}");
        }
        let chunk_start_dt = parse_chunk_start_dt(target_chunk);
        let chunk_end_dt =
            chunk_start_dt + Duration::microseconds((total_dur * 1_000_000.0).round() as i64);

        let prev = {
            let guard = self.tail.lock().unwrap();
            let contiguous = guard.end_dt.is_some_and(|pe| {
                (chunk_start_dt
                    .signed_duration_since(pe)
                    .num_microseconds()
                    .unwrap_or(i64::MAX)
                    .abs() as f64
                    / 1_000_000.0)
                    <= 5.0
            });
            if contiguous {
                guard.clone()
            } else {
                ChunkTailState::default()
            }
        };

        let metrics = analyze_chunk_audio(
            target_chunk,
            SILENCE_NOISE_DB,
            MUTE_MULTI_MIN_GAP_SECONDS,
            true,
        );
        let prompt = build_whisper_initial_prompt(&self.cfg.voiceprints_dir);
        let raw_segs = self.transcriber.transcribe_with_options(
            target_chunk,
            &TranscribeOptions {
                beam_size: self.cfg.beam_size,
                initial_prompt: &prompt,
                vad_filter: true,
                start_sec: None,
                end_sec: None,
                no_speech_thold: None,
                audio_16k: metrics.audio_16k.as_deref(),
            },
        )?;

        let tight = extract_tight_cues(&raw_segs, metrics.audio_16k.as_deref());
        let mut chunk_transcripts: Vec<TranscriptCue> = Vec::new();
        let mut last_text = String::new();
        let mut last_end = -99.0_f64;
        let mut repeat_count = 0usize;

        for tc in tight {
            if tc.text.chars().count() < 2 {
                continue;
            }
            let norm = tc.text.to_lowercase();
            if norm == last_text {
                repeat_count += 1;
                let is_short = norm.chars().count() <= 10 && (tc.start - last_end) >= 0.45;
                if repeat_count >= if is_short { 4 } else { 2 } {
                    continue;
                }
            } else {
                last_text = norm;
                repeat_count = 0;
            }
            last_end = tc.end;
            let line_dt =
                chunk_start_dt + Duration::microseconds((tc.start * 1_000_000.0).round() as i64);
            let mut extra = BTreeMap::new();
            extra.insert("chunk".into(), Value::String(cname.clone()));
            extra.insert("type".into(), Value::String("transcript".into()));
            chunk_transcripts.push(TranscriptCue {
                time: Some(line_dt.format("%H:%M:%S").to_string()),
                start: round2(tc.start),
                end: round2(tc.end),
                text: tc.text,
                speaker: None,
                speaker_slug: None,
                speaker_sim: None,
                speaker_source: None,
                extra,
                words: Some(tc.words),
                emb: None,
            });
        }

        // Record per-chunk censor mutes chronologically for sidecars + cumulative stats
        let mut chunk_mute_items: Vec<Value> = Vec::new();
        if !metrics.silences.is_empty() {
            let prev_history: Vec<String> = self
                .recent_texts
                .lock()
                .map(|r| r.iter().cloned().collect())
                .unwrap_or_default();
            let mute_total = round1(metrics.silences.iter().map(|s| s.2).sum());
            for &(s_start, _, s_dur) in &metrics.silences {
                let prior: Vec<String> = chunk_transcripts
                    .iter()
                    .filter(|t| t.start <= s_start)
                    .map(|t| t.text.clone())
                    .collect();
                let ctx_lines: &[String] = if !prior.is_empty() {
                    let take_from = prior.len().saturating_sub(3);
                    &prior[take_from..]
                } else {
                    &prev_history
                };
                let ctx_str = if ctx_lines.is_empty() {
                    String::new()
                } else {
                    format!(" | Last transcribed: {}", ctx_lines.join(" "))
                };
                let mute_dt =
                    chunk_start_dt + Duration::microseconds((s_start * 1_000_000.0).round() as i64);
                chunk_mute_items.push(json!({
                    "time": mute_dt.format("%H:%M:%S").to_string(),
                    "duration_sec": round1(s_dur),
                    "text": format!("[CENSOR MUTE] {s_dur:.1}s silence in {cname}{ctx_str}"),
                    "type": "mute",
                }));
            }
            if let Ok(mut st) = self.stats.lock() {
                st.mute_count += chunk_mute_items.len();
                st.mute_seconds = round1(st.mute_seconds + mute_total);
            }
        }

        let mut event_item: Option<Value> = None;
        let mut ad_intervals: Vec<(f64, f64, f64)> = Vec::new();
        let mut actor_cut_intervals: Vec<(f64, f64, f64)> = Vec::new();
        let mut overlap_cut_intervals: Vec<(f64, f64, f64)> = Vec::new();
        let mut non_ad_transcripts = chunk_transcripts.clone();
        let mut final_cues = Vec::new();
        let mut final_srt = Vec::new();
        let mut final_kept_segments: Vec<(f64, f64)> = Vec::new();
        let mut skip_trim_steps = false;
        let mut tail_session_centroids = HashMap::new();
        let mut tail_spk: (Option<String>, Option<String>) = (None, None);
        let mut tail_active_slugs = HashSet::new();
        let mut tail_ended_with_kept = false;

        // 1. Empty transcript -> check loud untranscribed promos before mute/filler routing
        if chunk_transcripts.is_empty() {
            let (extra_ads, extra_cues) = if metrics.active_sec >= UNTRANSCRIBED_AD_MIN_ACTIVE_SEC {
                self.detect_untranscribed_ad_gaps(target_chunk, &[], &[], &metrics, total_dur)
            } else {
                (Vec::new(), Vec::new())
            };
            let (reason, ad_cuts) = if !extra_ads.is_empty() {
                let expanded = expand_ad_intervals_over_black_frames(
                    target_chunk,
                    &extra_ads,
                    &[],
                    total_dur,
                    &extra_cues,
                );
                let ad_dur = round1(expanded.iter().map(|x| x.2).sum());
                (
                    format!("untranscribed ad ({ad_dur:.1}s) + empty/mute remainder"),
                    expanded,
                )
            } else {
                ("empty transcript / no audio".to_string(), Vec::new())
            };
            ad_intervals = ad_cuts;
            match self.keep_or_trim_muted_chunk(MutedChunkCtx {
                target_chunk,
                cname: &cname,
                stem: &stem,
                chunk_start_dt,
                chunk_end_dt,
                total_dur,
                reason_label: &reason,
                chunk_silences: &metrics.silences,
                chunk_transcripts: &chunk_transcripts,
                ad_cuts: &ad_intervals,
                actor_cuts: &[],
                overlap_cuts: &[],
                precomputed_filler: None,
                tail_spk: (None, None),
            })? {
                MutedOutcome::Relocated => return Ok(()),
                MutedOutcome::KeepPlaceholder {
                    cues,
                    srt_lines,
                    event,
                    kept_segments,
                } => {
                    final_cues = cues;
                    final_srt = srt_lines;
                    final_kept_segments = kept_segments;
                    non_ad_transcripts = final_cues.clone();
                    event_item = event;
                    skip_trim_steps = true;
                }
            }
        }

        // 2. Ad detection + Layer 1/2 untranscribed ad recovery + black-slate expansion
        let mut orig_ad_cues: Vec<TranscriptCue> = Vec::new();
        if !skip_trim_steps {
            let (mut found_ads, ad_indices) = find_ad_intervals(&chunk_transcripts, total_dur);
            orig_ad_cues = chunk_transcripts
                .iter()
                .enumerate()
                .filter(|(i, _)| ad_indices.contains(i))
                .map(|(_, c)| c.clone())
                .collect();
            let mut ad_transcripts = orig_ad_cues.clone();
            non_ad_transcripts = chunk_transcripts
                .iter()
                .enumerate()
                .filter(|(i, c)| !ad_indices.contains(i) && !c.text.trim().is_empty())
                .map(|(_, c)| c.clone())
                .collect();

            let (extra_ads, extra_cues) = self.detect_untranscribed_ad_gaps(
                target_chunk,
                &chunk_transcripts,
                &found_ads,
                &metrics,
                total_dur,
            );
            if !extra_ads.is_empty() {
                ad_transcripts.extend(extra_cues);
                found_ads.extend(extra_ads);
                found_ads = merge_intervals(found_ads);
            }
            if !found_ads.is_empty() {
                found_ads = expand_ad_intervals_over_black_frames(
                    target_chunk,
                    &found_ads,
                    &non_ad_transcripts,
                    total_dur,
                    &ad_transcripts,
                );
            }
            ad_intervals = found_ads;

            if is_ad_transcript(&chunk_transcripts, Some(&ad_indices), 4) {
                let eff_ads = if ad_intervals.is_empty() {
                    let s = (chunk_transcripts[0].start - AD_PAD_SECONDS).max(0.0);
                    let e = (chunk_transcripts.last().unwrap().end + AD_PAD_SECONDS).min(total_dur);
                    let raw = if e > s {
                        vec![(round3(s), round3(e), round3(e - s))]
                    } else {
                        vec![(0.0, round3(total_dur), round3(total_dur))]
                    };
                    expand_ad_intervals_over_black_frames(
                        target_chunk,
                        &raw,
                        &non_ad_transcripts,
                        total_dur,
                        &chunk_transcripts,
                    )
                } else {
                    ad_intervals.clone()
                };
                ad_intervals = eff_ads;
                let ad_dur = round1(ad_intervals.iter().map(|x| x.2).sum());
                let reason = if !ad_indices.is_empty() {
                    format!("ad + empty/mute remainder ({ad_dur:.1}s ad, no non-ad lines)")
                } else {
                    format!("full ad/promo ({ad_dur:.1}s)")
                };
                match self.keep_or_trim_muted_chunk(MutedChunkCtx {
                    target_chunk,
                    cname: &cname,
                    stem: &stem,
                    chunk_start_dt,
                    chunk_end_dt,
                    total_dur,
                    reason_label: &reason,
                    chunk_silences: &metrics.silences,
                    chunk_transcripts: &chunk_transcripts,
                    ad_cuts: &ad_intervals,
                    actor_cuts: &[],
                    overlap_cuts: &[],
                    precomputed_filler: None,
                    tail_spk: (None, None),
                })? {
                    MutedOutcome::Relocated => return Ok(()),
                    MutedOutcome::KeepPlaceholder {
                        cues,
                        srt_lines,
                        event,
                        kept_segments,
                    } => {
                        final_cues = cues;
                        final_srt = srt_lines;
                        final_kept_segments = kept_segments;
                        non_ad_transcripts = final_cues.clone();
                        event_item = event;
                        skip_trim_steps = true;
                    }
                }
            }

            // 3. Low-RMS / hallucination guard
            if !skip_trim_steps {
                let check_slice = if ad_intervals.is_empty() {
                    &chunk_transcripts
                } else {
                    &non_ad_transcripts
                };
                let (is_dead, dead_reason) = is_dead_or_hallucinated_chunk(check_slice, &metrics);
                if is_dead {
                    let reason = if ad_intervals.is_empty() {
                        dead_reason
                    } else {
                        format!("ad + {dead_reason}")
                    };
                    match self.keep_or_trim_muted_chunk(MutedChunkCtx {
                        target_chunk,
                        cname: &cname,
                        stem: &stem,
                        chunk_start_dt,
                        chunk_end_dt,
                        total_dur,
                        reason_label: &reason,
                        chunk_silences: &metrics.silences,
                        chunk_transcripts: &chunk_transcripts,
                        ad_cuts: &ad_intervals,
                        actor_cuts: &[],
                        overlap_cuts: &[],
                        precomputed_filler: None,
                        tail_spk: (None, None),
                    })? {
                        MutedOutcome::Relocated => return Ok(()),
                        MutedOutcome::KeepPlaceholder {
                            cues,
                            srt_lines,
                            event,
                            kept_segments,
                        } => {
                            final_cues = cues;
                            final_srt = srt_lines;
                            final_kept_segments = kept_segments;
                            non_ad_transcripts = final_cues.clone();
                            event_item = event;
                            skip_trim_steps = true;
                        }
                    }
                }
            }
        }

        // 4. Speaker ID + Overlap detection + single-pass combined trim
        if !skip_trim_steps {
            if self.cfg.identify_speakers
                && !non_ad_transcripts.is_empty()
                && let Some(ref pcm) = metrics.audio_16k
            {
                let id_opts = IdentifyOptions {
                    min_sim: self.cfg.speaker_min_sim,
                    margin: self.cfg.speaker_margin,
                    prev_tail_speaker: prev.last_speaker.clone(),
                    prev_tail_slug: prev.last_speaker_slug.clone(),
                    prev_active_slugs: prev.active_slugs.clone(),
                    prev_session_centroids: prev.session_centroids.clone(),
                    local_rescue: true,
                };
                let res = self
                    .speaker_id
                    .identify_cues(pcm, non_ad_transcripts, &id_opts);
                non_ad_transcripts = res.cues;
                tail_session_centroids = res.tail_session_centroids;

                // Reconcile chunk_transcripts with Pass 1b split cues so backup sidecars stay accurate
                chunk_transcripts = orig_ad_cues
                    .into_iter()
                    .chain(non_ad_transcripts.iter().cloned())
                    .collect();
                chunk_transcripts.sort_by(|a, b| {
                    a.start
                        .total_cmp(&b.start)
                        .then_with(|| a.end.total_cmp(&b.end))
                });
                for c in &mut chunk_transcripts {
                    c.words = None;
                }

                if let Some(last) = non_ad_transcripts.last()
                    && last.speaker.is_some()
                    && last.speaker_slug.is_some()
                    && (total_dur - last.end) <= self.cfg.speaker_merge_gap.max(5.0)
                {
                    let trailing_ad = ad_intervals.iter().any(|&(a_s, _, _)| a_s >= last.end - 0.1);
                    let trailing_silence = metrics
                        .silences
                        .iter()
                        .any(|&(s_s, s_e, _)| s_e >= total_dur - 1.0 && s_s >= last.end - 0.1);
                    if !trailing_ad && !trailing_silence {
                        tail_spk = (last.speaker.clone(), last.speaker_slug.clone());
                    }
                }
                tail_active_slugs = non_ad_transcripts
                    .iter()
                    .filter(|c| c.end >= total_dur - 20.0)
                    .filter_map(|c| c.speaker_slug.clone())
                    .collect();

                let iv_cues: Vec<_> = non_ad_transcripts
                    .iter()
                    .map(TranscriptCue::to_interval_cue)
                    .collect();
                let mut raw_actor_cuts = Vec::new();
                if !self.cfg.keep_actors.is_empty() {
                    let keep_slugs: HashSet<String> = self
                        .cfg
                        .keep_actors
                        .iter()
                        .map(|a| slugify_actor(a))
                        .collect();
                    let kcfg = KeepActorConfig {
                        total_dur,
                        bridge_gap_sec: self.cfg.keep_actor_gap,
                        solo_only: self.cfg.keep_actor_solo,
                        prev_ended_with_kept: prev.ended_with_kept,
                        ..Default::default()
                    };
                    let (cuts, _) = find_keep_actor_cut_intervals(&iv_cues, &keep_slugs, &kcfg);
                    raw_actor_cuts.extend(cuts);
                    let last_kept_end = non_ad_transcripts
                        .iter()
                        .filter(|c| {
                            c.speaker_slug
                                .as_ref()
                                .is_some_and(|sl| keep_slugs.contains(sl))
                        })
                        .map(|c| c.end)
                        .reduce(f64::max);
                    if let Some(lke) = last_kept_end {
                        let trailing_ad = ad_intervals.iter().any(|&(a_s, _, _)| a_s >= lke - 0.1);
                        let trailing_silence = metrics
                            .silences
                            .iter()
                            .any(|&(s_s, s_e, _)| s_e >= total_dur - 1.0 && s_s >= lke - 0.1);
                        tail_ended_with_kept = (total_dur - lke) <= self.cfg.keep_actor_gap
                            && !trailing_ad
                            && !trailing_silence;
                    }
                }
                if !self.cfg.cut_actors.is_empty() {
                    let cut_slugs: HashSet<String> = self
                        .cfg
                        .cut_actors
                        .iter()
                        .map(|a| slugify_actor(a))
                        .collect();
                    let ccfg = CutActorConfig {
                        total_dur,
                        merge_gap_sec: self.cfg.speaker_merge_gap,
                        ..Default::default()
                    };
                    let (cuts, _) = find_cut_actor_intervals(&iv_cues, &cut_slugs, &ccfg);
                    raw_actor_cuts.extend(cuts);
                }
                actor_cut_intervals = merge_intervals(raw_actor_cuts);
            } else {
                for c in &mut chunk_transcripts {
                    c.words = None;
                }
            }

            if self.cfg.cut_overlap
                && let Some(ref pcm) = metrics.audio_16k
                && let Some(ref ov_mtx) = self.overlap_model
                && let Ok(mut model) = ov_mtx.lock()
            {
                let spans: Vec<Span> = non_ad_transcripts
                    .iter()
                    .map(|c| Span::new(c.start, c.end))
                    .collect();
                if let Ok(cuts) = detect_overlaps(
                    &mut **model,
                    pcm,
                    total_dur,
                    Some(&spans),
                    &self.cfg.overlap_cfg,
                ) {
                    overlap_cut_intervals =
                        cuts.into_iter().map(|c| (c.start, c.end, c.dur)).collect();
                }
            }

            // Fast lossless archive paths when whole chunk is cut by actor or overlap
            if !actor_cut_intervals.is_empty() && ad_intervals.is_empty() {
                let any_kept = compute_kept_segments(&actor_cut_intervals, total_dur)
                    .into_iter()
                    .any(|(a, b)| (b - a) >= MIN_KEPT_AUDIO_SECONDS);
                if !any_kept {
                    let actor_dur = round1(actor_cut_intervals.iter().map(|x| x.2).sum());
                    self.archive_relocated(
                        target_chunk,
                        &self.cfg.dirs.actor_trim_dir,
                        "ACTOR_CUT",
                        &format!("whole-chunk cut-actor ({actor_dur:.1}s)"),
                        &chunk_transcripts,
                        &format_raw_srt(&chunk_transcripts),
                    )?;
                    self.record_state_event(
                        "LIVE_HOUSE",
                        &format!("[FEED STATE] Returned to LIVE_HOUSE after actor cut ({cname})"),
                        false,
                    );
                    self.update_tail(ChunkTailState {
                        end_dt: Some(chunk_end_dt),
                        ended_active: false,
                        last_speaker: tail_spk.0,
                        last_speaker_slug: tail_spk.1,
                        active_slugs: tail_active_slugs,
                        ended_with_kept: false,
                        session_centroids: tail_session_centroids,
                    });
                    return Ok(());
                }
            }
            if !overlap_cut_intervals.is_empty()
                && ad_intervals.is_empty()
                && actor_cut_intervals.is_empty()
            {
                let any_kept = compute_kept_segments(&overlap_cut_intervals, total_dur)
                    .into_iter()
                    .any(|(a, b)| (b - a) >= MIN_KEPT_AUDIO_SECONDS);
                if !any_kept {
                    let ov_dur = round1(overlap_cut_intervals.iter().map(|x| x.2).sum());
                    self.archive_relocated(
                        target_chunk,
                        &self.cfg.dirs.trim_dir,
                        "OVERLAP_CUT",
                        &format!("whole-chunk overlap ({ov_dur:.1}s)"),
                        &chunk_transcripts,
                        &format_raw_srt(&chunk_transcripts),
                    )?;
                    self.record_state_event(
                        "LIVE_HOUSE",
                        &format!("[FEED STATE] Returned to LIVE_HOUSE after overlap cut ({cname})"),
                        false,
                    );
                    self.update_tail(ChunkTailState {
                        end_dt: Some(chunk_end_dt),
                        ended_active: false,
                        last_speaker: tail_spk.0,
                        last_speaker_slug: tail_spk.1,
                        active_slugs: tail_active_slugs,
                        ended_with_kept: false,
                        session_centroids: tail_session_centroids,
                    });
                    return Ok(());
                }
            }

            let mut cut_intervals = Vec::new();
            cut_intervals.extend_from_slice(&ad_intervals);
            cut_intervals.extend_from_slice(&actor_cut_intervals);
            cut_intervals.extend_from_slice(&overlap_cut_intervals);

            let mut should_trim_mute = false;
            let mut precomputed_filler: Option<FillerProbeResult> = None;
            let mut trim_reason = String::new();
            let mut filler_cuts = Vec::new();

            if self.cfg.no_mute {
                let mut mute_parts = Vec::new();
                let nm_silences: Vec<_> = metrics
                    .all_silences
                    .iter()
                    .copied()
                    .filter(|s| s.2 >= NO_MUTE_MIN_SILENCE_SECONDS)
                    .collect();
                if !nm_silences.is_empty() {
                    should_trim_mute = true;
                    let s_dur: f64 = nm_silences.iter().map(|s| s.2).sum();
                    mute_parts.push(format!("no-mute ({s_dur:.1}s silence)"));
                    cut_intervals.extend_from_slice(&nm_silences);
                }
                let (f_iv, has_t) = detect_filler_cam_intervals(
                    target_chunk,
                    &self.cfg.filler_dir,
                    total_dur,
                    FILLER_CAM_P60_THRESHOLD,
                );
                precomputed_filler = Some((f_iv.clone(), has_t));
                if has_t && !f_iv.is_empty() {
                    filler_cuts = filter_filler_cuts_for_silences(
                        &f_iv,
                        &nm_silences,
                        &non_ad_transcripts,
                        false,
                    );
                    if !filler_cuts.is_empty() {
                        should_trim_mute = true;
                        let f_dur: f64 = filler_cuts.iter().map(|x| x.2).sum();
                        mute_parts.push(format!("filler cam {f_dur:.1}s"));
                        cut_intervals.extend_from_slice(&filler_cuts);
                    }
                }
                trim_reason = mute_parts.join(" + ");
            } else if !metrics.silences.is_empty() {
                let (f_iv, has_t) = detect_filler_cam_intervals(
                    target_chunk,
                    &self.cfg.filler_dir,
                    total_dur,
                    FILLER_CAM_P60_THRESHOLD,
                );
                precomputed_filler = Some((f_iv.clone(), has_t));
                if has_t {
                    filler_cuts = filter_filler_cuts_for_silences(
                        &f_iv,
                        &metrics.silences,
                        &non_ad_transcripts,
                        true,
                    );
                    if !filler_cuts.is_empty() {
                        should_trim_mute = true;
                        let f_dur: f64 = filler_cuts.iter().map(|x| x.2).sum();
                        trim_reason = format!("filler cam {f_dur:.1}s");
                        cut_intervals.extend_from_slice(&filler_cuts);
                    }
                } else {
                    let (trim_ok, reason) = should_trim_mute_intervals(&metrics.silences);
                    if trim_ok {
                        should_trim_mute = true;
                        trim_reason = reason;
                        cut_intervals.extend(shrink_mute_cuts_for_reactions(
                            &metrics.silences,
                            total_dur,
                            MUTE_ONSET_KEEP_SECONDS,
                            MUTE_RESUME_KEEP_SECONDS,
                            prev.ended_active,
                        ));
                    }
                }
            }

            final_cues = non_ad_transcripts.clone();
            final_srt = format_raw_srt(&final_cues);

            if !cut_intervals.is_empty() {
                let kept_segments: Vec<(f64, f64)> =
                    compute_kept_segments(&cut_intervals, total_dur)
                        .into_iter()
                        .filter(|&(a, b)| (b - a) >= MIN_KEPT_AUDIO_SECONDS)
                        .collect();
                let kept_total: f64 = kept_segments.iter().map(|&(a, b)| b - a).sum();
                let (remapped, remapped_srt) = if !kept_segments.is_empty() {
                    remap_transcripts_to_kept_segments(
                        &non_ad_transcripts,
                        &kept_segments,
                        chunk_start_dt,
                        total_dur,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };

                if remapped.is_empty() || kept_total < MIN_KEPT_AUDIO_SECONDS {
                    // Pure actor/overlap cut on active (non-muted) chunk archives directly
                    if (!actor_cut_intervals.is_empty() || !overlap_cut_intervals.is_empty())
                        && ad_intervals.is_empty()
                        && filler_cuts.is_empty()
                        && metrics.silences.is_empty()
                    {
                        let pure_actor =
                            !actor_cut_intervals.is_empty() && overlap_cut_intervals.is_empty();
                        let dest = if pure_actor {
                            &self.cfg.dirs.actor_trim_dir
                        } else {
                            &self.cfg.dirs.trim_dir
                        };
                        let state_name = if pure_actor {
                            "ACTOR_CUT"
                        } else {
                            "OVERLAP_CUT"
                        };
                        self.archive_relocated(
                            target_chunk,
                            dest,
                            state_name,
                            "cuts removed all surviving speech",
                            &chunk_transcripts,
                            &format_raw_srt(&chunk_transcripts),
                        )?;
                        self.record_state_event(
                            "LIVE_HOUSE",
                            &format!(
                                "[FEED STATE] Returned to LIVE_HOUSE after {} ({cname})",
                                if pure_actor { "actor cut" } else { "overlap cut" }
                            ),
                            false,
                        );
                        self.update_tail(ChunkTailState {
                            end_dt: Some(chunk_end_dt),
                            ended_active: false,
                            last_speaker: tail_spk.0,
                            last_speaker_slug: tail_spk.1,
                            active_slugs: tail_active_slugs,
                            ended_with_kept: false,
                            session_centroids: tail_session_centroids,
                        });
                        return Ok(());
                    }

                    let mut reason_parts = Vec::new();
                    if !ad_intervals.is_empty() {
                        let d: f64 = ad_intervals.iter().map(|x| x.2).sum();
                        reason_parts.push(format!("{d:.1}s ad"));
                    }
                    if !actor_cut_intervals.is_empty() {
                        let d: f64 = actor_cut_intervals.iter().map(|x| x.2).sum();
                        reason_parts.push(format!("{d:.1}s cut-actor"));
                    }
                    if !overlap_cut_intervals.is_empty() {
                        let d: f64 = overlap_cut_intervals.iter().map(|x| x.2).sum();
                        reason_parts.push(format!("{d:.1}s overlap"));
                    }
                    if !filler_cuts.is_empty() || should_trim_mute {
                        reason_parts.push(trim_reason.clone());
                    }
                    let fallback_reason = if reason_parts.is_empty() {
                        "cuts removed all surviving speech".to_string()
                    } else {
                        format!("{} (no surviving speech lines)", reason_parts.join(" + "))
                    };
                    match self.keep_or_trim_muted_chunk(MutedChunkCtx {
                        target_chunk,
                        cname: &cname,
                        stem: &stem,
                        chunk_start_dt,
                        chunk_end_dt,
                        total_dur,
                        reason_label: &fallback_reason,
                        chunk_silences: &metrics.silences,
                        chunk_transcripts: &chunk_transcripts,
                        ad_cuts: &ad_intervals,
                        actor_cuts: &actor_cut_intervals,
                        overlap_cuts: &overlap_cut_intervals,
                        precomputed_filler,
                        tail_spk: tail_spk.clone(),
                    })? {
                        MutedOutcome::Relocated => return Ok(()),
                        MutedOutcome::KeepPlaceholder {
                            cues,
                            srt_lines,
                            event,
                            kept_segments,
                        } => {
                            final_cues = cues;
                            final_srt = srt_lines;
                            final_kept_segments = kept_segments;
                            non_ad_transcripts = final_cues.clone();
                            event_item = event;
                        }
                    }
                } else {
                    let has_ad = !ad_intervals.is_empty();
                    let has_actor = !actor_cut_intervals.is_empty();
                    let has_overlap = !overlap_cut_intervals.is_empty();
                    let has_mute = should_trim_mute;

                    let ad_only = has_ad && !has_mute && !has_actor && !has_overlap;
                    let actor_only = has_actor && !has_ad && !has_mute && !has_overlap;
                    let dest_dir = if ad_only {
                        &self.cfg.dirs.ad_trim_dir
                    } else if actor_only {
                        &self.cfg.dirs.actor_trim_dir
                    } else {
                        &self.cfg.dirs.trim_dir
                    };
                    let state_label = if ad_only {
                        "AD BREAK / CARD"
                    } else if actor_only {
                        "ACTOR_CUT"
                    } else if !filler_cuts.is_empty() {
                        "FISH_CAM"
                    } else if has_mute {
                        "MUTE"
                    } else if has_overlap {
                        "OVERLAP_CUT"
                    } else {
                        "ACTOR_CUT"
                    };

                    let mut detail_parts = Vec::new();
                    if has_ad {
                        let d: f64 = ad_intervals.iter().map(|x| x.2).sum();
                        detail_parts.push(format!("{d:.1}s ad"));
                    }
                    if has_actor {
                        let d: f64 = actor_cut_intervals.iter().map(|x| x.2).sum();
                        detail_parts.push(format!("{d:.1}s cut-actor"));
                    }
                    if has_overlap {
                        let d: f64 = overlap_cut_intervals.iter().map(|x| x.2).sum();
                        detail_parts.push(format!("{d:.1}s overlap"));
                    }
                    if has_mute && !trim_reason.is_empty() {
                        detail_parts.push(trim_reason.clone());
                    }
                    let detail = detail_parts.join(" + ");
                    self.record_state_event(
                        state_label,
                        &format!("[FEED STATE] Switched to {state_label} ({detail} in {cname})"),
                        true,
                    );

                    fs::create_dir_all(dest_dir)?;
                    let trimmed_tmp = target_chunk.with_file_name(format!("{stem}.trimmed.mp4"));
                    let slices: Vec<MediaSlice> = kept_segments
                        .iter()
                        .map(|&(a, b)| MediaSlice::new(target_chunk, a, b - a))
                        .collect();
                    let enc_opts = EncodeOptions {
                        label: "Trim".into(),
                        audio_fade_sec: 0.015,
                        ..Default::default()
                    };
                    let ok = encode_and_concat_slices(&slices, &trimmed_tmp, &enc_opts);
                    if !ok || !fs::metadata(&trimmed_tmp).is_ok_and(|m| m.is_file() && m.len() > 0)
                    {
                        let _ = fs::remove_file(&trimmed_tmp);
                        bail!(
                            "NVENC trim failed for {cname}; original chunk preserved in segments/"
                        );
                    }

                    let archive_mp4 = dest_dir.join(&cname);
                    fs::rename(target_chunk, &archive_mp4)?;
                    if let Err(e) = fs::rename(&trimmed_tmp, target_chunk) {
                        let _ = fs::rename(&archive_mp4, target_chunk);
                        let _ = fs::remove_file(&trimmed_tmp);
                        return Err(e.into());
                    }

                    let silences_saved: &[(f64, f64, f64)] = if should_trim_mute {
                        &metrics.silences
                    } else {
                        &[]
                    };
                    atomic_write_text(
                        &dest_dir.join(format!("{stem}.json")),
                        &serde_json::to_string_pretty(&json!({
                            "chunk": cname,
                            "total_duration": round3(total_dur),
                            "ad_intervals": ad_intervals,
                            "actor_cut_intervals": actor_cut_intervals,
                            "overlap_cut_intervals": overlap_cut_intervals,
                            "silences": silences_saved,
                            "filler_intervals": filler_cuts,
                            "kept_segments": kept_segments,
                            "original_transcripts": chunk_transcripts,
                        }))?,
                    )?;
                    atomic_write_text(
                        &dest_dir.join(format!("{stem}.srt")),
                        &format_raw_srt(&chunk_transcripts).join("\n"),
                    )?;

                    let mut tag_parts = Vec::new();
                    if has_mute {
                        tag_parts.push(if filler_cuts.is_empty() {
                            "MUTE"
                        } else {
                            "FILLER"
                        });
                    }
                    if has_ad {
                        tag_parts.push("AD");
                    }
                    if has_actor {
                        tag_parts.push("ACTOR");
                    }
                    if has_overlap {
                        tag_parts.push("OVERLAP");
                    }
                    let tag = format!("{} TRIM", tag_parts.join("+"));
                    let dest_name = dest_dir
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("trim");
                    let msg = format!(
                        "[{tag}] Archived full {cname} to {dest_name}/ ({detail}); kept {} part(s)",
                        kept_segments.len()
                    );
                    event_item = Some(self.record_state_event("LIVE_HOUSE", &msg, false));
                    println!("[Processor] {msg}");

                    final_cues = remapped;
                    final_srt = remapped_srt;
                    final_kept_segments = kept_segments;
                }
            }
        }

        // 5. Commit final sidecars with cumulative stats + mute/event records
        let srt_path = self.cfg.dirs.chunk_dir.join(format!("{stem}.srt"));
        let json_path = self.cfg.dirs.chunk_dir.join(format!("{stem}.json"));
        atomic_write_text(&srt_path, &final_srt.join("\n"))?;

        let swears = if skip_trim_steps {
            0
        } else {
            final_cues
                .iter()
                .filter(|c| swear_re().is_match(&c.text))
                .count()
        };
        let dramas = if skip_trim_steps {
            0
        } else {
            final_cues
                .iter()
                .filter(|c| drama_re().is_match(&c.text))
                .count()
        };
        let stats_snapshot = if let Ok(mut st) = self.stats.lock() {
            if matches!(
                st.active_state.as_str(),
                "FISH_CAM" | "AD BREAK / CARD" | "MUTE" | "ACTOR_CUT" | "OVERLAP_CUT"
            ) {
                st.active_state = "LIVE_HOUSE".to_string();
            }
            st.processed += 1;
            st.swear_count += swears;
            st.drama_count += dramas;
            st.clone()
        } else {
            TrimmerStats::default()
        };
        if let Ok(mut r) = self.recent_texts.lock() {
            let take_from = final_cues.len().saturating_sub(3);
            for c in &final_cues[take_from..] {
                let txt = c.text.trim();
                if !txt.is_empty() {
                    if r.len() == 3 {
                        r.pop_front();
                    }
                    r.push_back(txt.to_string());
                }
            }
        }

        let mut meta = json!({
            "chunk": cname,
            "stats": stats_snapshot,
            "transcripts": final_cues,
        });
        if !final_kept_segments.is_empty() {
            meta["kept_segments"] = json!(final_kept_segments);
        }
        if let Some(ev) = event_item {
            meta["new_event"] = ev;
        }
        if !chunk_mute_items.is_empty() {
            if let Some(last_m) = chunk_mute_items.last().cloned() {
                meta["new_mute"] = last_m;
            }
            meta["new_mutes"] = Value::Array(chunk_mute_items);
        }
        atomic_write_text(&json_path, &serde_json::to_string_pretty(&meta)?)?;

        if self.cfg.burn {
            let out_burned = self.cfg.dirs.burned_dir.join(&cname);
            let _ = burn_chunk(target_chunk, &srt_path, &out_burned, 21, "p1")?;
        }

        let ended_in_silence = metrics.silences.iter().any(|&(_, se, _)| se >= total_dur - 1.0);
        let ended_in_ad = ad_intervals.iter().any(|&(_, ae, _)| ae >= total_dur - 1.0);
        let ended_in_actor = actor_cut_intervals
            .iter()
            .any(|&(_, ce, _)| ce >= total_dur - 1.0);
        let ended_in_overlap = overlap_cut_intervals
            .iter()
            .any(|&(_, oe, _)| oe >= total_dur - 1.0);
        let tail_has_audio = metrics
            .rms_sec_db
            .iter()
            .rev()
            .take(2)
            .any(|&db| db > SILENCE_NOISE_DB);
        let ended_active = !skip_trim_steps
            && !non_ad_transcripts.is_empty()
            && tail_has_audio
            && !ended_in_silence
            && !ended_in_ad
            && !ended_in_actor
            && !ended_in_overlap;

        self.update_tail(ChunkTailState {
            end_dt: Some(chunk_end_dt),
            ended_active,
            last_speaker: tail_spk.0,
            last_speaker_slug: tail_spk.1,
            active_slugs: tail_active_slugs,
            ended_with_kept: tail_ended_with_kept,
            session_centroids: tail_session_centroids,
        });

        Ok(())
    }

    /// Merges closed chunks in strict chronological order into `bb/` (copy or hybrid NVENC) atomically.
    pub fn merge_available_batches(&self, flush_partial: bool) -> Result<Vec<PathBuf>> {
        let Some(batch_size) = self.cfg.merge_batch_size else {
            return Ok(Vec::new());
        };
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let manifest_path = self.cfg.dirs.merged_dir.join(".merged_plain_chunks.json");
        let mut already_merged: HashSet<String> = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
            .map(|v| v.into_iter().collect())
            .unwrap_or_default();

        let source_dir = if self.cfg.burn {
            &self.cfg.dirs.burned_dir
        } else {
            &self.cfg.dirs.chunk_dir
        };
        let rx = chunk_name_regex();
        let mut candidates: Vec<PathBuf> = fs::read_dir(source_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| rx.is_match(n) && (self.cfg.burn || !already_merged.contains(n)))
                    && fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0)
            })
            .collect();
        candidates.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        let mut merged_files = Vec::new();
        let mut cursor = 0usize;
        let mut seq = 0usize;

        while cursor < candidates.len() {
            let first = &candidates[cursor];
            let first_res = probe_stream_signature_cached(first)
                .and_then(|s| s.video)
                .and_then(|v| Some((v.width?, v.height?)));
            let mut batch = vec![first.clone()];
            let mut res_changed = false;

            for cand in candidates.iter().skip(cursor + 1).take(batch_size - 1) {
                let res = probe_stream_signature_cached(cand)
                    .and_then(|s| s.video)
                    .and_then(|v| Some((v.width?, v.height?)));
                if !self.cfg.allow_mixed_res
                    && first_res.is_some()
                    && res.is_some()
                    && res != first_res
                {
                    res_changed = true;
                    break;
                }
                batch.push(cand.clone());
            }

            if batch.len() < batch_size && !res_changed && !flush_partial {
                break;
            }
            cursor += batch.len();
            seq += 1;

            let uniform = batch_specs_copy_compatible(&batch)
                && batch.iter().all(|p| {
                    let d = probe_keyframe_deltas_cached(p);
                    d.iter()
                        .copied()
                        .reduce(f64::max)
                        .is_some_and(|mx| mx <= MAX_COPY_KEYFRAME_DELTA_SEC)
                });
            let audio_rate = probe_audio_sample_rate(&batch[0], 48_000);
            fs::create_dir_all(&self.cfg.dirs.merged_dir)?;
            let stamp = format!("{}_{seq:03}", Local::now().format("%Y%m%d_%H%M%S"));
            let prefix = if self.cfg.burn {
                "burned_batch"
            } else {
                "plain_batch"
            };
            let out_mp4 = self
                .cfg
                .dirs
                .merged_dir
                .join(format!("{prefix}{}_{stamp}.mp4", batch.len()));
            let tmp_mp4 = self
                .cfg
                .dirs
                .merged_dir
                .join(format!("{prefix}{}_{stamp}.tmp.mp4", batch.len()));
            let meta_path = source_dir.join(format!("batch{}_{stamp}.ffmeta", batch.len()));

            let slices: Vec<MediaSlice> = batch
                .iter()
                .map(|p| MediaSlice {
                    src_mp4: p.clone(),
                    start_sec: 0.0,
                    duration_sec: probe_media_duration_cached(p, 60.0),
                    label: parse_chunk_start_dt(p).format("%H:%M:%S").to_string(),
                    section: String::new(),
                })
                .collect();
            build_ffmeta_chapters(&slices, &meta_path)?;

            let ok = if uniform {
                concat_files_copy(
                    &batch,
                    &tmp_mp4,
                    Some(&meta_path),
                    batch.len() > 1,
                    audio_rate,
                    300,
                    "Merge Copy",
                )
            } else {
                let enc_opts = EncodeOptions {
                    label: "Merge Hybrid".into(),
                    meta_path: Some(meta_path.clone()),
                    sync_audio: true,
                    ..Default::default()
                };
                encode_and_concat_hybrid(&slices, &tmp_mp4, &enc_opts).0
            };
            let _ = fs::remove_file(&meta_path);

            if !ok || !fs::metadata(&tmp_mp4).is_ok_and(|m| m.is_file() && m.len() > 0) {
                let _ = fs::remove_file(&tmp_mp4);
                continue;
            }
            fs::rename(&tmp_mp4, &out_mp4)?;

            if !self.cfg.burn {
                let srt_out = out_mp4.with_extension("srt");
                if build_concat_srt(&slices, &srt_out, &self.cfg.dirs, 0.20).unwrap_or(0) == 0 {
                    let _ = fs::remove_file(&srt_out);
                }
                for p in &batch {
                    if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                        already_merged.insert(n.to_string());
                    }
                }
                let mut sorted: Vec<String> = already_merged.iter().cloned().collect();
                sorted.sort();
                atomic_write_text(&manifest_path, &serde_json::to_string_pretty(&sorted)?)?;
            } else {
                for p in &batch {
                    let _ = fs::remove_file(p);
                }
            }
            merged_files.push(out_mp4);
        }

        Ok(merged_files)
    }
}