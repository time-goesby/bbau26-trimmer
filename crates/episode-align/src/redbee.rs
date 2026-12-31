use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use chrono::Local;
use regex::Regex;
use speaker_id::{
    IdentifyOptions, SpeakerIdentifier, TranscriptCue, decode_pcm_16k, default_voiceprints_dir,
};
use text_match::{fuzzy_score, normalize_text};
use trimmer::transcribe::{
    NativeWhisperConfig, NativeWhisperTranscriber, TranscribeOptions, Transcriber,
    build_whisper_initial_prompt, extract_tight_cues,
};

use crate::{
    EpisodeCue, EpisodeScene, EpisodeSidecar, clean_abs_path, fmt_hms, fmt_srt_ts, parse_srt_file,
    probe_duration_safe, resolve_ffmpeg_ingest_bin, round2, round3, tokenize, welcome_back_re,
};

const EPISODE_WINDOW_SEC: f64 = 90.0;
const EPISODE_WINDOW_SEARCH_RADIUS_SEC: f64 = 8.0;

fn html_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap())
}

fn sdh_paren_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\(([^)]{1,60})\)").unwrap())
}

fn leading_ellipsis_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\.\.+\s*").unwrap())
}

fn redbee_speaker_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(BIG BROTHER|BB|ANNOUNCER|NARRATOR|AUDIENCE|HOUSEMATES|ALL|OTHERS|MAN(?:\s*\d+)?|WOMAN(?:\s*\d+)?|HOUSEMATE|[A-Z][A-Za-z]{2,14})\s*:\s*(.*)$",
        )
        .unwrap()
    })
}

fn bb_spoken_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(?:this is big brother|housemates[,.])").unwrap())
}

fn recap_start_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:previously on big brother|last night on big brother)\b").unwrap()
    })
}

fn tonight_pivot_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^\s*tonight\b").unwrap())
}

fn outro_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:captions by red bee|tune in tomorrow|see you tomorrow|next time on|that's tonight's show done|keep watching for|watch the live stream now)\b",
        )
        .unwrap()
    })
}

fn ad_outro_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:after the break|don't go anywhere|all will be revealed)\b").unwrap()
    })
}

fn day_rollover_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:it's a new day|good morning|time for all housemates.*wake up|housemates,\s*good\s*night|goodnight,\s*housemates|day one done)\b",
        )
        .unwrap()
    })
}

fn stage_clue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:welcome to big brother|live audience|mel tracina|give it up for|please welcome|say hello to|welcome (?:him|her) into the house|on stage)\b",
        )
        .unwrap()
    })
}

fn to_title_case(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => {
                    let head: String = first.to_uppercase().collect();
                    let tail = chars.as_str().to_lowercase();
                    format!("{head}{tail}")
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn write_srt_cues(cues: &[(f64, f64, String)], out_path: &Path) -> Result<usize> {
    let mut lines = Vec::new();
    let mut idx = 0usize;
    for (s, e, txt) in cues {
        let clean = txt.trim();
        if clean.is_empty() || e <= s {
            continue;
        }
        idx += 1;
        lines.push(idx.to_string());
        lines.push(format!("{} --> {}", fmt_srt_ts(*s), fmt_srt_ts(*e)));
        lines.push(clean.to_string());
        lines.push(String::new());
    }
    fs::write(out_path, lines.join("\n"))
        .with_context(|| format!("failed to write SRT {}", out_path.display()))?;
    Ok(idx)
}

pub fn parse_redbee_srt(srt_path: &Path) -> Result<Vec<EpisodeCue>> {
    let raw_cues = parse_srt_file(srt_path)?;
    let mut cues = Vec::with_capacity(raw_cues.len());

    for (idx, (s, e, raw_txt)) in raw_cues.into_iter().enumerate() {
        let txt = raw_txt.replace('¤', "$");
        let txt = html_tag_re().replace_all(&txt, "");
        let sdh_tags: Vec<String> = sdh_paren_re()
            .captures_iter(&txt)
            .map(|c| c[1].trim().to_uppercase())
            .collect();

        let stripped = sdh_paren_re().replace_all(&txt, " ");
        let squashed = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut no_sdh = leading_ellipsis_re()
            .replace(&squashed, "")
            .trim()
            .to_string();

        let mut rb_speaker: Option<String> = None;
        if let Some(caps) = redbee_speaker_re().captures(&no_sdh) {
            let cand_sp = caps[1].trim();
            let rest = caps[2].trim().to_string();
            let is_all_upper = cand_sp
                .chars()
                .all(|ch| !ch.is_alphabetic() || ch.is_uppercase());
            let low = cand_sp.to_lowercase();
            if is_all_upper || matches!(low.as_str(), "big brother" | "bb" | "announcer" | "narrator")
            {
                rb_speaker = Some(if cand_sp.eq_ignore_ascii_case("BB") {
                    "Big Brother".to_string()
                } else {
                    to_title_case(cand_sp)
                });
                no_sdh = rest;
            }
        }

        let rb_low = rb_speaker.as_deref().unwrap_or("").to_lowercase();
        let is_narrator = matches!(rb_low.as_str(), "announcer" | "narrator");
        let is_big_brother =
            matches!(rb_low.as_str(), "big brother" | "bb") || bb_spoken_re().is_match(&no_sdh);

        let stage_sdh = sdh_tags.iter().any(|tag| {
            tag.contains("CHEER") || tag.contains("APPLAUSE") || tag.contains("AUDIENCE")
        });
        let is_stage_hint = stage_sdh
            || rb_speaker.as_deref() == Some("Audience")
            || stage_clue_re().is_match(&no_sdh);
        let is_day_marker = day_rollover_re().is_match(&no_sdh);
        let is_sdh_only = no_sdh.is_empty();

        cues.push(EpisodeCue {
            idx,
            start: round3(s),
            end: round3(e),
            text: no_sdh,
            speaker: None,
            redbee_speaker: rb_speaker,
            sdh_tags,
            is_sdh_only,
            is_narrator,
            is_big_brother,
            is_recap: false,
            is_outro: false,
            is_ad_replay: false,
            is_stage_hint,
            is_day_marker,
        });
    }

    if cues.is_empty() {
        return Ok(cues);
    }
	
	// 0. Propagate announcer/narrator tag across immediate Red Bee continuation cues
    for i in 1..cues.len() {
        if cues[i - 1].is_narrator
            && cues[i].redbee_speaker.is_none()
            && !cues[i].is_sdh_only
            && (cues[i].start - cues[i - 1].end) <= 1.5
        {
            let t = cues[i].text.trim();
            let low = t.to_lowercase();
            let continues = t.starts_with("..")
                || t.chars().next().is_some_and(char::is_lowercase)
                || low.starts_with("however,")
                || low.starts_with("in the ")
                || low.starts_with("that ")
                || low.starts_with("with ");
            if continues {
                cues[i].is_narrator = true;
            }
        }
    }

    // 1. Opening recap / "Tonight..." teaser wrapper
    let mut recap_seen = false;
    let mut tonight_seen = false;
    let mut recap_end_idx: Option<usize> = None;
    for i in 0..cues.len() {
        if cues[i].start > 210.0 {
            break;
        }
        if recap_start_re().is_match(&cues[i].text) {
            recap_seen = true;
        }
        if tonight_pivot_re().is_match(&cues[i].text) {
            tonight_seen = true;
        }
        if (recap_seen || tonight_seen)
            && i + 1 < cues.len()
            && (cues[i + 1].start - cues[i].end) >= 8.0
        {
            recap_end_idx = Some(i);
            break;
        }
    }
    if let Some(end_idx) = recap_end_idx {
        for cue in &mut cues[..=end_idx] {
            cue.is_recap = true;
        }
    }

    // 2. End-of-episode outro / caption credit
    let scan_lo = cues.len().saturating_sub(25);
    for i in (scan_lo..cues.len()).rev() {
        if outro_re().is_match(&cues[i].text)
            || cues[i].sdh_tags.iter().any(|tag| outro_re().is_match(tag))
        {
            for cue in &mut cues[i..] {
                cue.is_outro = true;
            }
            break;
        }
    }

    // 3. Post-ad-break cliffhanger replays
    for i in 0..cues.len().saturating_sub(1) {
        let gap = cues[i + 1].start - cues[i].end;
        if gap < 8.0 {
            continue;
        }
        let pre_lo = i.saturating_sub(25);
        let pre_norms: Vec<String> = cues[pre_lo..=i]
            .iter()
            .filter(|c| !c.is_sdh_only && tokenize(&c.text).len() >= 4)
            .map(|c| normalize_text(&c.text))
            .collect();

        let post_start = i + 1;
        let post_hi = (post_start + 30).min(cues.len());
        let post_t0 = cues[post_start].start;
        let post_cues: Vec<(usize, String, usize)> = cues[post_start..post_hi]
            .iter()
            .filter(|c| (c.start - post_t0) <= 65.0 && !c.is_sdh_only)
            .filter_map(|c| {
                let toks = tokenize(&c.text);
                (toks.len() >= 4).then(|| (c.idx, toks.join(" "), toks.len()))
            })
            .collect();

        if !pre_norms.is_empty() && !post_cues.is_empty() {
            let mut matched_post: Vec<(usize, usize)> = Vec::new();
            for (pc_idx, p_norm, n_words) in post_cues {
                let best = pre_norms
                    .iter()
                    .map(|bn| fuzzy_score(&p_norm, bn))
                    .fold(0.0_f64, f64::max);
                if best >= 84.0 {
                    matched_post.push((pc_idx, n_words));
                }
            }

            let total_words: usize = matched_post.iter().map(|(_, w)| *w).sum();
            if matched_post.len() >= 3 && total_words >= 15 {
                let mut rep_s = matched_post[0].0;
                if (cues[rep_s].start - post_t0) <= 10.0 {
                    rep_s = post_start;
                }
                let rep_e = matched_post[matched_post.len() - 1].0;
                if (cues[rep_e].end - cues[rep_s].start) <= 45.0 {
                    for cue in &mut cues[rep_s..=rep_e] {
                        cue.is_ad_replay = true;
                    }
                }
            }
        }

        let outro_lo = i.saturating_sub(4);
        for cue in &mut cues[outro_lo..=i] {
            if ad_outro_re().is_match(&cue.text) {
                cue.is_outro = true;
            }
        }
    }

    Ok(cues)
}

pub fn fuse_whisper_and_redbee(
    mut whisper_cues: Vec<EpisodeCue>,
    redbee_cues: &[EpisodeCue],
    attach_pad_sec: f64,
) -> Vec<EpisodeCue> {
    if whisper_cues.is_empty() {
        return redbee_cues.to_vec();
    }
    if redbee_cues.is_empty() {
        return whisper_cues;
    }

    for wc in &mut whisper_cues {
        let overlapping: Vec<&EpisodeCue> = redbee_cues
            .iter()
            .filter(|rc| {
                rc.end >= (wc.start - attach_pad_sec) && rc.start <= (wc.end + attach_pad_sec)
            })
            .collect();
        if overlapping.is_empty() {
            continue;
        }

        let wc_norm = normalize_text(&wc.text);
        let best_rc = overlapping
            .iter()
            .copied()
            .max_by(|a, b| {
                let score = |rc: &EpisodeCue| {
                    let ov = (wc.end.min(rc.end) - wc.start.max(rc.start)).max(0.0);
                    ov * 20.0 + fuzzy_score(&wc_norm, &normalize_text(&rc.text))
                };
                score(a).total_cmp(&score(b))
            })
            .unwrap();

        wc.redbee_speaker = best_rc.redbee_speaker.clone();
        wc.sdh_tags = best_rc.sdh_tags.clone();
        wc.is_narrator = best_rc.is_narrator;
        wc.is_big_brother =
            wc.is_big_brother || best_rc.is_big_brother || bb_spoken_re().is_match(&wc.text);
        wc.is_recap = overlapping.iter().any(|rc| rc.is_recap);
        wc.is_outro = overlapping.iter().any(|rc| rc.is_outro);
        wc.is_ad_replay = overlapping.iter().any(|rc| rc.is_ad_replay);
        wc.is_stage_hint = overlapping.iter().any(|rc| rc.is_stage_hint);
        wc.is_day_marker =
            overlapping.iter().any(|rc| rc.is_day_marker) || day_rollover_re().is_match(&wc.text);

        if wc.speaker.is_none()
            && let Some(ref rb_spk) = best_rc.redbee_speaker
            && !matches!(
                rb_spk.to_lowercase().as_str(),
                "man" | "woman" | "all" | "housemates" | "others" | "audience"
            )
        {
            wc.speaker = Some(rb_spk.clone());
        }
    }

    whisper_cues
}

fn effective_silence_gap(t0: f64, t1: f64, sdh_spans: Option<&[[f64; 2]]>) -> f64 {
    let raw_gap = (t1 - t0).max(0.0);
    let Some(spans) = sdh_spans else {
        return raw_gap;
    };
    if spans.is_empty() || raw_gap <= 0.0 {
        return raw_gap;
    }

    let mut bridging: Vec<(f64, f64)> = spans
        .iter()
        .filter(|&&[s, e]| e > t0 && s < t1)
        .map(|&[s, e]| (t0.max(s), t1.min(e)))
        .collect();
    if bridging.is_empty() {
        return raw_gap;
    }
    bridging.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut cursor = t0;
    let mut max_sub = 0.0_f64;
    for (s, e) in bridging {
        if s > cursor {
            max_sub = max_sub.max(s - cursor);
        }
        cursor = cursor.max(e);
    }
    max_sub.max(t1 - cursor)
}

pub fn partition_episode_scenes(
    cues: &[EpisodeCue],
    black_breaks: &[[f64; 2]],
    ep_duration: f64,
    gap_split_sec: f64,
    sdh_spans: Option<&[[f64; 2]]>,
) -> Vec<EpisodeScene> {
    if cues.is_empty() {
        return Vec::new();
    }

    let has_black_between = |t0: f64, t1: f64| -> bool {
        black_breaks.iter().any(|&[bs, be]| bs <= t1 && be >= t0)
    };
    let is_wrapper = |c: &EpisodeCue| c.is_recap || c.is_outro || c.is_ad_replay;

    let mut groups: Vec<Vec<&EpisodeCue>> = vec![vec![&cues[0]]];
    for pair in cues.windows(2) {
        let (prev, cur) = (&pair[0], &pair[1]);
        let gap = cur.start - prev.end;
        let w_prev = is_wrapper(prev);
        let w_cur = is_wrapper(cur);

        let split = if w_prev != w_cur {
            true
        } else if !w_cur {
            let eff_gap = effective_silence_gap(prev.end, cur.start, sdh_spans);
            let recent_speakers: Vec<&str> = groups
                .last()
                .unwrap()
                .iter()
                .rev()
                .take(5)
                .filter_map(|c| c.speaker.as_deref().filter(|s| !s.is_empty()))
                .collect();
            let new_speaker_cut = black_breaks.is_empty()
                && eff_gap >= 4.5
                && cur
                    .speaker
                    .as_deref()
                    .is_some_and(|spk| !spk.is_empty() && !recent_speakers.contains(&spk));
            eff_gap >= gap_split_sec
                || new_speaker_cut
                || (gap >= 2.0 && has_black_between(prev.end - 0.5, cur.start + 0.5))
                || (cur.is_narrator && !prev.is_narrator && gap >= 1.8)
                || (welcome_back_re().is_match(&cur.text) && gap >= 3.0)
                || (cur.is_day_marker && gap >= 3.0)
        } else {
            false
        };

        if split {
            groups.push(vec![cur]);
        } else {
            groups.last_mut().unwrap().push(cur);
        }
    }

    // Merge tiny non-wrapper fragments (< 12s) into neighbors unless separated by a big break
    let mut merged_groups: Vec<Vec<&EpisodeCue>> = Vec::new();
    for grp in groups {
        let cur_wrap = is_wrapper(grp[0]);
        let dur = grp.last().unwrap().end - grp[0].start;
        if let Some(prev) = merged_groups.last_mut()
            && !cur_wrap
            && !is_wrapper(prev[0])
            && dur < 12.0
            && (grp[0].start - prev.last().unwrap().end) < 6.0
        {
            prev.extend(grp);
        } else {
            merged_groups.push(grp);
        }
    }

    let mut scenes: Vec<EpisodeScene> = Vec::with_capacity(merged_groups.len());
    for (idx, grp) in merged_groups.into_iter().enumerate() {
        let mut s_t = (grp[0].start - 0.25).max(0.0);
        let max_end = if ep_duration > 0.0 {
            ep_duration
        } else {
            grp.last().unwrap().end + 0.5
        };
        let e_t = (grp.last().unwrap().end + 0.35).min(max_end);

        if let Some(prev) = scenes.last_mut()
            && s_t < prev.end_sec
        {
            let mid = round3((prev.end_sec + grp[0].start) / 2.0);
            prev.end_sec = prev.end_sec.min(mid);
            s_t = s_t.max(mid);
        }

        let spoken: Vec<&EpisodeCue> = grp
            .iter()
            .copied()
            .filter(|c| !c.is_sdh_only && !c.text.is_empty())
            .collect();
        let speech_sec = round2(spoken.iter().map(|c| (c.end - c.start).max(0.0)).sum());
        let speakers: Vec<String> = spoken
            .iter()
            .filter_map(|c| c.speaker.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut flags = Vec::new();
        if grp.iter().any(|c| c.is_recap) {
            flags.push("recap".to_string());
        }
        if grp.iter().any(|c| c.is_ad_replay) {
            flags.push("ad_replay".to_string());
        }
        if grp.iter().any(|c| c.is_outro) {
            flags.push("outro".to_string());
        }
        if grp.iter().any(|c| c.is_day_marker) {
            flags.push("day_marker".to_string());
        }

        let day_hint = spoken.iter().find(|c| c.is_day_marker).and_then(|c| {
            let low = c.text.to_lowercase();
            if low.contains("morning") || low.contains("wake up") || low.contains("new day") {
                Some("morning".to_string())
            } else if low.contains("goodnight")
                || low.contains("good night")
                || low.contains("day one done")
            {
                Some("night".to_string())
            } else {
                None
            }
        });

        let kind = if is_wrapper(grp[0]) {
            "WRAPPER".to_string()
        } else {
            let stage_hits = grp.iter().filter(|c| c.is_stage_hint).count();
            let stage_ratio = stage_hits as f64 / grp.len().max(1) as f64;
            let bb_cues = spoken.iter().filter(|c| c.is_big_brother).count();
            let non_bb_speakers = speakers
                .iter()
                .filter(|sp| {
                    !matches!(
                        sp.to_lowercase().as_str(),
                        "big brother" | "narrator" | "announcer"
                    )
                })
                .count();
            if stage_ratio >= 0.25
                || grp
                    .iter()
                    .take(4)
                    .any(|c| welcome_back_re().is_match(&c.text))
            {
                "STAGE".to_string()
            } else if bb_cues >= 2 && non_bb_speakers <= 2 && (e_t - s_t) <= 240.0 {
                "DIARY_ROOM".to_string()
            } else {
                "HOUSE_SCENE".to_string()
            }
        };

        let mut preview_lines: Vec<&str> = spoken
            .iter()
            .filter(|c| !c.is_narrator)
            .take(2)
            .map(|c| c.text.as_str())
            .collect();
        if preview_lines.is_empty() {
            preview_lines = spoken.iter().take(2).map(|c| c.text.as_str()).collect();
        }
        let mut preview = preview_lines.join(" / ");
        if preview.chars().count() > 105 {
            let clipped: String = preview.chars().take(102).collect();
            preview = format!("{}...", clipped.trim_end());
        }

        let mut label = format!("{kind} ({}-{})", fmt_hms(s_t), fmt_hms(e_t));
        if !flags.is_empty() {
            label.push_str(&format!(" [{}]", flags.join("+")));
        }

        scenes.push(EpisodeScene {
            scene_id: idx + 1,
            start_sec: round3(s_t),
            end_sec: round3(e_t),
            kind,
            label,
            cue_indices: grp.iter().map(|c| c.idx).collect(),
            speech_sec,
            day_hint,
            speakers,
            preview,
            flags,
        });
    }

    scenes
}

#[derive(Debug, Clone)]
pub struct SidecarOptions {
    pub srt_only: bool,
    pub skip_blackdetect: bool,
    pub force_rebuild: bool,
    pub beam_size: usize,
    pub voiceprints_dir: PathBuf,
    pub whisper_model: Option<PathBuf>,
    pub silero_vad_onnx: Option<PathBuf>,
    pub whisper_cpu: bool,
    pub whisper_gpu_device: i32,
    pub whisper_flash_attn: bool,
    pub whisper_verbose: bool,
    pub wespeaker_onnx: Option<PathBuf>,
    pub speaker_min_sim: f64,
    pub speaker_margin: f64,
}

impl Default for SidecarOptions {
    fn default() -> Self {
        Self {
            srt_only: false,
            skip_blackdetect: false,
            force_rebuild: false,
            beam_size: 5,
            voiceprints_dir: default_voiceprints_dir(),
            whisper_model: None,
            silero_vad_onnx: None,
            whisper_cpu: false,
            whisper_gpu_device: 0,
            whisper_flash_attn: false,
            whisper_verbose: false,
            wespeaker_onnx: None,
            speaker_min_sim: 0.45,
            speaker_margin: 0.03,
        }
    }
}

pub fn parse_blackdetect_stderr(stderr: &str) -> Vec<[f64; 2]> {
    static BLACK_RE: OnceLock<Regex> = OnceLock::new();
    let rx = BLACK_RE.get_or_init(|| {
        Regex::new(r"black_start:([\d.]+)\s+black_end:([\d.]+)").unwrap()
    });
    let mut breaks = Vec::new();
    for line in stderr.lines() {
        if let Some(caps) = rx.captures(line)
            && let (Ok(s), Ok(e)) = (caps[1].parse::<f64>(), caps[2].parse::<f64>())
        {
            breaks.push([round3(s), round3(e)]);
        }
    }
    breaks
}

pub fn detect_black_breaks(video_path: &Path, min_black_sec: f64) -> Result<Vec<[f64; 2]>> {
    let fname = video_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("video");
    println!("[Video] Scanning black-frame ad/act breaks in {fname}...");

    let output = Command::new(resolve_ffmpeg_ingest_bin())
        .args(["-nostdin", "-hide_banner", "-i"])
        .arg(video_path)
        .args([
            "-vf",
            &format!("blackdetect=d={min_black_sec:.2}:pix_th=0.10"),
            "-an",
            "-f",
            "null",
            "-",
        ])
        .output()
        .with_context(|| {
            format!(
                "failed to launch ffmpeg blackdetect on {}",
                video_path.display()
            )
        })?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    let breaks = parse_blackdetect_stderr(&stderr);
    println!("[Video] Found {} black-frame break(s).", breaks.len());
    Ok(breaks)
}

fn resolve_model_file(explicit: Option<&Path>, candidates: &[&str]) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    let mut roots = vec![PathBuf::from("models")];
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push(dir.join("models"));
    }
    for root in &roots {
        for name in candidates {
            let cand = root.join(name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    roots[0].join(candidates[0])
}

/// Finds the quietest 200 ms RMS valley near `target_sec` so internal window cuts avoid mid-word splits.
fn find_quiet_split_point(audio_16k: &[f32], target_sec: f64, radius_sec: f64) -> f64 {
    let sr = 16_000.0_f64;
    let total_sec = audio_16k.len() as f64 / sr;
    let lo = (target_sec - radius_sec).max(0.0);
    let hi = (target_sec + radius_sec).min(total_sec);
    let win_samples = 3_200usize; // 200 ms
    let step_samples = 800usize; // 50 ms

    let start_idx = (lo * sr).round() as usize;
    let end_idx = (hi * sr).round() as usize;
    if end_idx <= start_idx + win_samples || end_idx > audio_16k.len() {
        return target_sec.clamp(0.0, total_sec);
    }

    let mut best_pos = target_sec.clamp(0.0, total_sec);
    let mut best_energy = f64::INFINITY;
    let mut idx = start_idx;
    while idx + win_samples <= end_idx {
        let energy: f64 = audio_16k[idx..idx + win_samples]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = (idx + win_samples / 2) as f64 / sr;
        }
        idx += step_samples;
    }
    best_pos
}

/// Splits an episode into `(win_start, win_end, reset_speaker_ctx)` windows using `black_breaks`
/// as act boundaries and quiet-valley cuts every ~90s to bound VRAM and DTW memory.
fn build_episode_windows(
    audio_16k: &[f32],
    black_breaks: &[[f64; 2]],
    max_window_sec: f64,
) -> Vec<(f64, f64, bool)> {
    let total_dur = audio_16k.len() as f64 / 16_000.0;
    if total_dur <= 0.0 {
        return Vec::new();
    }

    let mut act_cuts: Vec<f64> = Vec::new();
    for &[bs, be] in black_breaks {
        let mid = (bs + be) * 0.5;
        if mid > 5.0
            && mid < total_dur - 5.0
            && act_cuts.last().is_none_or(|&prev| mid - prev >= 5.0)
        {
            act_cuts.push(mid);
        }
    }

    let mut acts: Vec<(f64, f64, bool)> = Vec::new();
    let mut act_start = 0.0;
    for cut in act_cuts {
        acts.push((act_start, cut, act_start > 0.0));
        act_start = cut;
    }
    if total_dur - act_start > 0.5 {
        acts.push((act_start, total_dur, act_start > 0.0));
    }

    let mut windows = Vec::new();
    for (a_start, a_end, after_black) in acts {
        let mut cur = a_start;
        let mut first_in_act = true;
        while (a_end - cur) > (max_window_sec + 15.0) {
            let target = cur + max_window_sec;
            let split = find_quiet_split_point(audio_16k, target, EPISODE_WINDOW_SEARCH_RADIUS_SEC)
                .clamp(cur + 15.0, a_end - 15.0);
            windows.push((cur, split, first_in_act && after_black));
            cur = split;
            first_in_act = false;
        }
        if (a_end - cur) > 0.5 {
            windows.push((cur, a_end, first_in_act && after_black));
        }
    }
    windows
}

fn transcribe_and_tag_episode(
    video_path: &Path,
    black_breaks: &[[f64; 2]],
    opts: &SidecarOptions,
) -> Result<(Vec<EpisodeCue>, f64)> {
    let fname = video_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("episode");
    println!("[Sidecar] Decoding 16 kHz mono PCM from {fname}...");
    let audio_16k = decode_pcm_16k(video_path)?;
    let audio_dur = audio_16k.len() as f64 / 16_000.0;
    if audio_16k.len() < 400 {
        return Ok((Vec::new(), audio_dur));
    }

    let model_path = resolve_model_file(
        opts.whisper_model.as_deref(),
        &[
            "ggml-large-v3-turbo-q5_0.bin",
            "ggml-large-v3-turbo-q8_0.bin",
            "ggml-large-v3-turbo.bin",
        ],
    );
    let vad_path = resolve_model_file(opts.silero_vad_onnx.as_deref(), &["silero_vad.onnx"]);
    let whisper_cfg = NativeWhisperConfig {
        model_path,
        vad_model_path: Some(vad_path),
        use_gpu: !opts.whisper_cpu,
        gpu_device: opts.whisper_gpu_device,
        flash_attn: opts.whisper_flash_attn,
        verbose_logs: opts.whisper_verbose,
        ..Default::default()
    };
    let transcriber = NativeWhisperTranscriber::new(whisper_cfg);

    let onnx_override = opts.wespeaker_onnx.clone().or_else(|| {
        env::var("BBAU_WESPEAKER_ONNX")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    });
    let sid = SpeakerIdentifier::new(opts.voiceprints_dir.clone(), "english", onnx_override);
    let profiles = sid.load_profiles();
    let has_profiles = !profiles.is_empty();
    if has_profiles {
        println!(
            "[Sidecar] Speaker ID active ({} enrolled profiles in {}).",
            profiles.len(),
            opts.voiceprints_dir.display()
        );
    } else {
        eprintln!(
            "[Sidecar Warning] No voiceprints found in {}; running Whisper without speaker ID.",
            opts.voiceprints_dir.display()
        );
    }

    let prompt = build_whisper_initial_prompt(&opts.voiceprints_dir);
    let windows = build_episode_windows(&audio_16k, black_breaks, EPISODE_WINDOW_SEC);
    println!(
        "[Sidecar] Transcribing {} across {} window(s) (beam={})...",
        fmt_hms(audio_dur),
        windows.len(),
        opts.beam_size.max(1)
    );

    let mut all_cues: Vec<EpisodeCue> = Vec::new();
    let mut prev_tail_speaker: Option<String> = None;
    let mut prev_tail_slug: Option<String> = None;
    let mut prev_active_slugs: HashSet<String> = HashSet::new();
    let mut prev_session_centroids: HashMap<String, Vec<f32>> = HashMap::new();

    for (w_idx, &(win_start, win_end, reset_ctx)) in windows.iter().enumerate() {
        if reset_ctx {
            prev_tail_speaker = None;
            prev_tail_slug = None;
            prev_active_slugs.clear();
            prev_session_centroids.clear();
        }
        let i0 = ((win_start * 16_000.0).round() as usize).min(audio_16k.len());
        let i1 = ((win_end * 16_000.0).round() as usize)
            .min(audio_16k.len())
            .max(i0);
        if i1.saturating_sub(i0) < 400 {
            continue;
        }
        let win_pcm = &audio_16k[i0..i1];
        let win_dur = win_pcm.len() as f64 / 16_000.0;

        println!(
            "[Sidecar] Window {:>2}/{} ({}-{})...",
            w_idx + 1,
            windows.len(),
            fmt_hms(win_start),
            fmt_hms(win_end)
        );

        let raw_segs = transcriber.transcribe_with_options(
            video_path,
            &TranscribeOptions {
                beam_size: opts.beam_size.max(1),
                initial_prompt: &prompt,
                vad_filter: true,
                start_sec: Some(win_start),
                end_sec: Some(win_end),
                no_speech_thold: None,
                audio_16k: Some(&audio_16k),
            },
        )?;
        let tight = extract_tight_cues(&raw_segs, Some(&audio_16k));

        let mut local_cues: Vec<TranscriptCue> = Vec::new();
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

            let loc_s = round2((tc.start - win_start).clamp(0.0, win_dur));
            let loc_e = round2((tc.end - win_start).clamp(loc_s, win_dur));
            if loc_e <= loc_s {
                continue;
            }
            let local_words: Vec<(f64, f64, String)> = tc
                .words
                .into_iter()
                .map(|(ws, we, w)| {
                    let ls = (ws - win_start).clamp(loc_s, loc_e);
                    let le = (we - win_start).clamp(ls, loc_e);
                    (ls, le, w)
                })
                .collect();

            local_cues.push(TranscriptCue {
                time: None,
                start: loc_s,
                end: loc_e,
                text: tc.text,
                speaker: None,
                speaker_slug: None,
                speaker_sim: None,
                speaker_source: None,
                extra: BTreeMap::new(),
                words: (!local_words.is_empty()).then_some(local_words),
                emb: None,
            });
        }

        let tagged_cues = if has_profiles && !local_cues.is_empty() {
            let id_opts = IdentifyOptions {
                min_sim: opts.speaker_min_sim,
                margin: opts.speaker_margin,
                prev_tail_speaker: prev_tail_speaker.clone(),
                prev_tail_slug: prev_tail_slug.clone(),
                prev_active_slugs: prev_active_slugs.clone(),
                prev_session_centroids: prev_session_centroids.clone(),
                local_rescue: true,
            };
            let res = sid.identify_cues(win_pcm, local_cues, &id_opts);
            if let Some(last) = res.cues.last()
                && last.speaker.is_some()
                && last.speaker_slug.is_some()
                && (win_dur - last.end) <= 6.0
            {
                prev_tail_speaker = last.speaker.clone();
                prev_tail_slug = last.speaker_slug.clone();
            } else {
                prev_tail_speaker = None;
                prev_tail_slug = None;
            }
            prev_active_slugs = res
                .cues
                .iter()
                .filter(|c| c.end >= win_dur - 20.0)
                .filter_map(|c| c.speaker_slug.clone())
                .collect();
            prev_session_centroids = res.tail_session_centroids;
            res.cues
        } else {
            prev_tail_speaker = None;
            prev_tail_slug = None;
            prev_active_slugs.clear();
            prev_session_centroids.clear();
            local_cues
        };

        for c in tagged_cues {
            let abs_s = round3(win_start + c.start);
            let abs_e = round3((win_start + c.end).min(audio_dur));
            if abs_e <= abs_s {
                continue;
            }
            let spk_is_bb = c.speaker.as_deref().is_some_and(|s| {
                matches!(s.trim().to_ascii_lowercase().as_str(), "big brother" | "bb")
            });
            let is_big_brother = spk_is_bb || bb_spoken_re().is_match(&c.text);
            let is_day_marker = day_rollover_re().is_match(&c.text);

            all_cues.push(EpisodeCue {
                idx: all_cues.len(),
                start: abs_s,
                end: abs_e,
                text: c.text,
                speaker: c.speaker,
                redbee_speaker: None,
                sdh_tags: Vec::new(),
                is_sdh_only: false,
                is_narrator: false,
                is_big_brother,
                is_recap: false,
                is_outro: false,
                is_ad_replay: false,
                is_stage_hint: false,
                is_day_marker,
            });
        }
    }

    Ok((all_cues, audio_dur))
}

pub fn build_or_load_sidecar(
    ep_id: &str,
    video_path: Option<&Path>,
    srt_path: Option<&Path>,
    sidecar_path: &Path,
    opts: SidecarOptions,
) -> Result<EpisodeSidecar> {
    if sidecar_path.exists() && !opts.force_rebuild {
        println!("[Sidecar] Reusing cached sidecar: {}", sidecar_path.display());
        let raw = fs::read_to_string(sidecar_path)
            .with_context(|| format!("failed to read sidecar {}", sidecar_path.display()))?;
        return serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse sidecar {}", sidecar_path.display()));
    }

    let valid_video = video_path.filter(|p| p.exists());
    let valid_srt = srt_path.filter(|p| p.exists());

    if opts.srt_only && valid_srt.is_none() {
        bail!("--srt-only requires an existing --srt file (or cached --sidecar).");
    }
    if valid_video.is_none() && valid_srt.is_none() {
        bail!("Need an existing --video and/or --srt file (or cached --sidecar) to build a sidecar.");
    }

    let redbee_cues = if let Some(srt_p) = valid_srt {
        let cues = parse_redbee_srt(srt_p)?;
        println!(
            "[RedBee] Parsed {} caption cue(s) from {}",
            cues.len(),
            srt_p.display()
        );
        cues
    } else {
        Vec::new()
    };

    let mut ep_duration = valid_video.map(probe_duration_safe).unwrap_or(0.0);

    let black_breaks = if let Some(vp) = valid_video
        && !opts.srt_only
        && !opts.skip_blackdetect
    {
        detect_black_breaks(vp, 0.35)?
    } else {
        Vec::new()
    };

    let final_cues = if let Some(vp) = valid_video
        && !opts.srt_only
    {
        let (whisper_cues, audio_dur) = transcribe_and_tag_episode(vp, &black_breaks, &opts)?;
        if ep_duration <= 0.0 && audio_dur > 0.0 {
            ep_duration = audio_dur;
        }
        let fused = fuse_whisper_and_redbee(whisper_cues, &redbee_cues, 1.2);
        let tagged = fused.iter().filter(|c| c.speaker.is_some()).count();
        println!(
            "[Sidecar] Fused {} Whisper cue(s) ({tagged} speaker-tagged) with {} Red Bee cue(s).",
            fused.len(),
            redbee_cues.len()
        );
        fused
    } else {
        redbee_cues.clone()
    };

    if ep_duration <= 0.0
        && let Some(last) = final_cues.last()
    {
        ep_duration = last.end + 5.0;
    }

    let sdh_spans: Vec<[f64; 2]> = redbee_cues
        .iter()
        .filter(|c| c.is_sdh_only)
        .map(|c| [round3(c.start), round3(c.end)])
        .collect();
    let scenes = partition_episode_scenes(
        &final_cues,
        &black_breaks,
        ep_duration,
        6.5,
        Some(&sdh_spans),
    );

    let payload = EpisodeSidecar {
        schema_version: 1,
        episode_id: ep_id.to_string(),
        generated_at: Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        video_path: valid_video.map(clean_abs_path),
        srt_path: valid_srt.map(clean_abs_path),
        duration_sec: round3(ep_duration),
        srt_only: opts.srt_only || valid_video.is_none(),
        black_breaks,
        sdh_spans,
        cues: final_cues,
        scenes,
    };

    if let Some(parent) = sidecar_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(sidecar_path, serde_json::to_string_pretty(&payload)?)
        .with_context(|| format!("failed to write sidecar {}", sidecar_path.display()))?;
    println!(
        "[Sidecar] Saved {} scene(s) ({} cues) -> {}",
        payload.scenes.len(),
        payload.cues.len(),
        sidecar_path.display()
    );
    Ok(payload)
}

pub fn build_or_load_sidecar_srt_only(
    ep_id: &str,
    video_path: Option<&Path>,
    srt_path: Option<&Path>,
    sidecar_path: &Path,
    force_rebuild: bool,
) -> Result<EpisodeSidecar> {
    build_or_load_sidecar(
        ep_id,
        video_path,
        srt_path,
        sidecar_path,
        SidecarOptions {
            srt_only: true,
            skip_blackdetect: true,
            force_rebuild,
            ..Default::default()
        },
    )
}