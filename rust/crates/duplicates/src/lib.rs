use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use anyhow::{Context, Result};
use regex::Regex;
use serde::Deserialize;
use text_match::{
    extract_mentioned_cast_with_ignored, has_cast_name_conflict_with_ignored, has_number_conflict,
    indel_similarity, is_generic_speaker_role, is_stopword, names_equivalent, normalize_text,
};

const DUPLICATES_EXTRA_NON_NAMES: &[&str] = &["charity"];

#[derive(Debug, Clone)]
pub struct Chapter {
    pub number: usize,
    pub start: f64,
    pub end: f64,
    pub title: String,
}

#[derive(Debug, Clone)]
pub struct Cue {
    pub idx: usize,
    pub srt_id: String,
    pub start: f64,
    pub end: f64,
    pub raw_text: String,
    pub clean_text: String,
    pub chapter_idx: Option<usize>,
    pub speaker: Option<String>,
    pub is_bb: bool,
}

#[derive(Debug, Clone)]
pub struct MatchUnit {
    pub cue_indices: Vec<usize>,
    pub srt_ids: String,
    pub start: f64,
    pub end: f64,
    pub raw_text: String,
    pub clean_text: String,
    pub word_count: usize,
    pub content_words: usize,
    pub chapter_idx: Option<usize>,
    pub is_bb: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictReason {
    Number,
    CastName,
}

#[derive(Debug, Clone)]
pub struct ConflictRecord {
    pub a_ch_num: usize,
    pub b_ch_num: usize,
    pub a_start: f64,
    pub b_start: f64,
    pub reason: ConflictReason,
}

#[derive(Debug, Clone)]
pub struct LineMatch {
    pub similarity: f64,
    pub gap_sec: f64,
    pub gap_fmt: String,
    pub a_ch_num: usize,
    pub a_chapter: String,
    pub a_ids: String,
    pub a_start: f64,
    pub a_end: f64,
    pub a_time: String,
    pub a_text: String,
    pub b_ch_num: usize,
    pub b_chapter: String,
    pub b_ids: String,
    pub b_start: f64,
    pub b_end: f64,
    pub b_time: String,
    pub b_text: String,
    pub is_bb: bool,
}

#[derive(Debug, Clone)]
pub struct SceneCluster {
    pub lines: Vec<LineMatch>,
    pub count: usize,
    pub avg_sim: f64,
    pub a_ch_num: usize,
    pub a_chapter: String,
    pub a_range: String,
    pub b_ch_num: usize,
    pub b_chapter: String,
    pub b_range: String,
}

#[derive(Debug, Clone)]
pub struct MatchConfig {
    pub threshold: f64,
    pub cross_chapter_only: bool,
    pub min_time_diff: f64,
    pub max_time_diff: Option<f64>,
    pub max_repeats: usize,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            threshold: 0.72,
            cross_chapter_only: true,
            min_time_diff: 5.0,
            max_time_diff: None,
            max_repeats: 4,
        }
    }
}

fn time_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:(\d{1,3}):)?(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})[,.](\d{3})",
        )
        .unwrap()
    })
}

fn mediainfo_chap_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*:\s*(.+)$").unwrap())
}

fn speaker_bracket_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[([^\]]{1,32})\]").unwrap())
}

fn pa_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(?:this is big brother|housemates)\b[\s,.:;-]*").unwrap())
}

fn block_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\r?\n\s*\r?\n").unwrap())
}

fn to_seconds(hours: Option<&str>, mins: &str, secs: &str, ms: &str) -> f64 {
    let h: f64 = hours.and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let m: f64 = mins.parse().unwrap_or(0.0);
    let s: f64 = secs.parse().unwrap_or(0.0);
    let milli: f64 = ms.parse().unwrap_or(0.0);
    h * 3600.0 + m * 60.0 + s + milli / 1000.0
}

pub fn format_time(seconds: f64, signed: bool) -> String {
    let sign = if seconds < 0.0 {
        "-"
    } else if signed {
        "+"
    } else {
        ""
    };
    let total_ms = (seconds.abs() * 1000.0).round() as u64;
    let hrs = total_ms / 3_600_000;
    let rem = total_ms % 3_600_000;
    let mins = rem / 60_000;
    let rem = rem % 60_000;
    let secs = rem / 1_000;
    let ms = rem % 1_000;
    format!("{sign}{hrs:02}:{mins:02}:{secs:02}.{ms:03}")
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn resolve_ffprobe_bin() -> std::path::PathBuf {
    if let Ok(explicit) = std::env::var("FFPROBE_BIN")
        && !explicit.trim().is_empty()
    {
        return std::path::PathBuf::from(explicit);
    }
    if let Ok(ffmpeg) = std::env::var("FFMPEG_INGEST_BIN") {
        let p = std::path::PathBuf::from(ffmpeg);
        let name = if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
            "ffprobe.exe"
        } else {
            "ffprobe"
        };
        let cand = p.with_file_name(name);
        if cand.exists() {
            return cand;
        }
    }
    std::path::PathBuf::from("ffprobe")
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    chapters: Vec<FfprobeChapter>,
}

#[derive(Deserialize)]
struct FfprobeChapter {
    #[serde(default)]
    start_time: String,
    #[serde(default)]
    end_time: String,
    #[serde(default)]
    tags: HashMap<String, String>,
}

pub fn load_chapters_from_video(video_path: &Path) -> Vec<Chapter> {
    let Ok(out) = Command::new(resolve_ffprobe_bin())
        .args(["-v", "quiet", "-print_format", "json", "-show_chapters"])
        .arg(video_path)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }

    let Ok(parsed) = serde_json::from_slice::<FfprobeOutput>(&out.stdout) else {
        return Vec::new();
    };

    let mut chapters: Vec<Chapter> = parsed
        .chapters
        .into_iter()
        .enumerate()
        .map(|(i, ch)| {
            let start = ch.start_time.parse::<f64>().unwrap_or(0.0);
            let end = ch.end_time.parse::<f64>().unwrap_or(start);
            let title = ch
                .tags
                .get("title")
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| format!("Chapter {}", i + 1));
            Chapter {
                number: i + 1,
                start,
                end,
                title,
            }
        })
        .collect();

    chapters.sort_by(|a, b| a.start.total_cmp(&b.start));
    for (i, ch) in chapters.iter_mut().enumerate() {
        ch.number = i + 1;
    }
    chapters
}

pub fn load_chapters_from_text(path: &Path) -> Result<Vec<Chapter>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read chapters file {}", path.display()))?;
    let mut raw_entries: Vec<(f64, String)> = Vec::new();
    let mut seen_menu_block = false;

    for raw_line in raw.trim_start_matches('\u{feff}').lines() {
        let line = raw_line.trim();
        if line.to_lowercase().starts_with("menu #2") {
            break;
        }
        if let Some(caps) = mediainfo_chap_re().captures(line) {
            seen_menu_block = true;
            let start = to_seconds(Some(&caps[1]), &caps[2], &caps[3], &caps[4]);
            raw_entries.push((start, caps[5].trim().to_string()));
        } else if seen_menu_block && line.is_empty() && !raw_entries.is_empty() {
            break;
        }
    }

    let mut chapters = Vec::with_capacity(raw_entries.len());
    for i in 0..raw_entries.len() {
        let (start, ref title) = raw_entries[i];
        let end = if i + 1 < raw_entries.len() {
            raw_entries[i + 1].0
        } else {
            f64::INFINITY
        };
        chapters.push(Chapter {
            number: i + 1,
            start,
            end,
            title: title.clone(),
        });
    }
    Ok(chapters)
}

pub fn parse_subtitles_str(content: &str) -> Vec<Cue> {
    let trimmed = content.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut cues = Vec::new();
    for block in block_split_re().split(trimmed) {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }

        let Some((time_line_idx, caps)) = lines
            .iter()
            .enumerate()
            .find_map(|(idx, line)| time_re().captures(line).map(|c| (idx, c)))
        else {
            continue;
        };

        let text_lines = &lines[time_line_idx + 1..];
        if text_lines.is_empty() {
            continue;
        }

        let raw_text = text_lines.join(" ");
        let clean_text = normalize_text(&raw_text);
        if clean_text.is_empty() {
            continue;
        }

        let srt_id = if time_line_idx > 0 && lines[0].chars().all(|c| c.is_ascii_digit()) {
            lines[0].to_string()
        } else {
            (cues.len() + 1).to_string()
        };

        let start = to_seconds(
            caps.get(1).map(|m| m.as_str()),
            &caps[2],
            &caps[3],
            &caps[4],
        );
        let end = to_seconds(
            caps.get(5).map(|m| m.as_str()),
            &caps[6],
            &caps[7],
            &caps[8],
        );

        let speaker = speaker_bracket_re()
            .captures(&raw_text)
            .map(|c| c[1].trim().to_string());
        let is_bb = speaker
            .as_deref()
            .is_some_and(|s| matches!(s.to_lowercase().as_str(), "big brother" | "bb"))
            || pa_prefix_re().is_match(&clean_text);

        cues.push(Cue {
            idx: 0,
            srt_id,
            start,
            end,
            raw_text,
            clean_text,
            chapter_idx: None,
            speaker,
            is_bb,
        });
    }

    cues.sort_by(|a, b| a.start.total_cmp(&b.start));
    for (i, cue) in cues.iter_mut().enumerate() {
        cue.idx = i;
    }
    cues
}

pub fn parse_subtitles(path: &Path) -> Result<Vec<Cue>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read subtitle file {}", path.display()))?;
    Ok(parse_subtitles_str(&raw))
}

pub fn assign_chapters(cues: &mut [Cue], chapters: &[Chapter]) {
    if chapters.is_empty() {
        return;
    }
    let starts: Vec<f64> = chapters.iter().map(|c| c.start).collect();
    for cue in cues {
        // Equivalent to Python's `max(0, bisect_right(starts, cue.start) - 1)`.
        let pos = starts.partition_point(|&s| s <= cue.start).saturating_sub(1);
        cue.chapter_idx = Some(pos);
    }
}

pub fn collect_cast_names(cues: &[Cue]) -> HashSet<String> {
    let mut names = HashSet::new();
    for c in cues {
        let Some(ref raw_spk) = c.speaker else {
            continue;
        };
        let spk = raw_spk.trim().to_lowercase();
        if !spk.is_empty()
            && !is_generic_speaker_role(&spk)
            && !spk.contains(' ')
            && spk.chars().count() >= 3
        {
            let clean: String = spk.chars().filter(|ch| ch.is_ascii_lowercase()).collect();
            if clean.len() >= 3 {
                names.insert(clean);
            }
        }
    }
    names
}

pub fn build_units(
    cues: &[Cue],
    min_words: usize,
    min_content_words: usize,
    max_window: usize,
    max_merge_gap: f64,
) -> Vec<MatchUnit> {
    let mut units = Vec::new();
    let n = cues.len();

    for i in 0..n {
        let c0 = &cues[i];
        let mut merged_indices = vec![c0.idx];
        let mut merged_ids = vec![c0.srt_id.as_str()];
        let mut merged_raw = vec![c0.raw_text.as_str()];
        let mut merged_clean = vec![c0.clean_text.as_str()];
        let mut last_end = c0.end;

        for w in 1..=max_window.max(1) {
            if w > 1 {
                let nxt_idx = i + w - 1;
                if nxt_idx >= n {
                    break;
                }
                let cn = &cues[nxt_idx];
                if cn.chapter_idx != c0.chapter_idx || (cn.start - last_end) > max_merge_gap {
                    break;
                }
                merged_indices.push(cn.idx);
                merged_ids.push(cn.srt_id.as_str());
                merged_raw.push(cn.raw_text.as_str());
                merged_clean.push(cn.clean_text.as_str());
                last_end = cn.end;
            }

            let clean_joined = merged_clean.join(" ");
            let tokens: Vec<&str> = clean_joined.split_whitespace().collect();
            let wc = tokens.len();
            if wc < min_words {
                continue;
            }

            let content_wc = tokens
                .into_iter()
                .filter(|&tok| !is_stopword(tok))
                .collect::<HashSet<&str>>()
                .len();
            if content_wc < min_content_words {
                continue;
            }

            let srt_ids = if merged_ids.len() == 1 {
                merged_ids[0].to_string()
            } else {
                format!("{}-{}", merged_ids[0], merged_ids[merged_ids.len() - 1])
            };
            let raw_text = if merged_raw.len() > 1 {
                merged_raw.join(" / ")
            } else {
                merged_raw[0].to_string()
            };
            let is_bb = merged_indices.iter().any(|&ci| cues[ci].is_bb);

            units.push(MatchUnit {
                cue_indices: merged_indices.clone(),
                srt_ids,
                start: c0.start,
                end: last_end,
                raw_text,
                clean_text: clean_joined,
                word_count: wc,
                content_words: content_wc,
                chapter_idx: c0.chapter_idx,
                is_bb,
            });
        }
    }

    units
}

pub fn find_line_matches(
    units: &[MatchUnit],
    chapters: &[Chapter],
    cfg: &MatchConfig,
    cast_names: Option<&HashSet<String>>,
    mut conflicts_out: Option<&mut Vec<ConflictRecord>>,
) -> Vec<LineMatch> {
    if units.len() < 2 {
        return Vec::new();
    }

    let has_chapters = !chapters.is_empty();
    let mut word_df: HashMap<&str, usize> = HashMap::new();
    let mut unit_words: Vec<HashSet<&str>> = Vec::with_capacity(units.len());

    for u in units {
        let words: HashSet<&str> = u.clean_text.split_whitespace().collect();
        for &w in &words {
            *word_df.entry(w).or_insert(0) += 1;
        }
        unit_words.push(words);
    }

    let df_cap = ((units.len() as f64 * 0.05) as usize).max(40);
    let fallback_cap = ((units.len() as f64 * 0.15) as usize).max(80);
    let mut inverted_index: HashMap<&str, Vec<usize>> = HashMap::new();

    for (idx, words) in unit_words.iter().enumerate() {
        let mut indexed: Vec<&str> = words
            .iter()
            .copied()
            .filter(|&w| !is_stopword(w) && word_df[w] <= df_cap)
            .collect();
        if indexed.is_empty()
            && let Some(&rarest) = words.iter().min_by_key(|&&w| word_df[w])
            && word_df[rarest] <= fallback_cap
        {
            indexed.push(rarest);
        }
        for w in indexed {
            inverted_index.entry(w).or_default().push(idx);
        }
    }

    let mut raw_pairs: Vec<(usize, usize, f64)> = Vec::new();
    let mut candidates: BTreeSet<usize> = BTreeSet::new();

    for (i, ua) in units.iter().enumerate() {
        candidates.clear();
        for &w in &unit_words[i] {
            if let Some(postings) = inverted_index.get(w) {
                let pos = postings.partition_point(|&idx| idx <= i);
                candidates.extend(postings[pos..].iter().copied());
            }
        }

        for &j in &candidates {
            let ub = &units[j];
            if ua.cue_indices.iter().any(|c| ub.cue_indices.contains(c)) {
                continue;
            }

            let same_chapter = has_chapters && ua.chapter_idx == ub.chapter_idx;
            if same_chapter && cfg.cross_chapter_only {
                continue;
            }

            let gap = (ub.start - ua.start).abs();
            if (!has_chapters || same_chapter) && gap < cfg.min_time_diff {
                continue;
            }
            if cfg.max_time_diff.is_some_and(|max_gap| gap > max_gap) {
                continue;
            }

            let score = indel_similarity(&ua.clean_text, &ub.clean_text, cfg.threshold);
            if score >= cfg.threshold {
                let conflict_kind = if has_number_conflict(&ua.clean_text, &ub.clean_text) {
                    Some(ConflictReason::Number)
                } else if cast_names.is_some_and(|cn| {
					has_cast_name_conflict_with_ignored(
						&ua.clean_text,
						&ub.clean_text,
						cn,
						DUPLICATES_EXTRA_NON_NAMES,
					)
                }) {
                    Some(ConflictReason::CastName)
                } else {
                    None
                };

                if let Some(reason) = conflict_kind {
                    if let Some(ref mut out) = conflicts_out {
                        let (u1, u2) = if ua.start <= ub.start { (ua, ub) } else { (ub, ua) };
                        let ch1 = u1
                            .chapter_idx
                            .and_then(|ci| chapters.get(ci))
                            .map_or(0, |c| c.number);
                        let ch2 = u2
                            .chapter_idx
                            .and_then(|ci| chapters.get(ci))
                            .map_or(0, |c| c.number);
                        out.push(ConflictRecord {
                            a_ch_num: ch1,
                            b_ch_num: ch2,
                            a_start: u1.start,
                            b_start: u2.start,
                            reason,
                        });
                    }
                    continue;
                }

                raw_pairs.push((i, j, score));
            }
        }
    }

    // Highest score first, then tighter (fewer combined cues) units first.
    raw_pairs.sort_by(|a, b| {
        let sa = (a.2 * 1000.0).round() as i64;
        let sb = (b.2 * 1000.0).round() as i64;
        let len_a = units[a.0].cue_indices.len() + units[a.1].cue_indices.len();
        let len_b = units[b.0].cue_indices.len() + units[b.1].cue_indices.len();
        sb.cmp(&sa).then_with(|| len_a.cmp(&len_b))
    });

    let mut kept_pairs: Vec<(usize, usize, f64)> = Vec::new();
    type ChapterPairKey = (Option<usize>, Option<usize>);
    type UsedCuePair = (HashSet<usize>, HashSet<usize>);
    let mut used_in_pair: HashMap<ChapterPairKey, UsedCuePair> = HashMap::new();

    for (mut i, mut j, score) in raw_pairs {
        if units[i].start > units[j].start {
            std::mem::swap(&mut i, &mut j);
        }
        let ua = &units[i];
        let ub = &units[j];
        let (used_a, used_b) = used_in_pair
            .entry((ua.chapter_idx, ub.chapter_idx))
            .or_default();

        if ua.cue_indices.iter().any(|c| used_a.contains(c))
            || ub.cue_indices.iter().any(|c| used_b.contains(c))
        {
            continue;
        }
        used_a.extend(ua.cue_indices.iter().copied());
        used_b.extend(ub.cue_indices.iter().copied());
        kept_pairs.push((i, j, score));
    }

    if cfg.max_repeats > 0 {
        let mut cue_hits: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &(i, j, _) in &kept_pairs {
            let ua = &units[i];
            let ub = &units[j];
            let target_b = if has_chapters {
                ub.chapter_idx.unwrap_or(0)
            } else {
                ub.cue_indices[0]
            };
            let target_a = if has_chapters {
                ua.chapter_idx.unwrap_or(0)
            } else {
                ua.cue_indices[0]
            };
            for &ci in &ua.cue_indices {
                cue_hits.entry(ci).or_default().insert(target_b);
            }
            for &cj in &ub.cue_indices {
                cue_hits.entry(cj).or_default().insert(target_a);
            }
        }

        kept_pairs.retain(|&(i, j, _)| {
            let max_a = units[i]
                .cue_indices
                .iter()
                .map(|ci| cue_hits.get(ci).map_or(0, HashSet::len))
                .max()
                .unwrap_or(0);
            let max_b = units[j]
                .cue_indices
                .iter()
                .map(|cj| cue_hits.get(cj).map_or(0, HashSet::len))
                .max()
                .unwrap_or(0);
            max_a <= cfg.max_repeats && max_b <= cfg.max_repeats
        });
    }

    kept_pairs.sort_by(|a, b| {
        units[a.0]
            .start
            .total_cmp(&units[b.0].start)
            .then_with(|| units[a.1].start.total_cmp(&units[b.1].start))
    });

    kept_pairs
        .into_iter()
        .map(|(i, j, score)| {
            let ua = &units[i];
            let ub = &units[j];
            let ch_a = ua.chapter_idx.and_then(|ci| chapters.get(ci));
            let ch_b = ub.chapter_idx.and_then(|ci| chapters.get(ci));
            let gap = ub.start - ua.start;
            LineMatch {
                similarity: round1(score * 100.0),
                gap_sec: round3(gap),
                gap_fmt: format_time(gap, true),
                a_ch_num: ch_a.map_or(0, |c| c.number),
                a_chapter: ch_a.map_or_else(String::new, |c| c.title.clone()),
                a_ids: ua.srt_ids.clone(),
                a_start: ua.start,
                a_end: ua.end,
                a_time: format_time(ua.start, false),
                a_text: ua.raw_text.clone(),
                b_ch_num: ch_b.map_or(0, |c| c.number),
                b_chapter: ch_b.map_or_else(String::new, |c| c.title.clone()),
                b_ids: ub.srt_ids.clone(),
                b_start: ub.start,
                b_end: ub.end,
                b_time: format_time(ub.start, false),
                b_text: ub.raw_text.clone(),
                is_bb: ua.is_bb || ub.is_bb,
            }
        })
        .collect()
}

fn has_conflict_between(pair_conflicts: &[&ConflictRecord], x: &LineMatch, y: &LineMatch) -> bool {
    let a_lo = x.a_start.min(y.a_start);
    let a_hi = x.a_end.max(y.a_end);
    let b_lo = x.b_start.min(y.b_start) - 2.0;
    let b_hi = x.b_end.max(y.b_end) + 2.0;
    pair_conflicts.iter().any(|cf| {
        cf.a_start >= a_lo && cf.a_start <= a_hi && cf.b_start >= b_lo && cf.b_start <= b_hi
    })
}

pub fn build_scene_clusters(
    matches: &[LineMatch],
    max_scene_gap: f64,
    min_cluster_lines: usize,
    conflicts: &[ConflictRecord],
    cues: Option<&[Cue]>,
    cast_names: Option<&HashSet<String>>,
) -> Vec<SceneCluster> {
    let mut by_pair: BTreeMap<(usize, usize), Vec<LineMatch>> = BTreeMap::new();
    for m in matches {
        by_pair.entry((m.a_ch_num, m.b_ch_num)).or_default().push(m.clone());
    }

    let mut conflicts_by_pair: HashMap<(usize, usize), Vec<&ConflictRecord>> = HashMap::new();
    for cf in conflicts {
        conflicts_by_pair
            .entry((cf.a_ch_num, cf.b_ch_num))
            .or_default()
            .push(cf);
    }

    let mut clusters = Vec::new();
    for ((ch_a, ch_b), mut items) in by_pair {
        items.sort_by(|a, b| {
            a.a_start
                .total_cmp(&b.a_start)
                .then_with(|| a.b_start.total_cmp(&b.b_start))
        });
        let mut used = vec![false; items.len()];
        let pair_conflicts = conflicts_by_pair
            .get(&(ch_a, ch_b))
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        for idx in 0..items.len() {
            if used[idx] {
                continue;
            }
            used[idx] = true;
            let mut block = vec![items[idx].clone()];
            let mut last_a = items[idx].a_start;
            let mut last_b = items[idx].b_start;

            for nxt_idx in (idx + 1)..items.len() {
                if used[nxt_idx] {
                    continue;
                }
                let cand = &items[nxt_idx];
                let da = cand.a_start - last_a;
                let db = cand.b_start - last_b;
                if (0.0..=max_scene_gap).contains(&da) && (-5.0..=max_scene_gap).contains(&db) {
                    used[nxt_idx] = true;
                    last_a = cand.a_start;
                    last_b = last_b.max(cand.b_start);
                    block.push(cand.clone());
                }
            }

            while block.len() > min_cluster_lines {
                let n = block.len();
                let head_gap = (block[1].a_start - block[0].a_start)
                    .max((block[1].b_start - block[0].b_start).abs());
                let tail_gap = (block[n - 1].a_start - block[n - 2].a_start)
                    .max((block[n - 1].b_start - block[n - 2].b_start).abs());

                let trim_head = has_conflict_between(pair_conflicts, &block[0], &block[1])
                    || (block[0].is_bb && head_gap > 45.0);
                let trim_tail = has_conflict_between(pair_conflicts, &block[n - 2], &block[n - 1])
                    || (block[n - 1].is_bb && tail_gap > 45.0);

                if trim_head && (!trim_tail || head_gap >= tail_gap) {
                    block.remove(0);
                } else if trim_tail {
                    block.pop();
                } else {
                    break;
                }
            }

            if block.len() < min_cluster_lines {
                continue;
            }

            if block.iter().all(|x| x.is_bb) {
                let a_s = block.iter().map(|x| x.a_start).fold(f64::INFINITY, f64::min) - 20.0;
                let a_e = block.iter().map(|x| x.a_end).fold(f64::NEG_INFINITY, f64::max) + 20.0;
                let b_s = block.iter().map(|x| x.b_start).fold(f64::INFINITY, f64::min) - 20.0;
                let b_e = block.iter().map(|x| x.b_end).fold(f64::NEG_INFINITY, f64::max) + 20.0;

                if pair_conflicts.iter().any(|cf| {
                    cf.a_start >= a_s && cf.a_start <= a_e && cf.b_start >= b_s && cf.b_start <= b_e
                }) {
                    continue;
                }

                if let (Some(all_cues), Some(cast)) = (cues, cast_names) {
                    let mut names_a = HashSet::new();
                    let mut names_b = HashSet::new();
                    for c in all_cues {
                        if c.clean_text.split_whitespace().count() <= 6 {
							if c.start >= a_s && c.start <= a_e {
								names_a.extend(extract_mentioned_cast_with_ignored(
									&c.clean_text,
									cast,
									DUPLICATES_EXTRA_NON_NAMES,
								));
							}
							if c.start >= b_s && c.start <= b_e {
								names_b.extend(extract_mentioned_cast_with_ignored(
									&c.clean_text,
									cast,
									DUPLICATES_EXTRA_NON_NAMES,
								));
							}
                        }
                    }
                    if !names_a.is_empty()
                        && !names_b.is_empty()
                        && !names_a
                            .iter()
                            .any(|x| names_b.iter().any(|y| names_equivalent(x, y)))
                    {
                        continue;
                    }
                }
            }

            let count = block.len();
            let avg_sim = round1(block.iter().map(|x| x.similarity).sum::<f64>() / count as f64);
            let a_range = format!(
                "{} -> {}",
                format_time(block[0].a_start, false),
                format_time(block[count - 1].a_end, false)
            );
            let b_min = block.iter().map(|x| x.b_start).fold(f64::INFINITY, f64::min);
            let b_max = block.iter().map(|x| x.b_end).fold(f64::NEG_INFINITY, f64::max);
            let b_range = format!(
                "{} -> {}",
                format_time(b_min, false),
                format_time(b_max, false)
            );

            clusters.push(SceneCluster {
                a_ch_num: ch_a,
                a_chapter: block[0].a_chapter.clone(),
                a_range,
                b_ch_num: ch_b,
                b_chapter: block[0].b_chapter.clone(),
                b_range,
                lines: block,
                count,
                avg_sim,
            });
        }
    }

    clusters.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.avg_sim.total_cmp(&a.avg_sim))
    });
    clusters
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_match(a_start: f64, a_end: f64, b_start: f64, b_end: f64) -> LineMatch {
        LineMatch {
            similarity: 95.0,
            gap_sec: round3(b_start - a_start),
            gap_fmt: format_time(b_start - a_start, true),
            a_ch_num: 1,
            a_chapter: "Ch 1".into(),
            a_ids: "1".into(),
            a_start,
            a_end,
            a_time: format_time(a_start, false),
            a_text: "sample a".into(),
            b_ch_num: 2,
            b_chapter: "Ch 2".into(),
            b_ids: "2".into(),
            b_start,
            b_end,
            b_time: format_time(b_start, false),
            b_text: "sample b".into(),
            is_bb: false,
        }
    }

    #[test]
    fn normal_monotonic_scene_cluster() {
        let matches = vec![
            make_match(10.0, 13.0, 100.0, 103.0),
            make_match(15.0, 18.0, 105.0, 108.0),
            make_match(22.0, 25.0, 112.0, 115.0),
        ];
        let clusters = build_scene_clusters(&matches, 180.0, 2, &[], None, None);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].count, 3);
        assert_eq!(clusters[0].b_range, "00:01:40.000 -> 00:01:55.000");
    }

    #[test]
    fn tight_out_of_order_reedit_within_5s_stays_clustered_with_min_max_b_range() {
        let matches = vec![
            make_match(10.0, 13.0, 100.0, 103.0),
            make_match(14.0, 17.0, 96.0, 99.0),
            make_match(18.0, 21.0, 108.0, 112.0),
        ];
        let clusters = build_scene_clusters(&matches, 180.0, 2, &[], None, None);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].count, 3);
        assert_eq!(clusters[0].b_range, "00:01:36.000 -> 00:01:52.000");

        let boundary = vec![
            make_match(10.0, 13.0, 100.0, 103.0),
            make_match(14.0, 17.0, 95.0, 98.0),
        ];
        let c_bound = build_scene_clusters(&boundary, 180.0, 2, &[], None, None);
        assert_eq!(c_bound.len(), 1);
        assert_eq!(c_bound[0].b_range, "00:01:35.000 -> 00:01:43.000");
    }

    #[test]
    fn out_of_order_jump_beyond_5s_splits_cluster() {
        let matches = vec![
            make_match(10.0, 13.0, 100.0, 103.0),
            make_match(14.0, 17.0, 94.9, 97.9),
            make_match(20.0, 23.0, 104.0, 107.0),
            make_match(24.0, 27.0, 98.0, 101.0),
        ];
        let clusters = build_scene_clusters(&matches, 180.0, 2, &[], None, None);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters.iter().map(|c| c.count).collect::<Vec<_>>(), vec![2, 2]);
    }

    #[test]
    fn gap_beyond_max_scene_gap_splits_cluster() {
        let matches = vec![
            make_match(10.0, 13.0, 100.0, 103.0),
            make_match(15.0, 18.0, 105.0, 108.0),
            make_match(215.0, 218.0, 305.0, 308.0),
            make_match(220.0, 223.0, 310.0, 313.0),
        ];
        let clusters = build_scene_clusters(&matches, 180.0, 2, &[], None, None);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters.iter().map(|c| c.count).collect::<Vec<_>>(), vec![2, 2]);
    }

    #[test]
    fn empty_short_srt_and_non_matching_cues() {
        assert!(parse_subtitles_str("").is_empty());

        let short = "\
1
00:00:01,000 --> 00:00:02,000
Yeah ok

2
00:00:10,000 --> 00:00:13,000
[Alice] Totally unrelated sentence about breakfast

3
00:02:00,000 --> 00:02:03,000
[Bob] Completely different remark about swimming pools
";
        let cues = parse_subtitles_str(short);
        assert_eq!(cues.len(), 3);
        let units = build_units(&cues, 4, 2, 2, 2.5);
        let matches = find_line_matches(&units, &[], &MatchConfig::default(), None, None);
        assert!(matches.is_empty());
        assert!(build_scene_clusters(&matches, 180.0, 2, &[], None, None).is_empty());
    }

    #[test]
    fn number_conflict_rejects_30cm_vs_5cm_and_trims_pa_lead() {
        let srt = "\
1
00:44:42,763 --> 00:44:47,000
[Big Brother] Your next customer requires some lawn maintenance.

2
00:44:53,433 --> 00:44:59,753
[Big Brother] The customer is very particular about their lawn and would like it cut down to 30 centimeters high.

3
00:45:53,203 --> 00:45:55,500
[Austin] You literally have to know it was scissors.

4
00:45:56,043 --> 00:45:58,500
[Anita] Oh my god, they're so small.

5
00:46:31,821 --> 00:46:33,500
[Austin] No fluffing around Anita.

6
00:51:59,749 --> 00:52:04,049
[Big Brother] This is Big Brother. Your next customer requires some lawn maintenance.

7
00:52:05,149 --> 00:52:13,269
[Big Brother] The customer is very particular about their lawn and would like it cut down to five centimetres high.

8
00:52:13,269 --> 00:52:20,089
[Big Brother] You literally have to do it with scissors.

9
00:52:21,209 --> 00:52:22,569
[Anita] Oh my god, they're so small.

10
00:52:22,869 --> 00:52:24,549
[Austin] No fluffing around, Anita.
";
        let chapters = vec![
            Chapter { number: 1, start: 0.0, end: 3100.0, title: "Ch 24 Lawn".into() },
            Chapter { number: 2, start: 3100.0, end: 3600.0, title: "Ch 25 Episode".into() },
        ];
        let mut cues = parse_subtitles_str(srt);
        assign_chapters(&mut cues, &chapters);
        let units = build_units(&cues, 4, 2, 2, 2.5);
        let cast_names = collect_cast_names(&cues);
        let mut conflicts = Vec::new();
        let matches = find_line_matches(
            &units,
            &chapters,
            &MatchConfig::default(),
            Some(&cast_names),
            Some(&mut conflicts),
        );

        assert!(conflicts.iter().any(|c| c.reason == ConflictReason::Number));
        assert!(!matches.iter().any(|m| m.a_text.to_lowercase().contains("centimeters")));

        let clusters = build_scene_clusters(
            &matches,
            180.0,
            2,
            &conflicts,
            Some(&cues),
            Some(&cast_names),
        );
        assert_eq!(clusters.len(), 1);
        assert!(clusters[0].a_range.starts_with("00:45:53"));
        assert_eq!(clusters[0].count, 3);
    }

    #[test]
    fn pa_template_only_block_rejected_when_cast_names_conflict() {
        let srt = "\
1
00:51:20,000 --> 00:51:22,000
[Austin] Ready for this?

2
00:51:24,209 --> 00:51:25,500
[Big Brother] Austin and Anita.

3
00:51:25,849 --> 00:51:29,500
[Big Brother] Your shift at the Hire a Housemate workshop begins now.

4
00:51:30,109 --> 00:51:33,109
[Big Brother] Please put on your uniforms and report to the workshop immediately.

5
01:23:20,000 --> 01:23:22,000
[Tahlia] Oh no.

6
01:23:24,465 --> 01:23:26,000
[Big Brother] Talia and Matthew.

7
01:23:28,135 --> 01:23:32,000
[Big Brother] Your shift at the Hire a Housemate workshop begins now.

8
01:23:35,645 --> 01:23:39,000
[Big Brother] Please put on your uniforms and report to the workshop immediately.

9
01:23:40,000 --> 01:23:42,000
[Matthew] Let's go.
";
        let chapters = vec![
            Chapter { number: 1, start: 0.0, end: 4000.0, title: "Ch 25".into() },
            Chapter { number: 2, start: 4000.0, end: 6000.0, title: "Ch 35".into() },
        ];
        let mut cues = parse_subtitles_str(srt);
        assign_chapters(&mut cues, &chapters);
        let units = build_units(&cues, 4, 2, 2, 2.5);
        let cast_names = collect_cast_names(&cues);
        let mut conflicts = Vec::new();
        let matches = find_line_matches(
            &units,
            &chapters,
            &MatchConfig::default(),
            Some(&cast_names),
            Some(&mut conflicts),
        );
        let clusters = build_scene_clusters(
            &matches,
            180.0,
            2,
            &conflicts,
            Some(&cues),
            Some(&cast_names),
        );
        assert!(clusters.is_empty());
    }
}