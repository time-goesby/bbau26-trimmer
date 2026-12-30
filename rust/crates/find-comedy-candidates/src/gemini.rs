use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration as StdDuration, Instant};

use anyhow::{Context, Result, bail};
use chrono::Local;
use regex::Regex;
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    AudioBlock, BlockCue, CandidateItem, GEMINI_VALID_CATEGORIES, LineAffected, RawTrigger,
    episode_scene_chunk_re, fmt_hms, fmt_iso_ms, locate_timestamp_in_block, map_interval_to_chunks,
    read_episode_chunk_status, round1, round2, round3, td_secs,
};

pub const GEMINI_SYSTEM_PROMPT: &str = r#"You are an expert reality-TV story editor reviewing a Big Brother Australia transcript window.
Each line has a unique integer line ID marker like [L0142] and optional inline audio tags ([LAUGH 0.82], [BANTER], [RMS +12.4dB]).

TASK:
Find EVERY episode-worthy scene in this window—comedy, drama, heartfelt character moments, and storyline glue. Do NOT bias exclusively toward fights or gossip, and do NOT limit yourself to only the top 1-2 moments; high recall across all six categories matters, while still cutting mundane small talk, routine chores, repetitive filler, and dead air.

CATEGORIES:
- Comedy: jokes, witty banter, deadpan sarcasm, vivid funny personal anecdotes/stories, absurd verbal slips or misunderstandings, ironic callbacks/contrasts, pranks, physical mishaps, or playful game/celebration moments.
- Heartfelt: genuine vulnerability, tears or emotional breakthroughs, moving family/childhood/immigrant/health stories, Big Brother lore, comforting a housemate, sincere guilt/regret, or genuine romantic crushes and confessions.
- StoryBeat: key narrative glue that bridges arcs—private admissions of loyalty or hurt, nickname/feud origins, surprising backstory or past-career reveals, alliance shifts, or decisive game/challenge rounds and trophy celebrations.
- MaskSlip: sudden tone shifts, passive-aggression, hypocrisy, shameless double standards, oblivious ego/privilege slips, gossip/backstabbing, plotting, or someone losing composure.
- Confrontation: heated arguments, personal insults, raised voices, direct call-outs, eviction/nomination clashes.
- Shocking: blunt, taboo, wildly out-of-pocket, or unexpectedly honest remarks/actions causing awkwardness or backlash.

CRITICAL BOUNDARY & COMPLETENESS RULES:
1. NEVER output timestamps or chunk filenames. Return ONLY exact integer line IDs (start_line, end_line) from the [L####] markers present in the input.
2. SETUP RULE: Set start_line to the FIRST line where the topic, anecdote, crush setup, joke, or tension begins (even if 5-15 lines before the punchline or outburst). Never start mid-sentence or mid-argument.
3. FALLOUT RULE: Set end_line to the LAST line of the reaction, laughter, emotional takeaway, awkward silence, or topic shift. Never cut off immediately on the punchline or mid-sentence.
4. TONAL-PIVOT RULE: When a conversation pivots tone (e.g., comedy rant -> heartfelt personal dream, playful teasing -> genuine romantic confession, drama debrief -> quiet vulnerability), NEVER drop the quieter half. Either extend [start_line, end_line] to cover the full arc or emit a second immediately adjacent scene with its own category.
5. MERGE RULE: If two beats belong to the same ongoing scene separated by less than ~30 seconds of filler, merge them into one continuous [start_line, end_line] scene.
6. SPARSE-DIALOGUE & SHORT GEMS: Keep decisive challenge/game rounds, physical comedy, trophy celebrations, ironic callbacks, and sharp 5-15 line deadpan contrasts even when dialogue is brief or untagged.
7. ACOUSTIC CLUES: Treat [LAUGH], [BANTER], and [RMS] tags as strong hints to inspect surrounding lines, but still reject boring false positives (doors, singing, mic bumps, coughing) and still keep quiet heartfelt, deadpan, or passive-aggressive scenes that have no tags.
8. RATING: Rate each kept scene 1 to 5 (3 = solid clip or useful story glue, 4 = strong highlight or moving character moment, 5 = must-include centerpiece). Return an empty scenes list if nothing in the window is worth keeping.
9. TITLE: Write a short, punchy 4-10 word chapter title without category prefixes or hashtags.
10. BROADCAST INSERT TAGS: Lines tagged [EP##] or [EP##-ONLY] come from the broadcast episode (Diary Rooms, voiceovers, or un-aired scenes slotted into nearby mute gaps). Never swallow an unrelated [EP##-ONLY] insert into the middle of an ongoing livestream conversation—emit it as its own separate scene if it is worth keeping.
"#;

fn leading_title_junk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\s#\-*:]+").unwrap())
}

fn cat_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:Comedy|Heartfelt|StoryBeat|MaskSlip|Confrontation|Shocking)\s*:\s*")
            .unwrap()
    })
}

#[derive(Debug, Clone)]
pub struct TaggedLine {
    pub line_id: usize,
    pub block_index: usize,
    pub block_start: f64,
    pub block_end: f64,
    pub chunk: String,
    pub chunk_start: f64,
    pub chunk_end: f64,
    pub wall_time: String,
    pub text: String,
    pub wall_iso: Option<String>,
    pub end_iso: Option<String>,
    pub audio_tags: Vec<String>,
    pub is_virtual: bool,
}

impl TaggedLine {
    pub fn format_for_prompt(&self) -> String {
        if self.audio_tags.is_empty() {
            format!("[L{:04}] {} {}", self.line_id, self.wall_time, self.text)
                .trim()
                .to_string()
        } else {
            format!(
                "[L{:04}] {} {} {}",
                self.line_id,
                self.wall_time,
                self.audio_tags.join(" "),
                self.text
            )
            .trim()
            .to_string()
        }
    }
}

#[derive(Debug, Clone)]
pub struct GeminiWindow {
    pub window_index: usize,
    pub label: String,
    pub block_indices: Vec<usize>,
    pub line_ids: HashSet<usize>,
    pub prompt_text: String,
}

#[derive(Debug, Clone)]
pub struct RawGeminiScene {
    pub category: String,
    pub title: String,
    pub start_line: usize,
    pub end_line: usize,
    pub rating: u32,
    pub reason: String,
    pub source_window: String,
    pub valid_line_ids: HashSet<usize>,
}

#[derive(Debug, Clone)]
pub struct GeminiCallConfig {
    pub api_key: Option<String>,
    pub model_id: String,
    pub thinking_level: String,
    pub temperature: f64,
    pub rpm: f64,
    pub max_requests: usize,
    pub max_retries: usize,
    pub dump_prompts_dir: Option<PathBuf>,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct GeminiResolveConfig {
    pub pad_before: f64,
    pub pad_after: f64,
    pub min_rating: u32,
    pub min_slice_sec: f64,
    pub cross_window_merge_gap_sec: f64,
}

impl Default for GeminiResolveConfig {
    fn default() -> Self {
        Self {
            pad_before: 5.0,
            pad_after: 6.0,
            min_rating: 3,
            min_slice_sec: 3.0,
            cross_window_merge_gap_sec: 2.0,
        }
    }
}

fn format_inline_audio_tags(triggers: &[&RawTrigger]) -> Vec<String> {
    let mut tags = Vec::new();
    if let Some(best_laugh) = triggers
        .iter()
        .filter(|tr| tr.signal_type == "laughter")
        .map(|tr| tr.strength)
        .reduce(f64::max)
    {
        tags.push(format!("[LAUGH {best_laugh:.2}]"));
    }
    if let Some(best_jump) = triggers
        .iter()
        .filter(|tr| tr.signal_type == "rms_spike")
        .map(|tr| tr.strength)
        .reduce(f64::max)
    {
        tags.push(format!("[RMS +{best_jump:.1}dB]"));
    }
    if triggers.iter().any(|tr| tr.signal_type == "banter") {
        tags.push("[BANTER]".to_string());
    }
    tags
}

struct DraftEntry {
    block_start: f64,
    block_end: f64,
    chunk: String,
    chunk_start: f64,
    chunk_end: f64,
    wall_time: String,
    wall_iso: Option<String>,
    end_iso: Option<String>,
    text: String,
    audio_tags: Vec<String>,
    is_virtual: bool,
}

pub fn build_tagged_transcript_index(
    blocks: &[AudioBlock],
    block_cues_map: &HashMap<usize, Vec<BlockCue>>,
    triggers_by_block: &HashMap<usize, Vec<RawTrigger>>,
    audio_attach_pad_sec: f64,
) -> (HashMap<usize, Vec<TaggedLine>>, HashMap<usize, TaggedLine>) {
    let mut lines_by_block: HashMap<usize, Vec<TaggedLine>> = HashMap::new();
    let mut line_lookup: HashMap<usize, TaggedLine> = HashMap::new();
    let mut next_id = 1usize;
    let rx_ep = episode_scene_chunk_re();

    for blk in blocks {
        let raw_cues = block_cues_map
            .get(&blk.block_index)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let audio_triggers: Vec<&RawTrigger> = triggers_by_block
            .get(&blk.block_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .filter(|tr| matches!(tr.signal_type.as_str(), "laughter" | "rms_spike" | "banter"))
            .collect();

        let seg_ep_status: HashMap<String, Option<String>> = blk
            .segments
            .iter()
            .filter_map(|seg| {
                let name = seg.src_path.file_name()?.to_str()?.to_string();
                Some((name, read_episode_chunk_status(&seg.src_path)))
            })
            .collect();

        let mut entries: Vec<DraftEntry> = Vec::with_capacity(raw_cues.len());
        for c in raw_cues {
            let b_s = c.block_start;
            let b_e = c.block_end;
            let overlapping: Vec<&RawTrigger> = audio_triggers
                .iter()
                .copied()
                .filter(|tr| {
                    let pad = if tr.signal_type == "laughter" {
                        audio_attach_pad_sec
                    } else {
                        0.5
                    };
                    tr.raw_end_sec >= (b_s - pad) && tr.raw_start_sec <= (b_e + pad)
                })
                .collect();

            let mut tags = Vec::new();
            if let Some(caps) = rx_ep.captures(&c.chunk) {
                let ep_label = caps[1].to_uppercase();
                let is_only = seg_ep_status
                    .get(&c.chunk)
                    .and_then(|s| s.as_deref())
                    == Some("EPISODE_ONLY");
                if is_only {
                    tags.push(format!("[{ep_label}-ONLY]"));
                } else {
                    tags.push(format!("[{ep_label}]"));
                }
            }
            tags.extend(format_inline_audio_tags(&overlapping));

            entries.push(DraftEntry {
                block_start: b_s,
                block_end: b_e,
                chunk: c.chunk.clone(),
                chunk_start: c.chunk_start,
                chunk_end: c.chunk_end,
                wall_time: c.time.clone(),
                wall_iso: c.wall_iso.clone(),
                end_iso: c.end_iso.clone(),
                text: c.text.clone(),
                audio_tags: tags,
                is_virtual: false,
            });
        }

        // Insert virtual markers for strong laughter/RMS bursts with no nearby SRT cue
        let mut orphan_audio: Vec<&RawTrigger> = audio_triggers
            .iter()
            .copied()
            .filter(|tr| {
                matches!(tr.signal_type.as_str(), "laughter" | "rms_spike")
                    && !entries.iter().any(|e| {
                        e.block_end >= (tr.raw_start_sec - 2.5)
                            && e.block_start <= (tr.raw_end_sec + 2.5)
                    })
            })
            .collect();
        orphan_audio.sort_by(|a, b| a.raw_start_sec.total_cmp(&b.raw_start_sec));

        let mut merged_orphans: Vec<(f64, f64, Vec<&RawTrigger>)> = Vec::new();
        for tr in orphan_audio {
            if let Some(last) = merged_orphans.last_mut()
                && tr.raw_start_sec <= last.1 + 3.0
            {
                last.1 = last.1.max(tr.raw_end_sec);
                last.2.push(tr);
            } else {
                merged_orphans.push((tr.raw_start_sec, tr.raw_end_sec, vec![tr]));
            }
        }

        for (o_s, o_e, o_trs) in merged_orphans {
            let (chunk_name, rel_s, wall_time, w_dt) = locate_timestamp_in_block(blk, o_s);
            let dur_o = (o_e - o_s).max(1.0);
            let end_dt = w_dt.map(|dt| dt + td_secs(dur_o));
            entries.push(DraftEntry {
                block_start: round3(o_s),
                block_end: round3(o_s + dur_o),
                chunk: chunk_name,
                chunk_start: rel_s,
                chunk_end: round2(rel_s + dur_o),
                wall_time,
                wall_iso: w_dt.map(fmt_iso_ms),
                end_iso: end_dt.map(fmt_iso_ms),
                text: "(non-speech audio reaction)".to_string(),
                audio_tags: format_inline_audio_tags(&o_trs),
                is_virtual: true,
            });
        }

        entries.sort_by(|a, b| {
            a.block_start
                .total_cmp(&b.block_start)
                .then_with(|| a.is_virtual.cmp(&b.is_virtual))
        });

        let mut blk_lines = Vec::with_capacity(entries.len());
        for ent in entries {
            let tl = TaggedLine {
                line_id: next_id,
                block_index: blk.block_index,
                block_start: ent.block_start,
                block_end: ent.block_end,
                chunk: ent.chunk,
                chunk_start: ent.chunk_start,
                chunk_end: ent.chunk_end,
                wall_time: ent.wall_time,
                text: ent.text,
                wall_iso: ent.wall_iso,
                end_iso: ent.end_iso,
                audio_tags: ent.audio_tags,
                is_virtual: ent.is_virtual,
            };
            blk_lines.push(tl.clone());
            line_lookup.insert(next_id, tl);
            next_id += 1;
        }
        lines_by_block.insert(blk.block_index, blk_lines);
    }

    (lines_by_block, line_lookup)
}

#[derive(Serialize)]
struct LineIndexChunk {
    chunk: String,
    start_iso: Option<String>,
    end_iso: Option<String>,
    duration_sec: f64,
}

#[derive(Serialize)]
struct LineIndexEntry {
    line_id: usize,
    block_index: usize,
    chunk: String,
    chunk_start: f64,
    chunk_end: f64,
    wall_time: String,
    wall_iso: Option<String>,
    end_iso: Option<String>,
    text: String,
    is_virtual: bool,
}

#[derive(Serialize)]
struct LineIndexPayload {
    schema_version: u32,
    generated_at: String,
    line_count: usize,
    chunk_count: usize,
    chunks: Vec<LineIndexChunk>,
    lines: BTreeMap<String, LineIndexEntry>,
}

pub fn write_line_index_json(
    dump_dir: &Path,
    line_lookup: &HashMap<usize, TaggedLine>,
    blocks: &[AudioBlock],
) -> Result<PathBuf> {
    fs::create_dir_all(dump_dir)?;
    let out_path = dump_dir.join("line_index.json");

    let mut chunk_records = Vec::new();
    let mut seen_chunks = HashSet::new();
    for blk in blocks {
        for seg in &blk.segments {
            let cname = seg
                .src_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();
            if !seen_chunks.insert(cname.clone()) {
                continue;
            }
            let dur = seg.duration();
            chunk_records.push(LineIndexChunk {
                chunk: cname,
                start_iso: seg.start_dt.map(fmt_iso_ms),
                end_iso: seg.start_dt.map(|dt| fmt_iso_ms(dt + td_secs(dur))),
                duration_sec: round3(dur),
            });
        }
    }

    let mut ids: Vec<usize> = line_lookup.keys().copied().collect();
    ids.sort_unstable();
    let mut lines_map = BTreeMap::new();
    for lid in ids {
        let ln = &line_lookup[&lid];
        lines_map.insert(
            lid.to_string(),
            LineIndexEntry {
                line_id: ln.line_id,
                block_index: ln.block_index,
                chunk: ln.chunk.clone(),
                chunk_start: ln.chunk_start,
                chunk_end: ln.chunk_end,
                wall_time: ln.wall_time.clone(),
                wall_iso: ln.wall_iso.clone(),
                end_iso: ln.end_iso.clone(),
                text: ln.text.clone(),
                is_virtual: ln.is_virtual,
            },
        );
    }

    let payload = LineIndexPayload {
        schema_version: 1,
        generated_at: Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        line_count: lines_map.len(),
        chunk_count: chunk_records.len(),
        chunks: chunk_records,
        lines: lines_map,
    };

    fs::write(&out_path, serde_json::to_string_pretty(&payload)?)
        .with_context(|| format!("failed to write {}", out_path.display()))?;
    println!(
        "[Index] Saved {} line mapping(s) across {} chunk(s) -> {}",
        payload.line_count,
        payload.chunk_count,
        out_path.display()
    );
    Ok(out_path)
}

pub fn build_gemini_windows_from_candidates(
    blocks: &[AudioBlock],
    candidates: &[CandidateItem],
    lines_by_block: &HashMap<usize, Vec<TaggedLine>>,
    context_sec: f64,
    max_batch_chars: usize,
) -> Vec<GeminiWindow> {
    let block_map: HashMap<usize, &AudioBlock> =
        blocks.iter().map(|b| (b.block_index, b)).collect();
    let mut spans_by_block: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
    for cand in candidates {
        let Some(&blk) = block_map.get(&cand.block_index) else {
            continue;
        };
        let s = (cand.start_sec - context_sec).max(0.0);
        let e = (cand.end_sec + context_sec).min(blk.duration_sec);
        spans_by_block.entry(cand.block_index).or_default().push((s, e));
    }

    let mut excerpts: Vec<(usize, String, HashSet<usize>)> = Vec::new();
    for (b_idx, mut raw_spans) in spans_by_block {
        raw_spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged_spans = vec![raw_spans[0]];
        for (s, e) in raw_spans.into_iter().skip(1) {
            let last = merged_spans.last_mut().unwrap();
            if s <= last.1 + 15.0 {
                last.1 = last.1.max(e);
            } else {
                merged_spans.push((s, e));
            }
        }

        let Some(blk_lines) = lines_by_block.get(&b_idx) else {
            continue;
        };
        if blk_lines.is_empty() {
            continue;
        }

        for (ex_i, (s, e)) in merged_spans.into_iter().enumerate() {
            let sel: Vec<&TaggedLine> = blk_lines
                .iter()
                .filter(|ln| ln.block_end >= s && ln.block_start <= e)
                .collect();
            if sel.is_empty() {
                continue;
            }
            let first = sel[0];
            let last = sel[sel.len() - 1];
            let header = format!(
                "=== EXCERPT Block {b_idx}.{} ({} - {}, lines L{:04}..L{:04}) ===",
                ex_i + 1,
                first.wall_time,
                last.wall_time,
                first.line_id,
                last.line_id
            );
            let body = sel
                .iter()
                .map(|ln| ln.format_for_prompt())
                .collect::<Vec<_>>()
                .join("\n");
            let ids: HashSet<usize> = sel.iter().map(|ln| ln.line_id).collect();
            excerpts.push((b_idx, format!("{header}\n{body}"), ids));
        }
    }

    let mut windows = Vec::new();
    let mut cur_parts: Vec<String> = Vec::new();
    let mut cur_ids: HashSet<usize> = HashSet::new();
    let mut cur_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut cur_chars = 0usize;

    let flush = |windows: &mut Vec<GeminiWindow>,
                 cur_parts: &mut Vec<String>,
                 cur_ids: &mut HashSet<usize>,
                 cur_blocks: &mut BTreeSet<usize>,
                 cur_chars: &mut usize| {
        if cur_parts.is_empty() {
            return;
        }
        let w_idx = windows.len() + 1;
        let prompt = format!(
            "Review the following numbered & audio-tagged candidate transcript excerpts.\n\
             Keep every episode-worthy Comedy, Heartfelt, StoryBeat, MaskSlip, Confrontation, or Shocking scene, \
             trim off boring preamble/postamble using exact [L####] line IDs, preserve tonal pivots, \
             and reject boring false positives.\n\n{}",
            cur_parts.join("\n\n")
        );
        windows.push(GeminiWindow {
            window_index: w_idx,
            label: format!("candidate_batch_{w_idx:02}"),
            block_indices: cur_blocks.iter().copied().collect(),
            line_ids: std::mem::take(cur_ids),
            prompt_text: prompt,
        });
        cur_parts.clear();
        cur_blocks.clear();
        *cur_chars = 0;
    };

    for (b_idx, text_part, ids) in excerpts {
        let part_chars = text_part.chars().count();
        if !cur_parts.is_empty() && (cur_chars + part_chars + 2) > max_batch_chars {
            flush(
                &mut windows,
                &mut cur_parts,
                &mut cur_ids,
                &mut cur_blocks,
                &mut cur_chars,
            );
        }
        cur_parts.push(text_part);
        cur_ids.extend(ids);
        cur_blocks.insert(b_idx);
        cur_chars += part_chars + 2;
    }

    flush(
        &mut windows,
        &mut cur_parts,
        &mut cur_ids,
        &mut cur_blocks,
        &mut cur_chars,
    );
    windows
}

pub fn build_gemini_sliding_windows(
    blocks: &[AudioBlock],
    lines_by_block: &HashMap<usize, Vec<TaggedLine>>,
    overlap_min: f64,
    max_batch_chars: usize,
) -> Vec<GeminiWindow> {
    let mut windows = Vec::new();
    let mut cur_parts: Vec<String> = Vec::new();
    let mut cur_ids: HashSet<usize> = HashSet::new();
    let mut cur_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut cur_chars = 0usize;
    let overlap_lines = ((overlap_min * 8.0).round() as usize).clamp(15, 60);

    let flush_packed = |windows: &mut Vec<GeminiWindow>,
                        cur_parts: &mut Vec<String>,
                        cur_ids: &mut HashSet<usize>,
                        cur_blocks: &mut BTreeSet<usize>,
                        cur_chars: &mut usize| {
        if cur_parts.is_empty() {
            return;
        }
        let w_idx = windows.len() + 1;
        let prompt = format!(
            "Review this full numbered & audio-tagged transcript batch and extract EVERY \
             episode-worthy scene (Comedy, Heartfelt, StoryBeat, MaskSlip, Confrontation, Shocking) \
             using exact [L####] line IDs—including quiet character/lore stories, arc-bridging debriefs, \
             tonal pivots, callbacks, and decisive game rounds.\n\n{}",
            cur_parts.join("\n\n")
        );
        windows.push(GeminiWindow {
            window_index: w_idx,
            label: format!("window_batch_{w_idx:02}"),
            block_indices: cur_blocks.iter().copied().collect(),
            line_ids: std::mem::take(cur_ids),
            prompt_text: prompt,
        });
        cur_parts.clear();
        cur_blocks.clear();
        *cur_chars = 0;
    };

    for blk in blocks {
        let Some(blk_lines) = lines_by_block.get(&blk.block_index) else {
            continue;
        };
        if blk_lines.is_empty() {
            continue;
        }

        let mut cursor = 0usize;
        let mut part_num = 0usize;
        while cursor < blk_lines.len() {
            part_num += 1;
            let sep = if cur_parts.is_empty() { 0 } else { 2 };
            let mut avail_chars = max_batch_chars.saturating_sub(cur_chars + sep);
            if !cur_parts.is_empty() && avail_chars < 2000 {
                flush_packed(
                    &mut windows,
                    &mut cur_parts,
                    &mut cur_ids,
                    &mut cur_blocks,
                    &mut cur_chars,
                );
                avail_chars = max_batch_chars;
            }

            let mut sub: Vec<&TaggedLine> = Vec::new();
            let mut sub_formatted: Vec<String> = Vec::new();
            let mut used = 96usize;
            let mut idx = cursor;
            while idx < blk_lines.len() {
                let fmt_ln = blk_lines[idx].format_for_prompt();
                let ln_chars = fmt_ln.chars().count();
                if !sub.is_empty() && (used + ln_chars + 1) > avail_chars {
                    break;
                }
                sub.push(&blk_lines[idx]);
                sub_formatted.push(fmt_ln);
                used += ln_chars + 1;
                idx += 1;
            }

            if sub.is_empty() {
                if !cur_parts.is_empty() {
                    flush_packed(
                        &mut windows,
                        &mut cur_parts,
                        &mut cur_ids,
                        &mut cur_blocks,
                        &mut cur_chars,
                    );
                    continue;
                }
                sub.push(&blk_lines[cursor]);
                sub_formatted.push(blk_lines[cursor].format_for_prompt());
                idx = cursor + 1;
            }

            let part_tag = if part_num > 1 || idx < blk_lines.len() {
                format!(".{part_num}")
            } else {
                String::new()
            };
            let first = sub[0];
            let last = sub[sub.len() - 1];
            let header = format!(
                "=== BLOCK {}{part_tag} ({} - {}, lines L{:04}..L{:04}) ===",
                blk.block_index, first.wall_time, last.wall_time, first.line_id, last.line_id
            );
            let section_text = format!("{header}\n{}", sub_formatted.join("\n"));
            let sec_chars = section_text.chars().count();
            cur_parts.push(section_text);
            cur_ids.extend(sub.iter().map(|ln| ln.line_id));
            cur_blocks.insert(blk.block_index);
            cur_chars += sec_chars + 2;

            if idx >= blk_lines.len() {
                break;
            }
            flush_packed(
                &mut windows,
                &mut cur_parts,
                &mut cur_ids,
                &mut cur_blocks,
                &mut cur_chars,
            );
            cursor = (cursor + 1).max(idx.saturating_sub(overlap_lines));
        }
    }

    flush_packed(
        &mut windows,
        &mut cur_parts,
        &mut cur_ids,
        &mut cur_blocks,
        &mut cur_chars,
    );
    windows
}

fn is_daily_quota_error(err_text: &str) -> bool {
    let low = err_text.to_lowercase();
    (low.contains("perday") || low.contains("per_day") || low.contains("daily"))
        && (low.contains("quota") || low.contains("resource_exhausted") || low.contains("429"))
}

fn is_retryable_api_error(err_text: &str) -> bool {
    let low = err_text.to_lowercase();
    [
        "429",
        "resource_exhausted",
        "rate",
        "503",
        "500",
        "unavailable",
        "deadline",
        "timeout",
    ]
    .iter()
    .any(|tok| low.contains(tok))
}

fn json_to_usize(v: &Value) -> Option<usize> {
    v.as_u64()
        .and_then(|u| usize::try_from(u).ok())
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

fn parse_gemini_scenes_json(raw_text: &str, win: &GeminiWindow) -> Vec<RawGeminiScene> {
    let mut trimmed = raw_text.trim();
    if let Some(after_fence) = trimmed.strip_prefix("```") {
        let rest = after_fence
            .strip_prefix("json")
            .or_else(|| after_fence.strip_prefix("JSON"))
            .unwrap_or(after_fence);
        trimmed = rest.trim_start();
        if let Some(before_end) = trimmed.strip_suffix("```") {
            trimmed = before_end.trim_end();
        }
    }
    let Ok(data) = serde_json::from_str::<Value>(trimmed) else {
        return Vec::new();
    };
    let items = match &data {
        Value::Object(map) => map.get("scenes").and_then(Value::as_array),
        Value::Array(arr) => Some(arr),
        _ => None,
    };
    let Some(items) = items else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for sc in items {
        let Some(obj) = sc.as_object() else {
            continue;
        };
        let Some(start_line) = obj.get("start_line").and_then(json_to_usize) else {
            continue;
        };
        let Some(end_line) = obj.get("end_line").and_then(json_to_usize) else {
            continue;
        };
        let category = obj
            .get("category")
            .and_then(Value::as_str)
            .unwrap_or("Comedy")
            .to_string();
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let rating = obj
            .get("rating")
            .and_then(Value::as_u64)
            .map(|r| r as u32)
            .unwrap_or(3);
        let reason = obj
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        out.push(RawGeminiScene {
            category,
            title,
            start_line,
            end_line,
            rating,
            reason,
            source_window: win.label.clone(),
            valid_line_ids: win.line_ids.clone(),
        });
    }
    out
}

pub fn call_gemini_refine_windows(
    windows: &[GeminiWindow],
    cfg: &GeminiCallConfig,
) -> Result<Vec<RawGeminiScene>> {
    if let Some(ref dump_dir) = cfg.dump_prompts_dir {
        fs::create_dir_all(dump_dir)?;
        fs::write(dump_dir.join("00_system_prompt.txt"), GEMINI_SYSTEM_PROMPT)?;
        for w in windows {
            fs::write(
                dump_dir.join(format!("{:02}_{}.txt", w.window_index, w.label)),
                &w.prompt_text,
            )?;
        }
        println!(
            "[Gemini] Dumped {} prompt window(s) -> {}",
            windows.len(),
            dump_dir.display()
        );
    }

    if cfg.dry_run {
        println!("[Gemini] Dry-run enabled; skipping live API calls.");
        return Ok(Vec::new());
    }
    if windows.is_empty() {
        return Ok(Vec::new());
    }

    let api_key = cfg
        .api_key
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| std::env::var("GEMINI_API_KEY").ok())
        .or_else(|| std::env::var("GOOGLE_API_KEY").ok())
        .filter(|s| !s.trim().is_empty());
    let Some(resolved_key) = api_key else {
        bail!("Missing Gemini API key: pass --gemini-api-key or set GEMINI_API_KEY / GOOGLE_API_KEY.");
    };

    let cap = if cfg.max_requests > 0 {
        cfg.max_requests.min(windows.len())
    } else {
        windows.len()
    };
    if cap < windows.len() {
        println!(
            "[Gemini Warning] Capping API calls to {cap}/{} (--gemini-max-requests={}) \
             to protect free-tier RPD quota.",
            windows.len(),
            cfg.max_requests
        );
    }

    let url = format!(
        "[https://generativelanguage.googleapis.com/v1beta/models/](https://generativelanguage.googleapis.com/v1beta/models/){}:generateContent?key={resolved_key}",
        cfg.model_id
    );
    let schema = json!({
        "type": "OBJECT",
        "properties": {
            "scenes": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "category": {
                            "type": "STRING",
                            "enum": GEMINI_VALID_CATEGORIES
                        },
                        "title": { "type": "STRING" },
                        "start_line": { "type": "INTEGER" },
                        "end_line": { "type": "INTEGER" },
                        "rating": { "type": "INTEGER" },
                        "reason": { "type": "STRING" }
                    },
                    "required": ["category", "title", "start_line", "end_line", "rating", "reason"]
                }
            }
        },
        "required": ["scenes"]
    });

    let min_interval_sec = if cfg.rpm > 0.0 { 60.0 / cfg.rpm } else { 0.0 };
    let mut last_call: Option<Instant> = None;
    let mut raw_scenes = Vec::new();
    let mut use_thinking = {
        let tl = cfg.thinking_level.trim().to_uppercase();
        !tl.is_empty() && tl != "NONE"
    };

    for (idx, win) in windows[..cap].iter().enumerate() {
        if let Some(prev) = last_call
            && min_interval_sec > 0.0
        {
            let elapsed = prev.elapsed().as_secs_f64();
            if elapsed < min_interval_sec {
                thread::sleep(StdDuration::from_secs_f64(min_interval_sec - elapsed));
            }
        }

        println!(
            "[Gemini {}/{cap}] Calling {} on {} ({} lines, {} chars)...",
            idx + 1,
            cfg.model_id,
            win.label,
            win.line_ids.len(),
            win.prompt_text.chars().count()
        );

        let mut attempt = 0usize;
        loop {
            attempt += 1;
            last_call = Some(Instant::now());

            let mut gen_cfg = json!({
                "temperature": cfg.temperature,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            });
            if use_thinking {
                gen_cfg["thinkingConfig"] = json!({
                    "thinkingLevel": cfg.thinking_level.trim().to_uppercase()
                });
            }

            let body = json!({
                "systemInstruction": {
                    "parts": [{ "text": GEMINI_SYSTEM_PROMPT }]
                },
                "contents": [{
                    "role": "user",
                    "parts": [{ "text": win.prompt_text }]
                }],
                "generationConfig": gen_cfg,
            });

            let resp = ureq::post(&url)
                .timeout(StdDuration::from_secs(180))
                .send_json(body);

            match resp {
                Ok(ok_resp) => {
                    let payload: Value = ok_resp
                        .into_json()
                        .context("failed to parse Gemini HTTP JSON response")?;
                    let text_out = payload
                        .pointer("/candidates/0/content/parts")
                        .and_then(Value::as_array)
                        .map(|parts| {
                            parts
                                .iter()
                                .filter(|p| p.get("thought").and_then(Value::as_bool) != Some(true))
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                        .unwrap_or_default();
                    let parsed = parse_gemini_scenes_json(&text_out, win);
                    println!("  -> Returned {} scene(s)", parsed.len());
                    raw_scenes.extend(parsed);
                    break;
                }
                Err(ureq::Error::Status(code, err_resp)) => {
                    let err_body = err_resp.into_string().unwrap_or_default();
                    let err_str = format!("HTTP {code}: {err_body}");
                    if use_thinking && err_str.to_lowercase().contains("thinking") && attempt == 1 {
                        println!(
                            "  [Gemini Notice] Retrying without thinkingConfig ({})",
                            err_str.chars().take(120).collect::<String>()
                        );
                        use_thinking = false;
                        continue;
                    }
                    if is_daily_quota_error(&err_str) {
                        println!(
                            "[Gemini Quota] Daily RPD limit reached ({}). Keeping results collected so far.",
                            err_str.chars().take(160).collect::<String>()
                        );
                        return Ok(raw_scenes);
                    }
                    if attempt <= cfg.max_retries && is_retryable_api_error(&err_str) {
                        let backoff = (8.0 * 2.0_f64.powi((attempt - 1) as i32)).min(60.0);
                        println!(
                            "  [Gemini Retry {attempt}/{}] {} (sleeping {backoff:.0}s)",
                            cfg.max_retries,
                            err_str.chars().take(140).collect::<String>()
                        );
                        thread::sleep(StdDuration::from_secs_f64(backoff));
                        continue;
                    }
                    println!("  [Gemini Error] Window {} failed: {err_str}", win.label);
                    break;
                }
                Err(ureq::Error::Transport(t_err)) => {
                    let err_str = t_err.to_string();
                    if attempt <= cfg.max_retries && is_retryable_api_error(&err_str) {
                        let backoff = (8.0 * 2.0_f64.powi((attempt - 1) as i32)).min(60.0);
                        println!(
                            "  [Gemini Retry {attempt}/{}] {err_str} (sleeping {backoff:.0}s)",
                            cfg.max_retries
                        );
                        thread::sleep(StdDuration::from_secs_f64(backoff));
                        continue;
                    }
                    println!("  [Gemini Error] Window {} failed: {err_str}", win.label);
                    break;
                }
            }
        }
    }

    Ok(raw_scenes)
}

#[derive(Clone)]
struct ResolvedDraftScene {
    block_index: usize,
    category: String,
    title: String,
    rating: u32,
    reason: String,
    start_line: usize,
    end_line: usize,
    raw_start_sec: f64,
    raw_end_sec: f64,
    start_sec: f64,
    end_sec: f64,
    source_window: String,
}

pub fn resolve_gemini_scenes(
    raw_scenes: &[RawGeminiScene],
    blocks: &[AudioBlock],
    line_lookup: &HashMap<usize, TaggedLine>,
    lines_by_block: &HashMap<usize, Vec<TaggedLine>>,
    cfg: &GeminiResolveConfig,
) -> Vec<CandidateItem> {
    let block_map: HashMap<usize, &AudioBlock> =
        blocks.iter().map(|b| (b.block_index, b)).collect();
    let mut resolved_by_block: BTreeMap<usize, Vec<ResolvedDraftScene>> = BTreeMap::new();

    for sc in raw_scenes {
        let (mut s_id, mut e_id) = if sc.start_line <= sc.end_line {
            (sc.start_line, sc.end_line)
        } else {
            (sc.end_line, sc.start_line)
        };

        if !sc.valid_line_ids.is_empty() {
            if !sc.valid_line_ids.contains(&s_id) {
                let nearest_s = *sc
                    .valid_line_ids
                    .iter()
                    .min_by_key(|&&lid| lid.abs_diff(s_id))
                    .unwrap();
                if nearest_s.abs_diff(s_id) <= 2 {
                    s_id = nearest_s;
                } else {
                    continue;
                }
            }
            if !sc.valid_line_ids.contains(&e_id) {
                let nearest_e = *sc
                    .valid_line_ids
                    .iter()
                    .min_by_key(|&&lid| lid.abs_diff(e_id))
                    .unwrap();
                if nearest_e.abs_diff(e_id) <= 2 {
                    e_id = nearest_e;
                } else {
                    continue;
                }
            }
        }

        let Some(start_ln) = line_lookup.get(&s_id) else {
            continue;
        };
        let Some(mut end_ln) = line_lookup.get(&e_id) else {
            continue;
        };

        if start_ln.block_index != end_ln.block_index {
            let Some(blk_lines) = lines_by_block.get(&start_ln.block_index) else {
                continue;
            };
            let Some(last_ln) = blk_lines.last() else {
                continue;
            };
            end_ln = last_ln;
            e_id = end_ln.line_id;
        }

        let Some(&blk) = block_map.get(&start_ln.block_index) else {
            continue;
        };

        let rating = sc.rating.clamp(1, 5);
        if rating < cfg.min_rating {
            continue;
        }

        let raw_cat = sc.category.trim();
        let cat = if GEMINI_VALID_CATEGORIES.contains(&raw_cat) {
            raw_cat.to_string()
        } else {
            "Comedy".to_string()
        };

        let cleaned_title = leading_title_junk_re().replace(sc.title.trim(), "");
        let cleaned_title = cat_prefix_re().replace(&cleaned_title, "").trim().to_string();
        let title = if cleaned_title.is_empty() {
            format!("{cat} Moment at {}", start_ln.wall_time)
        } else {
            cleaned_title
        };
        let reason = sc.reason.split_whitespace().collect::<Vec<_>>().join(" ");

        let raw_start = start_ln.block_start;
        let raw_end = end_ln.block_end;
        let padded_start = (raw_start - cfg.pad_before).max(0.0);
        let mut padded_end = (raw_end + cfg.pad_after).min(blk.duration_sec);
        if (padded_end - padded_start) < cfg.min_slice_sec {
            padded_end = (padded_start + cfg.min_slice_sec).min(blk.duration_sec);
        }
        if (padded_end - padded_start) < 2.0 {
            continue;
        }

        resolved_by_block
            .entry(blk.block_index)
            .or_default()
            .push(ResolvedDraftScene {
                block_index: blk.block_index,
                category: cat,
                title,
                rating,
                reason,
                start_line: s_id,
                end_line: e_id,
                raw_start_sec: round2(raw_start),
                raw_end_sec: round2(raw_end),
                start_sec: round2(padded_start),
                end_sec: round2(padded_end),
                source_window: sc.source_window.clone(),
            });
    }

    let mut final_scenes = Vec::new();
    for (b_idx, mut items) in resolved_by_block {
        let blk = block_map[&b_idx];
        let blk_lines = lines_by_block
            .get(&b_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        items.sort_by(|a, b| {
            a.raw_start_sec
                .total_cmp(&b.raw_start_sec)
                .then_with(|| b.rating.cmp(&a.rating))
        });

        let mut merged: Vec<ResolvedDraftScene> = Vec::new();
        for mut item in items {
            if let Some(prev) = merged.last_mut() {
                let same_window =
                    !item.source_window.is_empty() && item.source_window == prev.source_window;
                let gap = if same_window {
                    0.0
                } else {
                    cfg.cross_window_merge_gap_sec
                };
                let raw_overlaps = item.raw_start_sec <= (prev.raw_end_sec + gap);
                let should_merge = raw_overlaps && (!same_window || item.category == prev.category);
                if should_merge {
                    prev.raw_end_sec = prev.raw_end_sec.max(item.raw_end_sec);
                    prev.end_sec = prev.end_sec.max(item.end_sec);
                    prev.start_line = prev.start_line.min(item.start_line);
                    prev.end_line = prev.end_line.max(item.end_line);
                    if item.rating > prev.rating {
                        prev.rating = item.rating;
                        prev.title = item.title;
                        prev.category = item.category;
                        prev.reason = item.reason;
                    }
                    continue;
                }
                if item.start_sec < prev.end_sec {
                    let mut midpoint = round2((prev.raw_end_sec + item.raw_start_sec) * 0.5);
                    if prev.raw_end_sec <= item.raw_start_sec {
                        midpoint = midpoint.clamp(prev.raw_end_sec, item.raw_start_sec);
                    }
                    prev.end_sec = prev.end_sec.min(midpoint);
                    item.start_sec = item.start_sec.max(midpoint);
                }
            }
            merged.push(item);
        }

        for item in merged {
            if (item.end_sec - item.start_sec) < 2.0 {
                continue;
            }
            let (chunk_slices, wall_spec, start_dt, end_dt) =
                map_interval_to_chunks(blk, item.start_sec, item.end_sec);
            let covered_lines: Vec<&TaggedLine> = blk_lines
                .iter()
                .filter(|ln| {
                    ln.block_end >= item.start_sec
                        && ln.block_start <= item.end_sec
                        && !ln.is_virtual
                })
                .collect();
            let audio_hints: Vec<String> = blk_lines
                .iter()
                .filter(|ln| ln.block_end >= item.start_sec && ln.block_start <= item.end_sec)
                .flat_map(|ln| ln.audio_tags.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();

            let mut preview = covered_lines
                .iter()
                .take(2)
                .map(|ln| ln.text.as_str())
                .collect::<Vec<_>>()
                .join(" / ");
            if preview.chars().count() > 110 {
                let clipped: String = preview.chars().take(107).collect();
                preview = format!("{}...", clipped.trim_end());
            }

            let chapter_header = format!("{}: {}", item.category, item.title);
            let chunk_specs = chunk_slices.iter().map(|s| s.spec.clone()).collect();
            final_scenes.push(CandidateItem {
                block_index: item.block_index,
                is_candidate: false,
                review_status: "gemini_refined".to_string(),
                category: item.category,
                title: Some(item.title),
                chapter_header: Some(chapter_header),
                rating: Some(item.rating),
                score: item.rating as f64,
                reason: Some(item.reason),
                start_line: Some(item.start_line),
                end_line: Some(item.end_line),
                signal_types: Vec::new(),
                start_sec: item.start_sec,
                end_sec: item.end_sec,
                start_hms: fmt_hms(item.start_sec),
                end_hms: fmt_hms(item.end_sec),
                duration_sec: round1(item.end_sec - item.start_sec),
                wallclock_start: start_dt.map(|dt| dt.format("%Y-%m-%dT%H:%M:%S").to_string()),
                wallclock_end: end_dt.map(|dt| dt.format("%Y-%m-%dT%H:%M:%S").to_string()),
                wallclock_spec: wall_spec,
                chunk_specs,
                chunks: chunk_slices,
                triggers: Vec::new(),
                audio_hints,
                preview,
                lines_affected: covered_lines
                    .into_iter()
                    .map(|ln| LineAffected {
                        line_id: Some(ln.line_id),
                        time: ln.wall_time.clone(),
                        chunk: ln.chunk.clone(),
                        start: ln.chunk_start,
                        end: ln.chunk_end,
                        text: ln.text.clone(),
                    })
                    .collect(),
            });
        }
    }

    final_scenes
}