use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use chrono::{Local, NaiveDateTime};
use regex::Regex;
use text_match::{
    extract_mentioned_cast, extract_numbers, fuzzy_score, has_cast_name_conflict,
    has_number_conflict, is_generic_speaker_role, is_stopword, names_equivalent, normalize_text,
};

use crate::{
    AiredLiveSpan, AlignedScene, AlignmentPlan, AlignmentSummary, EpisodeCue, EpisodeScene,
    EpisodeSidecar, ExclusiveSpan, LiveChunkInfo, LiveCue, MatchedCueSpan, MuteGap,
    STOP_AFFINITY_WORDS, STOP_SHINGLE_WORDS, SceneMatch, boilerplate_prefix_re, diff_secs,
    fmt_hms, fmt_iso_ms, is_boilerplate_anchor, parse_iso_dt, parse_srt_file, round1, round2,
    round3, strip_boilerplate_prefix, td_secs, tokenize, weak_hint_boilerplate_re,
    welcome_back_re, load_chunk_kept_segments, trimmed_to_orig_sec,
};

#[derive(Debug, Clone)]
pub struct AlignConfig {
    pub min_cue_score: f64,
    pub min_match_cues: usize,
    pub max_live_cluster_sec: f64,
    pub min_mono_ratio: f64,
    pub ep_start_override: Option<NaiveDateTime>,
    pub exclusive_cues: bool,
    pub exclusive_match_score: f64,
    pub min_exclusive_sec: f64,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            min_cue_score: 72.0,
            min_match_cues: 3,
            max_live_cluster_sec: 1500.0,
            min_mono_ratio: 0.60,
            ep_start_override: None,
            exclusive_cues: false,
            exclusive_match_score: 76.0,
            min_exclusive_sec: 5.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EpSearchUnit {
    pub start: f64,
    pub cue_indices: Vec<usize>,
    pub norm: String,
    pub tokens: Vec<String>,
    pub speaker_lower: String,
    pub is_bb: bool,
}

#[derive(Debug, Clone)]
pub struct LiveIndex {
    pub cues: Vec<LiveCue>,
    pub shingle_index: HashMap<String, Vec<usize>>,
    pub fallback_index: HashMap<String, Vec<usize>>,
    pub cast_names: HashSet<String>,
}

#[derive(Debug, Clone)]
struct MatchHit {
    ep_start: f64,
    live_idx: usize,
    score: f64,
    ep_indices: Vec<usize>,
    is_bb: bool,
}

#[derive(Debug, Clone, Copy)]
struct ConflictHit {
    ep_time: f64,
    live_dt: NaiveDateTime,
}

fn live_speaker_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\[([^\]]{1,32})\]\s*(.*)$").unwrap())
}

pub fn make_shingles(tokens: &[String], n: usize) -> Vec<String> {
    if tokens.len() < n || n == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for win in tokens.windows(n) {
        if win.iter().all(|w| STOP_SHINGLE_WORDS.contains(&w.as_str())) {
            continue;
        }
        out.push(win.join(" "));
    }
    out
}

pub fn make_fallback_shingles(tokens: &[String]) -> Vec<String> {
    let mut out = make_shingles(tokens, 2);
    for win in tokens.windows(3) {
        let (a, b) = (&win[0], &win[2]);
        if STOP_SHINGLE_WORDS.contains(&a.as_str()) && STOP_SHINGLE_WORDS.contains(&b.as_str()) {
            continue;
        }
        out.push(format!("{a} _ {b}"));
    }
    out
}

pub fn build_shingle_index(live_cues: &[LiveCue]) -> HashMap<String, Vec<usize>> {
    let mut idx_map: HashMap<String, Vec<usize>> = HashMap::new();
    for lc in live_cues {
        let mut sh3: BTreeSet<String> = make_shingles(&lc.tokens, 3).into_iter().collect();
        let stripped = strip_boilerplate_prefix(&lc.norm_text);
        if !stripped.is_empty() && stripped != lc.norm_text {
            sh3.extend(make_shingles(&tokenize(&stripped), 3));
        }
        for sh in sh3 {
            idx_map.entry(sh).or_default().push(lc.idx);
        }
    }
    let max_df = (live_cues.len() / 250).max(25);
    idx_map.retain(|_, v| v.len() <= max_df);
    idx_map
}

pub fn build_fallback_shingle_index(live_cues: &[LiveCue]) -> HashMap<String, Vec<usize>> {
    let mut fb_index: HashMap<String, Vec<usize>> = HashMap::new();
    for lc in live_cues {
        let stripped = strip_boilerplate_prefix(&lc.norm_text);
        let toks = if stripped.is_empty() {
            lc.tokens.clone()
        } else {
            tokenize(&stripped)
        };
        let mut shingles: BTreeSet<String> = make_fallback_shingles(&toks).into_iter().collect();
        if !stripped.is_empty() && stripped != lc.norm_text {
            shingles.extend(make_fallback_shingles(&lc.tokens));
        }
        for sh in shingles {
            fb_index.entry(sh).or_default().push(lc.idx);
        }
    }
    let max_df = (live_cues.len() / 200).max(25);
    fb_index.retain(|_, v| v.len() <= max_df);
    fb_index
}

pub fn collect_known_cast_names(
    live_cues: &[LiveCue],
    ep_cues_by_idx: Option<&HashMap<usize, &EpisodeCue>>,
) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut maybe_add = |raw: Option<&str>| {
        let Some(spk_raw) = raw else { return };
        let spk = spk_raw.trim().to_lowercase();
        if !spk.is_empty()
            && !is_generic_speaker_role(&spk)
            && !spk.contains(' ')
            && spk.chars().count() >= 3
        {
            let clean: String = spk.chars().filter(|c| c.is_ascii_lowercase()).collect();
            if clean.len() >= 3 {
                names.insert(clean);
            }
        }
    };

    for lc in live_cues {
        maybe_add(lc.speaker.as_deref());
    }
    if let Some(ep_map) = ep_cues_by_idx {
        for ec in ep_map.values() {
            maybe_add(ec.speaker.as_deref());
        }
    }
    names
}

pub fn load_livestream_cues(live_chunks: &[LiveChunkInfo]) -> Vec<LiveCue> {
    let mut live_cues = Vec::new();
    for ch in live_chunks {
        let srt_p = ch.path.with_extension("srt");
        if !srt_p.exists() {
            continue;
        }
        let Ok(raw_cues) = parse_srt_file(&srt_p) else {
            continue;
        };
        let kept_segments = load_chunk_kept_segments(&ch.path);
        for (cs, ce, raw_txt) in raw_cues {
            let mut txt = raw_txt.split_whitespace().collect::<Vec<_>>().join(" ");
            if txt.is_empty() {
                continue;
            }
            let mut spk = None;
            if let Some(caps) = live_speaker_tag_re().captures(&txt) {
                spk = Some(caps[1].trim().to_string());
                txt = caps[2].trim().to_string();
            }
            let norm = normalize_text(&txt);
            let toks = tokenize(&norm);
            if toks.is_empty() {
                continue;
            }
            let c_start = cs.max(0.0);
            let c_end = ce.max(c_start + 0.1).min(ch.duration_sec);
            let orig_start = trimmed_to_orig_sec(c_start, &kept_segments, false);
            let orig_end = trimmed_to_orig_sec(c_end, &kept_segments, true).max(orig_start + 0.1);
            let idx = live_cues.len();
            live_cues.push(LiveCue {
                idx,
                chunk_name: ch.name.clone(),
                chunk_path: ch.path.display().to_string(),
                chunk_start: round2(c_start),
                chunk_end: round2(c_end),
                wall_dt: ch.start_dt + td_secs(orig_start),
                end_dt: ch.start_dt + td_secs(orig_end),
                speaker: spk,
                text: txt,
                norm_text: norm,
                tokens: toks,
            });
        }
    }
    live_cues
}

impl LiveIndex {
    pub fn build(
        live_cues: Vec<LiveCue>,
        ep_cues_by_idx: Option<&HashMap<usize, &EpisodeCue>>,
    ) -> Self {
        let shingle_index = build_shingle_index(&live_cues);
        let fallback_index = build_fallback_shingle_index(&live_cues);
        let cast_names = collect_known_cast_names(&live_cues, ep_cues_by_idx);
        Self {
            cues: live_cues,
            shingle_index,
            fallback_index,
            cast_names,
        }
    }
}

fn is_stop_content_word(word: &str) -> bool {
    is_stopword(word) || word == "god"
}

fn has_enough_content_words(tokens: &[String], min_content_words: usize) -> bool {
    let unique: HashSet<&str> = tokens
        .iter()
        .map(String::as_str)
        .filter(|tok| !is_stop_content_word(tok))
        .collect();
    unique.len() >= min_content_words
}

fn is_big_brother_ep_cue(ec: &EpisodeCue) -> bool {
    if ec.is_big_brother {
        return true;
    }
    let spk = ec
        .speaker
        .as_deref()
        .or(ec.redbee_speaker.as_deref())
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if matches!(spk.as_str(), "big brother" | "bb") {
        return true;
    }
    boilerplate_prefix_re().is_match(ec.text.trim())
}

fn is_big_brother_live_cue(lc: &LiveCue) -> bool {
    let spk = lc.speaker.as_deref().unwrap_or("").trim().to_lowercase();
    if matches!(spk.as_str(), "big brother" | "bb") {
        return true;
    }
    boilerplate_prefix_re().is_match(&lc.norm_text)
}

pub fn build_ep_search_units(
    scene_cues: &[&EpisodeCue],
    max_merge_gap: f64,
    min_content_words: usize,
) -> Vec<EpSearchUnit> {
    let spoken: Vec<&EpisodeCue> = scene_cues
        .iter()
        .copied()
        .filter(|ec| !(ec.is_sdh_only || ec.is_narrator || ec.is_recap || ec.is_ad_replay))
        .collect();

    let mut units = Vec::new();
    for (i, ec) in spoken.iter().enumerate() {
        let raw_norm = normalize_text(&ec.text);
        let norm = strip_boilerplate_prefix(&raw_norm);
        let toks = tokenize(&norm);
        let spk = ec.speaker.as_deref().unwrap_or("").to_lowercase();
        let is_bb = is_big_brother_ep_cue(ec);

        if toks.len() >= 4
            && has_enough_content_words(&toks, min_content_words)
            && !is_boilerplate_anchor(&norm)
        {
            units.push(EpSearchUnit {
                start: ec.start,
                cue_indices: vec![ec.idx],
                norm,
                tokens: toks,
                speaker_lower: spk.clone(),
                is_bb,
            });
        }

        if let Some(nxt) = spoken.get(i + 1)
            && (nxt.start - ec.end) <= max_merge_gap
        {
            let comb_raw = normalize_text(&format!("{} {}", ec.text, nxt.text));
            let comb_norm = strip_boilerplate_prefix(&comb_raw);
            let comb_toks = tokenize(&comb_norm);
            let comb_bb = is_bb && is_big_brother_ep_cue(nxt);
            if (4..=22).contains(&comb_toks.len())
                && has_enough_content_words(&comb_toks, min_content_words)
                && !is_boilerplate_anchor(&comb_norm)
            {
                units.push(EpSearchUnit {
                    start: ec.start,
                    cue_indices: vec![ec.idx, nxt.idx],
                    norm: comb_norm,
                    tokens: comb_toks,
                    speaker_lower: spk,
                    is_bb: comb_bb,
                });
            }
        }
    }
    units
}

fn score_live_candidate(
    ep_norm: &str,
    ep_tok_len: usize,
    ep_spk: &str,
    live_cues: &[LiveCue],
    l_idx: usize,
    max_merge_gap: f64,
    cast_names: &HashSet<String>,
) -> (f64, bool) {
    let lc = &live_cues[l_idx];
    let mut candidates = vec![lc.norm_text.clone()];
    let lc_stripped = strip_boilerplate_prefix(&lc.norm_text);
    if !lc_stripped.is_empty() && lc_stripped != lc.norm_text {
        candidates.push(lc_stripped);
    }

    if lc.tokens.len() < ep_tok_len {
        if let Some(nxt) = live_cues.get(l_idx + 1) {
            let gap = diff_secs(nxt.wall_dt, lc.end_dt);
            if nxt.chunk_name == lc.chunk_name
                && (0.0..=max_merge_gap).contains(&gap)
                && (lc.tokens.len() + nxt.tokens.len()) <= ep_tok_len + 8
            {
                candidates.push(strip_boilerplate_prefix(&format!(
                    "{} {}",
                    lc.norm_text, nxt.norm_text
                )));
            }
        }
        if l_idx > 0 {
            let prev = &live_cues[l_idx - 1];
            let gap = diff_secs(lc.wall_dt, prev.end_dt);
            if prev.chunk_name == lc.chunk_name
                && (0.0..=max_merge_gap).contains(&gap)
                && (prev.tokens.len() + lc.tokens.len()) <= ep_tok_len + 8
            {
                candidates.push(strip_boilerplate_prefix(&format!(
                    "{} {}",
                    prev.norm_text, lc.norm_text
                )));
            }
        }
    }

    let (best_text, mut sc) = candidates
        .iter()
        .map(|cand| (cand.as_str(), fuzzy_score(ep_norm, cand)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or(("", 0.0));

    if !ep_spk.is_empty()
        && let Some(ref l_spk) = lc.speaker
        && ep_spk == l_spk.to_lowercase()
    {
        sc += 6.0;
    }
    sc = sc.min(100.0);

    let has_conflict = has_number_conflict(ep_norm, best_text)
        || (!cast_names.is_empty() && has_cast_name_conflict(ep_norm, best_text, cast_names));
    (sc, has_conflict)
}

pub fn match_scene_to_livestream(
    scene: &EpisodeScene,
    ep_cues_by_idx: &HashMap<usize, &EpisodeCue>,
    live: &LiveIndex,
    cfg: &AlignConfig,
) -> Option<SceneMatch> {
    if live.cues.is_empty() {
        return None;
    }

    let scene_cues: Vec<&EpisodeCue> = scene
        .cue_indices
        .iter()
        .filter_map(|i| ep_cues_by_idx.get(i).copied())
        .collect();
    let ep_units = build_ep_search_units(&scene_cues, 2.0, 2);

    let mut hits: Vec<MatchHit> = Vec::new();
    let mut conflicts: Vec<ConflictHit> = Vec::new();

    for unit in ep_units {
        let mut cand_counts: HashMap<usize, usize> = HashMap::new();
        for sh in make_shingles(&unit.tokens, 3) {
            if let Some(postings) = live.shingle_index.get(&sh) {
                for &l_idx in postings {
                    *cand_counts.entry(l_idx).or_insert(0) += 2;
                }
            }
        }

        if cand_counts.is_empty() || unit.tokens.len() <= 7 {
            for sh in make_fallback_shingles(&unit.tokens) {
                if let Some(postings) = live.fallback_index.get(&sh) {
                    for &l_idx in postings {
                        *cand_counts.entry(l_idx).or_insert(0) += 1;
                    }
                }
            }
        }

        if cand_counts.is_empty() {
            continue;
        }

        let mut top_cands: Vec<(usize, usize)> = cand_counts.into_iter().collect();
        top_cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top_cands.truncate(16);

        let mut scored_cands: Vec<(f64, usize, bool)> = Vec::new();
        for (l_idx, _) in top_cands {
            let (sc, has_conflict) = score_live_candidate(
                &unit.norm,
                unit.tokens.len(),
                &unit.speaker_lower,
                &live.cues,
                l_idx,
                2.0,
                &live.cast_names,
            );
            if has_conflict {
                if sc >= cfg.min_cue_score {
                    conflicts.push(ConflictHit {
                        ep_time: unit.start,
                        live_dt: live.cues[l_idx].wall_dt,
                    });
                }
                continue;
            }
            if sc >= cfg.min_cue_score {
                let is_bb_hit = unit.is_bb || is_big_brother_live_cue(&live.cues[l_idx]);
                scored_cands.push((sc, l_idx, is_bb_hit));
            }
        }

        scored_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (sc, l_idx, is_bb_hit) in scored_cands.into_iter().take(3) {
            hits.push(MatchHit {
                ep_start: unit.start,
                live_idx: l_idx,
                score: sc,
                ep_indices: unit.cue_indices.clone(),
                is_bb: is_bb_hit,
            });
        }
    }

    if hits.len() < 2 {
        return None;
    }

    let short_name_ep: Vec<(f64, HashSet<String>)> = if live.cast_names.is_empty() {
        Vec::new()
    } else {
        scene_cues
            .iter()
            .filter(|ec| !ec.is_sdh_only && !ec.is_narrator)
            .filter_map(|ec| {
                let en = strip_boilerplate_prefix(&normalize_text(&ec.text));
                if en.split_whitespace().count() > 6 {
                    return None;
                }
                let e_names = extract_mentioned_cast(&en, &live.cast_names);
                (!e_names.is_empty()).then_some((ec.start, e_names))
            })
            .collect()
    };

    hits.sort_by(|a, b| {
        live.cues[a.live_idx]
            .wall_dt
            .cmp(&live.cues[b.live_idx].wall_dt)
            .then_with(|| a.ep_start.total_cmp(&b.ep_start))
    });

    let mut best_cluster: Vec<MatchHit> = Vec::new();
    let mut best_cluster_weight = 0.0_f64;

    for (i, first_hit) in hits.iter().enumerate() {
        let t0 = live.cues[first_hit.live_idx].wall_dt;
        let mut raw_window: Vec<&MatchHit> = Vec::new();
        for h in &hits[i..] {
            if diff_secs(live.cues[h.live_idx].wall_dt, t0) > cfg.max_live_cluster_sec {
                break;
            }
            raw_window.push(h);
        }

        raw_window.sort_by(|a, b| {
            let sa = (a.score * 100.0).round() as i64;
            let sb = (b.score * 100.0).round() as i64;
            sb.cmp(&sa)
                .then_with(|| a.ep_indices.len().cmp(&b.ep_indices.len()))
                .then_with(|| a.live_idx.cmp(&b.live_idx))
        });

        let mut cluster: Vec<MatchHit> = Vec::new();
        let mut used_ep: HashSet<usize> = HashSet::new();
        let mut used_live: HashSet<usize> = HashSet::new();
        for h in raw_window {
            if used_live.contains(&h.live_idx)
                || h.ep_indices.iter().any(|ei| used_ep.contains(ei))
            {
                continue;
            }
            used_live.insert(h.live_idx);
            used_ep.extend(h.ep_indices.iter().copied());
            cluster.push(h.clone());
        }

        if cluster.len() < cfg.min_match_cues {
            if !(cluster.len() == 2 && cfg.min_match_cues == 3) {
                continue;
            }
            let mut by_ep_pair = cluster.clone();
            by_ep_pair.sort_by(|a, b| a.ep_start.total_cmp(&b.ep_start));
            let pair_live_dt = diff_secs(
                live.cues[by_ep_pair[1].live_idx].wall_dt,
                live.cues[by_ep_pair[0].live_idx].wall_dt,
            );
            let pair_ep_dt = by_ep_pair[1].ep_start - by_ep_pair[0].ep_start;

            let mut pair_content: HashSet<String> = HashSet::new();
            let mut pair_has_entity = false;
            for h in &by_ep_pair {
                let joined = h
                    .ep_indices
                    .iter()
                    .filter_map(|ci| ep_cues_by_idx.get(ci).map(|ec| ec.text.as_str()))
                    .collect::<Vec<_>>()
                    .join(" ");
                let t_norm = strip_boilerplate_prefix(&normalize_text(&joined));
                for w in tokenize(&t_norm) {
                    if !is_stop_content_word(&w) {
                        pair_content.insert(w);
                    }
                }
                if !extract_numbers(&t_norm).is_empty()
                    || (!live.cast_names.is_empty()
                        && !extract_mentioned_cast(&t_norm, &live.cast_names).is_empty())
                {
                    pair_has_entity = true;
                }
            }

            let min_pair_score = by_ep_pair
                .iter()
                .map(|h| h.score)
                .fold(f64::INFINITY, f64::min);
            let min_content = if pair_has_entity { 6 } else { 8 };
            if !(min_pair_score >= 92.0
                && (-5.0..=45.0).contains(&pair_live_dt)
                && (0.0..=45.0).contains(&pair_ep_dt)
                && pair_content.len() >= min_content)
            {
                continue;
            }
        }

        let mut by_ep = cluster.clone();
        by_ep.sort_by(|a, b| a.ep_start.total_cmp(&b.ep_start));
        let mono_pairs = by_ep
            .windows(2)
            .filter(|pair| {
                live.cues[pair[1].live_idx].wall_dt
                    >= live.cues[pair[0].live_idx].wall_dt - td_secs(15.0)
            })
            .count();
        let mono_ratio = (mono_pairs + 1) as f64 / by_ep.len().max(1) as f64;
        if mono_ratio < cfg.min_mono_ratio {
            continue;
        }

        let ep_min = cluster.iter().map(|h| h.ep_start).fold(f64::INFINITY, f64::min);
        let ep_max = cluster.iter().map(|h| h.ep_start).fold(f64::NEG_INFINITY, f64::max);
        let live_min = cluster.iter().map(|h| live.cues[h.live_idx].wall_dt).min().unwrap();
        let live_max = cluster.iter().map(|h| live.cues[h.live_idx].end_dt).max().unwrap();
        if (ep_max - ep_min) > 180.0 && diff_secs(live_max, live_min) < 20.0 {
            continue;
        }

        let weight: f64 =
            cluster.iter().map(|h| h.score).sum::<f64>() * (0.5 + 0.5 * mono_ratio);
        if weight > best_cluster_weight {
            best_cluster_weight = weight;
            best_cluster = cluster;
        }
    }

    if best_cluster.is_empty() {
        return None;
    }

    let has_conflict_between = |a_hit: &MatchHit, b_hit: &MatchHit| -> bool {
        let live_lo = live.cues[a_hit.live_idx]
            .wall_dt
            .min(live.cues[b_hit.live_idx].wall_dt);
        let live_hi = live.cues[a_hit.live_idx]
            .end_dt
            .max(live.cues[b_hit.live_idx].end_dt);
        let ep_lo = a_hit.ep_start.min(b_hit.ep_start) - 2.0;
        let ep_hi = a_hit.ep_start.max(b_hit.ep_start) + 2.0;
        conflicts.iter().any(|c| {
            c.live_dt >= live_lo && c.live_dt <= live_hi && c.ep_time >= ep_lo && c.ep_time <= ep_hi
        })
    };

    best_cluster.sort_by_key(|h| live.cues[h.live_idx].wall_dt);
    let mut pa_trimmed = 0usize;
    while best_cluster.len() > cfg.min_match_cues {
        let n = best_cluster.len();
        let head_gap = diff_secs(
            live.cues[best_cluster[1].live_idx].wall_dt,
            live.cues[best_cluster[0].live_idx].wall_dt,
        );
        let tail_gap = diff_secs(
            live.cues[best_cluster[n - 1].live_idx].wall_dt,
            live.cues[best_cluster[n - 2].live_idx].wall_dt,
        );

        let trim_head = head_gap > 480.0
            || has_conflict_between(&best_cluster[0], &best_cluster[1])
            || (best_cluster[0].is_bb && head_gap > 45.0);
        let trim_tail = tail_gap > 480.0
            || has_conflict_between(&best_cluster[n - 2], &best_cluster[n - 1])
            || (best_cluster[n - 1].is_bb && tail_gap > 45.0);

        if trim_head && (!trim_tail || head_gap >= tail_gap) {
            if best_cluster[0].is_bb {
                pa_trimmed += 1;
            }
            best_cluster.remove(0);
        } else if trim_tail {
            if best_cluster[n - 1].is_bb {
                pa_trimmed += 1;
            }
            best_cluster.pop();
        } else {
            break;
        }
    }

	// Trim weak 1-2 hit outer islands (max score < 84) separated by > 240s from a stronger core
    while best_cluster.len() > cfg.min_match_cues {
        let mut trimmed_island = false;
        for k in [1usize, 2] {
            if best_cluster.len() <= k || best_cluster.len() - k < cfg.min_match_cues {
                continue;
            }
            let head_island = &best_cluster[..k];
            let head_gap = diff_secs(
                live.cues[best_cluster[k].live_idx].wall_dt,
                live.cues[head_island[k - 1].live_idx].end_dt,
            );
            let head_max_score = head_island
                .iter()
                .map(|h| h.score)
                .fold(0.0_f64, f64::max);
            if head_gap > 240.0 && head_max_score < 84.0 {
                best_cluster.drain(..k);
                trimmed_island = true;
                break;
            }

            let tail_start = best_cluster.len() - k;
            let tail_island = &best_cluster[tail_start..];
            let tail_gap = diff_secs(
                live.cues[tail_island[0].live_idx].wall_dt,
                live.cues[best_cluster[tail_start - 1].live_idx].end_dt,
            );
            let tail_max_score = tail_island
                .iter()
                .map(|h| h.score)
                .fold(0.0_f64, f64::max);
            if tail_gap > 240.0 && tail_max_score < 84.0 {
                best_cluster.truncate(tail_start);
                trimmed_island = true;
                break;
            }
        }
        if !trimmed_island {
            break;
        }
    }

    // PA-template-only cluster guard
    if best_cluster.iter().all(|h| h.is_bb) {
        let cl_live_s = live.cues[best_cluster[0].live_idx].wall_dt - td_secs(20.0);
        let cl_live_e = live.cues[best_cluster[best_cluster.len() - 1].live_idx].end_dt
            + td_secs(20.0);
        let cl_ep_s = best_cluster
            .iter()
            .map(|h| h.ep_start)
            .fold(f64::INFINITY, f64::min)
            - 20.0;
        let cl_ep_e = best_cluster
            .iter()
            .map(|h| h.ep_start)
            .fold(f64::NEG_INFINITY, f64::max)
            + 20.0;

        if conflicts.iter().any(|c| {
            c.live_dt >= cl_live_s
                && c.live_dt <= cl_live_e
                && c.ep_time >= cl_ep_s
                && c.ep_time <= cl_ep_e
        }) {
            return None;
        }

        if !short_name_ep.is_empty() {
            let mut nearby_live_names = HashSet::new();
            for lc in &live.cues {
                if lc.wall_dt >= cl_live_s && lc.wall_dt <= cl_live_e && lc.tokens.len() <= 6 {
                    nearby_live_names.extend(extract_mentioned_cast(&lc.norm_text, &live.cast_names));
                }
            }
            if !nearby_live_names.is_empty() {
                let mut nearby_ep_names = HashSet::new();
                for (s_ep, e_names) in &short_name_ep {
                    if *s_ep >= cl_ep_s && *s_ep <= cl_ep_e {
                        nearby_ep_names.extend(e_names.iter().cloned());
                    }
                }
                if !nearby_ep_names.is_empty()
                    && !nearby_ep_names
                        .iter()
                        .any(|a| nearby_live_names.iter().any(|b| names_equivalent(a, b)))
                {
                    return None;
                }
            }
        }
    }

    let live_start_dt = best_cluster
        .iter()
        .map(|h| live.cues[h.live_idx].wall_dt)
        .min()
        .unwrap();
    let live_end_dt = best_cluster
        .iter()
        .map(|h| live.cues[h.live_idx].end_dt)
        .max()
        .unwrap();

    let max_internal_gap = best_cluster
        .windows(2)
        .map(|pair| {
            diff_secs(
                live.cues[pair[1].live_idx].wall_dt,
                live.cues[pair[0].live_idx].end_dt,
            )
        })
        .fold(0.0_f64, f64::max);

	let max_hit_score = best_cluster
        .iter()
        .map(|h| h.score)
        .fold(0.0_f64, f64::max);
    let matched_live_sec: f64 = best_cluster
        .iter()
        .map(|h| {
            let lc = &live.cues[h.live_idx];
            diff_secs(lc.end_dt, lc.wall_dt).max(0.0)
        })
        .sum();
    if max_hit_score < 84.0 && max_internal_gap > 180.0 {
        return None;
    }
	//Reject weak 3-cue wide-gap matches
	let avg_conf_check =
        best_cluster.iter().map(|h| h.score).sum::<f64>() / best_cluster.len().max(1) as f64;
    if best_cluster.len() <= 3 && max_internal_gap > 300.0 && avg_conf_check < 90.0 {
        return None;
    }
    if matched_live_sec < 3.0 && diff_secs(live_end_dt, live_start_dt) > 120.0 {
        return None;
    }

    let live_speech_sec: f64 = live
        .cues
        .iter()
        .filter(|lc| lc.end_dt >= live_start_dt && lc.wall_dt <= live_end_dt)
        .map(|lc| diff_secs(lc.end_dt, lc.wall_dt).max(0.0))
        .sum();
    let coverage_ratio = round3(scene.speech_sec / live_speech_sec.max(1.0));
    let avg_conf = round1(
        best_cluster.iter().map(|h| h.score).sum::<f64>() / best_cluster.len() as f64,
    );
    let has_wide_gap = max_internal_gap > 240.0 && coverage_ratio < 0.35;

    let matched_cue_spans = best_cluster
        .iter()
        .map(|h| {
            let lc = &live.cues[h.live_idx];
            let ep_start_sec = h
                .ep_indices
                .first()
                .and_then(|ci| ep_cues_by_idx.get(ci))
                .map(|ec| round3(ec.start));
            let ep_end_sec = h
                .ep_indices
                .last()
                .and_then(|ci| ep_cues_by_idx.get(ci))
                .map(|ec| round3(ec.end));
            MatchedCueSpan {
                chunk: lc.chunk_name.clone(),
                start_sec: lc.chunk_start,
                end_sec: lc.chunk_end,
                wall_iso: fmt_iso_ms(lc.wall_dt),
                end_iso: fmt_iso_ms(lc.end_dt),
                ep_start_sec,
                ep_end_sec,
                score: round1(h.score),
            }
        })
        .collect();

    Some(SceneMatch {
        live_start_iso: fmt_iso_ms(live_start_dt),
        live_end_iso: fmt_iso_ms(live_end_dt),
        live_span_sec: round1(diff_secs(live_end_dt, live_start_dt)),
        live_speech_sec: round1(live_speech_sec),
        live_coverage_ratio: coverage_ratio,
        matched_cue_count: best_cluster.len(),
        confidence: avg_conf,
        max_internal_live_gap_sec: round1(max_internal_gap.max(0.0)),
        has_wide_live_gap: has_wide_gap,
        pa_boundary_trimmed: pa_trimmed,
        matched_cue_spans,
    })
}

fn starts_with_boundary_cue(
    cue_indices: &[usize],
    ep_cues_by_idx: &HashMap<usize, &EpisodeCue>,
) -> bool {
    let mut checked = 0usize;
    for idx in cue_indices {
        let Some(c) = ep_cues_by_idx.get(idx) else {
            continue;
        };
        if c.is_sdh_only || c.text.trim().is_empty() {
            continue;
        }
        if c.is_narrator || c.is_day_marker || welcome_back_re().is_match(&c.text) {
            return true;
        }
        checked += 1;
        if checked >= 2 {
            break;
        }
    }
    false
}

pub fn consolidate_aligned_scenes(
    plan: Vec<AlignedScene>,
    scene_cue_indices: &HashMap<usize, Vec<usize>>,
    ep_cues_by_idx: &HashMap<usize, &EpisodeCue>,
    black_breaks: &[[f64; 2]],
    max_bridge_gap_sec: f64,
) -> (Vec<AlignedScene>, HashMap<usize, Vec<usize>>) {
    if plan.is_empty() {
        return (plan, HashMap::new());
    }

    let has_black = |t0: f64, t1: f64| -> bool {
        black_breaks.iter().any(|&[bs, be]| bs <= t1 && be >= t0)
    };

    let mut merged: Vec<AlignedScene> = Vec::new();
    let mut merged_cues: Vec<Vec<usize>> = Vec::new();

    for (idx, cur) in plan.iter().enumerate() {
        let cur_cues = scene_cue_indices
            .get(&cur.scene_id)
            .cloned()
            .unwrap_or_default();

        if merged.is_empty() || cur.status == "SKIP_WRAPPER" {
            merged.push(cur.clone());
            merged_cues.push(cur_cues);
            continue;
        }

        let prev_status = merged.last().unwrap().status.clone();
        if prev_status == "SKIP_WRAPPER" {
            merged.push(cur.clone());
            merged_cues.push(cur_cues);
            continue;
        }

        let prev_end = merged.last().unwrap().ep_end_sec;
        let prev_dur = merged.last().unwrap().ep_duration_sec;
        let ep_gap = cur.ep_start_sec - prev_end;
        let can_bridge = ep_gap <= max_bridge_gap_sec
            && !has_black(prev_end - 0.5, cur.ep_start_sec + 0.5)
            && !starts_with_boundary_cue(&cur_cues, ep_cues_by_idx);

        let should_merge = if can_bridge
            && prev_status == "EPISODE_ONLY"
            && cur.status == "EPISODE_ONLY"
        {
            prev_dur <= 12.0
                || cur.ep_duration_sec <= 8.0
                || (prev_dur <= 25.0 && cur.ep_duration_sec <= 25.0 && ep_gap <= 15.5)
        } else if can_bridge
            && prev_status == "MATCHED_LIVE"
            && cur.status == "EPISODE_ONLY"
            && cur.ep_duration_sec <= 6.0
        {
            let nxt_prefers_cur = plan.get(idx + 1).is_some_and(|nxt| {
                let nxt_cues = scene_cue_indices
                    .get(&nxt.scene_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                nxt.status == "EPISODE_ONLY"
                    && (nxt.ep_start_sec - cur.ep_end_sec) < ep_gap
                    && !starts_with_boundary_cue(nxt_cues, ep_cues_by_idx)
            });
            !nxt_prefers_cur
        } else {
            false
        };

        if should_merge {
            let prev = merged.last_mut().unwrap();
            prev.ep_end_sec = cur.ep_end_sec;
            prev.ep_duration_sec = round2(prev.ep_end_sec - prev.ep_start_sec);
            let spk_set: BTreeSet<String> = prev
                .speakers
                .iter()
                .chain(cur.speakers.iter())
                .cloned()
                .collect();
            prev.speakers = spk_set.into_iter().collect();
            let flag_set: BTreeSet<String> = prev
                .flags
                .iter()
                .chain(cur.flags.iter())
                .cloned()
                .collect();
            prev.flags = flag_set.into_iter().collect();
            merged_cues.last_mut().unwrap().extend(cur_cues);
        } else {
            merged.push(cur.clone());
            merged_cues.push(cur_cues);
        }
    }

    let mut new_cue_map = HashMap::new();
    for (new_idx, (item, cues)) in merged.iter_mut().zip(merged_cues).enumerate() {
        let new_id = new_idx + 1;
        item.scene_id = new_id;
        new_cue_map.insert(new_id, cues);
    }

    (merged, new_cue_map)
}

fn extract_affinity_tokens(
    cue_indices: &[usize],
    ep_cues_by_idx: &HashMap<usize, &EpisodeCue>,
) -> HashSet<String> {
    let mut toks = HashSet::new();
    for idx in cue_indices {
        let Some(c) = ep_cues_by_idx.get(idx) else {
            continue;
        };
        if c.is_sdh_only {
            continue;
        }
        for w in tokenize(&c.text) {
            if w.len() >= 4 && !STOP_AFFINITY_WORDS.contains(&w.as_str()) {
                toks.insert(w);
            }
        }
    }
    toks
}

fn find_weak_live_hint(
    cue_indices: &[usize],
    ep_cues_by_idx: &HashMap<usize, &EpisodeCue>,
    live: &LiveIndex,
    t_before: NaiveDateTime,
    t_after: NaiveDateTime,
    min_score: f64,
) -> Option<NaiveDateTime> {
    if live.cues.is_empty() || t_after <= t_before {
        return None;
    }

    let mut hits: Vec<(f64, usize, NaiveDateTime)> = Vec::new();
    for idx in cue_indices {
        let Some(ec) = ep_cues_by_idx.get(idx) else {
            continue;
        };
        if ec.is_sdh_only || ec.is_narrator || ec.is_recap || ec.is_ad_replay {
            continue;
        }
        let norm = strip_boilerplate_prefix(&normalize_text(&ec.text));
        let toks = tokenize(&norm);
        if toks.len() < 4
            || is_boilerplate_anchor(&norm)
            || weak_hint_boilerplate_re().is_match(&norm)
        {
            continue;
        }
        let content_words: HashSet<&str> = toks
            .iter()
            .map(String::as_str)
            .filter(|w| !is_stop_content_word(w) && w.len() >= 3)
            .collect();
        if content_words.len() < 2 {
            continue;
        }

        let mut cand_counts: HashMap<usize, usize> = HashMap::new();
        for sh in make_shingles(&toks, 3) {
            if let Some(postings) = live.shingle_index.get(&sh) {
                for &l_idx in postings {
                    let dt = live.cues[l_idx].wall_dt;
                    if dt >= t_before && dt <= t_after {
                        *cand_counts.entry(l_idx).or_insert(0) += 2;
                    }
                }
            }
        }
        if cand_counts.is_empty() {
            for sh in make_fallback_shingles(&toks) {
                if let Some(postings) = live.fallback_index.get(&sh) {
                    for &l_idx in postings {
                        let dt = live.cues[l_idx].wall_dt;
                        if dt >= t_before && dt <= t_after {
                            *cand_counts.entry(l_idx).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        if cand_counts.is_empty() {
            continue;
        }

        let mut top_cands: Vec<(usize, usize)> = cand_counts.into_iter().collect();
        top_cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top_cands.truncate(8);

        let ep_spk = ec.speaker.as_deref().unwrap_or("").to_lowercase();
        let mut best_sc = 0.0_f64;
        let mut best_dt = None;
        for (l_idx, _) in top_cands {
            let (sc, has_conflict) = score_live_candidate(
                &norm,
                toks.len(),
                &ep_spk,
                &live.cues,
                l_idx,
                2.0,
                &live.cast_names,
            );
            if !has_conflict && sc > best_sc {
                best_sc = sc;
                best_dt = Some(live.cues[l_idx].wall_dt);
            }
        }

        if let Some(dt) = best_dt
            && best_sc >= min_score
        {
            hits.push((best_sc.min(100.0), content_words.len(), dt));
        }
    }

    match hits.as_slice() {
        [] => None,
        [(sc, n_cw, dt)] => (*sc >= min_score.max(90.0) && *n_cw >= 3).then_some(*dt),
        _ => hits
            .into_iter()
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
            .map(|(_, _, dt)| dt),
    }
}

struct SlotBounds {
    t_before: Option<NaiveDateTime>,
    t_after: Option<NaiveDateTime>,
    anchor_a_idx: Option<usize>,
    anchor_b_idx: Option<usize>,
}

struct SlotContext<'a> {
    scene_cue_indices: &'a HashMap<usize, Vec<usize>>,
    ep_cues_by_idx: &'a HashMap<usize, &'a EpisodeCue>,
    live: &'a LiveIndex,
    live_chunks: &'a [LiveChunkInfo],
    ep_start_override: Option<NaiveDateTime>,
}

fn slot_run(
    plan: &mut [AlignedScene],
    mute_gaps: &mut [MuteGap],
    run_indices: &[usize],
    bounds: SlotBounds,
    ctx: &SlotContext<'_>,
) {
    if run_indices.is_empty() {
        return;
    }

    match (bounds.t_before, bounds.t_after) {
        // Case A: Opening unmatched scenes before first anchor
        (None, Some(t_after)) => {
            let mut cursor = ctx.ep_start_override.unwrap_or_else(|| {
                let total_dur: f64 = run_indices.iter().map(|&i| plan[i].ep_duration_sec).sum();
                t_after - td_secs(total_dur + run_indices.len() as f64 + 2.0)
            });
            for &i in run_indices {
                plan[i].insert_dt_iso = Some(fmt_iso_ms(cursor));
                plan[i].placement_reason = Some("before_first_anchor".to_string());
                cursor += td_secs((plan[i].ep_duration_sec + 1.0).max(1.0));
            }
        }
        // Case B: Trailing unmatched scenes after last anchor
        (Some(t_before), None) => {
            let mut cursor = t_before + td_secs(2.0);
            for &i in run_indices {
                let cand_idx = mute_gaps.iter().position(|g| {
                    let max_wait = if matches!(g.source.as_str(), "mute_dir" | "prod_mute") {
						7200.0
					} else {
						3600.0
					};
                    !g.claimed
                        && g.start_dt >= cursor - td_secs(30.0)
                        && diff_secs(g.start_dt, cursor) <= max_wait
                });
                if let Some(g_idx) = cand_idx {
                    let g = &mut mute_gaps[g_idx];
                    g.claimed = true;
                    plan[i].insert_dt_iso = Some(fmt_iso_ms(g.start_dt));
                    plan[i].placement_reason = Some(format!("mute_gap({})", g.source));
                    cursor = g.end_dt + td_secs(1.0);
                } else {
                    plan[i].insert_dt_iso = Some(fmt_iso_ms(cursor));
                    plan[i].placement_reason = Some("after_last_anchor".to_string());
                    cursor += td_secs(2.0);
                }
            }
        }
        // Case C: Sandwiched between Anchor A and Anchor B
        (Some(t_before), Some(t_after)) => {
            let window_gap_indices: Vec<usize> = mute_gaps
                .iter()
                .enumerate()
                .filter(|(_, g)| !g.claimed && g.end_dt > t_before && g.start_dt < t_after)
                .map(|(idx, _)| idx)
                .collect();

            let span_sec = diff_secs(t_after, t_before).max(1.0);
            let min_dt = t_before + td_secs(1.0);
            let max_dt = (t_after - td_secs(1.0)).max(min_dt);
            let mut prev_slot_dt = min_dt;

            let toks_a = bounds
                .anchor_a_idx
                .and_then(|ai| ctx.scene_cue_indices.get(&plan[ai].scene_id))
                .map(|cues| extract_affinity_tokens(cues, ctx.ep_cues_by_idx))
                .unwrap_or_default();
            let toks_b = bounds
                .anchor_b_idx
                .and_then(|bi| ctx.scene_cue_indices.get(&plan[bi].scene_id))
                .map(|cues| extract_affinity_tokens(cues, ctx.ep_cues_by_idx))
                .unwrap_or_default();
            let only_a: HashSet<String> = toks_a.difference(&toks_b).cloned().collect();
            let only_b: HashSet<String> = toks_b.difference(&toks_a).cloned().collect();

            let ep_a_end = bounds.anchor_a_idx.map(|ai| plan[ai].ep_end_sec);
            let ep_b_start = bounds.anchor_b_idx.map(|bi| plan[bi].ep_start_sec);
            let ep_span = match (ep_a_end, ep_b_start) {
                (Some(a), Some(b)) => b - a,
                _ => 0.0,
            };

            for (pos, &i) in run_indices.iter().enumerate() {
                let sc_cues = ctx
                    .scene_cue_indices
                    .get(&plan[i].scene_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let scene_dur = plan[i].ep_duration_sec.max(10.0);

                let hint_dt = find_weak_live_hint(
                    sc_cues,
                    ctx.ep_cues_by_idx,
                    ctx.live,
                    prev_slot_dt,
                    max_dt,
                    86.0,
                );

                let (target_dt, reason_tag) = if let Some(h_dt) = hint_dt {
                    (h_dt, "+hint")
                } else {
                    let mut frac = if let Some(a_end) = ep_a_end
                        && ep_span > 1.0
                    {
                        ((plan[i].ep_start_sec - a_end) / ep_span).clamp(0.05, 0.95)
                    } else {
                        (pos + 1) as f64 / (run_indices.len() + 1) as f64
                    };

                    let toks_s = extract_affinity_tokens(sc_cues, ctx.ep_cues_by_idx);
                    let ov_a = toks_s.intersection(&only_a).count();
                    let ov_b = toks_s.intersection(&only_b).count();
                    let tag = if ov_b >= ov_a + 2 {
                        frac = frac.max(0.85);
                        "+affB"
                    } else if ov_a >= ov_b + 2 {
                        frac = frac.min(0.15);
                        "+affA"
                    } else {
                        ""
                    };
                    (t_before + td_secs(span_sec * frac), tag)
                };

                let mut best_choice: Option<(f64, NaiveDateTime, usize)> = None;
                for &g_idx in &window_gap_indices {
                    let g = &mute_gaps[g_idx];
                    if g.claimed {
                        continue;
                    }
                    let avail_dt = prev_slot_dt.max(g.cursor_dt.unwrap_or(g.start_dt));
                    let rem_sec = diff_secs(g.end_dt, avail_dt);
                    if avail_dt >= max_dt || rem_sec < 10.0 {
                        continue;
                    }
                    let usable_end = avail_dt.max(g.end_dt - td_secs(scene_dur.min(rem_sec)));
                    let cand_dt = target_dt.min(usable_end).max(avail_dt).min(max_dt);
                    let mut dist_sec = diff_secs(cand_dt, target_dt).abs();
                    let is_real_mute = matches!(g.source.as_str(), "mute_dir" | "prod_mute");
					if is_real_mute && g.duration_sec >= 300.0 {
						dist_sec *= 0.35;
					}
					let source_pen = if is_real_mute { 0.0 } else { 300.0 };
					let short_gap_pen =
						if hint_dt.is_none() && g.duration_sec < 180.0 && g.source != "prod_mute" {
							900.0
						} else {
							0.0
						};
                    let fit_pen = if rem_sec >= scene_dur { 0.0 } else { 600.0 };
                    let cost = dist_sec + source_pen + short_gap_pen + fit_pen;

                    let better = best_choice.is_none_or(|(b_cost, b_dt, _)| {
                        cost.total_cmp(&b_cost).then_with(|| cand_dt.cmp(&b_dt)).is_lt()
                    });
                    if better {
                        best_choice = Some((cost, cand_dt, g_idx));
                    }
                }

                let slot_dt = if let Some((_, cand_dt, g_idx)) = best_choice {
                    let g = &mut mute_gaps[g_idx];
                    let next_cur = cand_dt + td_secs((scene_dur + 2.0).max(2.0));
                    if diff_secs(g.end_dt, next_cur) < 30.0 {
                        g.claimed = true;
                    } else {
                        g.cursor_dt = Some(next_cur);
                    }
                    plan[i].insert_dt_iso = Some(fmt_iso_ms(cand_dt));
                    plan[i].placement_reason = Some(format!("mute_gap({}{reason_tag})", g.source));
                    cand_dt
                } else {
                    let fallback_dt = target_dt.max(prev_slot_dt).min(max_dt);
                    plan[i].insert_dt_iso = Some(fmt_iso_ms(fallback_dt));
                    plan[i].placement_reason = Some(format!("between_anchors{reason_tag}"));
                    fallback_dt
                };

                prev_slot_dt = (slot_dt + td_secs(1.0)).min(max_dt);
            }
        }
        // Case D: Zero livestream matches in whole episode
        (None, None) => {
            let mut cursor = ctx
                .ep_start_override
                .or_else(|| ctx.live_chunks.first().map(|c| c.start_dt))
                .unwrap_or_else(|| Local::now().naive_local());
            for &i in run_indices {
                plan[i].insert_dt_iso = Some(fmt_iso_ms(cursor));
                plan[i].placement_reason = Some("unanchored_fallback".to_string());
                cursor += td_secs((plan[i].ep_duration_sec + 1.0).max(1.0));
            }
        }
    }
}

struct LiveTopicWindow {
    start_dt: NaiveDateTime,
    end_dt: NaiveDateTime,
    tokens: HashSet<String>,
    speakers: HashSet<String>,
    cue_indices: Vec<usize>,
}

struct FullDayTopicIndex {
    idf: HashMap<String, f64>,
    max_rare_df: usize,
    df: HashMap<String, usize>,
    windows: Vec<LiveTopicWindow>,
}

impl FullDayTopicIndex {
    fn build(live_cues: &[LiveCue]) -> Self {
        if live_cues.is_empty() {
            return Self {
                idf: HashMap::new(),
                max_rare_df: 0,
                df: HashMap::new(),
                windows: Vec::new(),
            };
        }

        // Group cues into 1-minute buckets for IDF statistics
        let mut by_min: HashMap<i64, Vec<usize>> = HashMap::new();
        for lc in live_cues {
            if lc.text.trim().eq_ignore_ascii_case("[PRODUCTION MUTE]") {
                continue;
            }
            let min_key = lc.wall_dt.and_utc().timestamp().div_euclid(60);
            by_min.entry(min_key).or_default().push(lc.idx);
        }

        let total_minutes = by_min.len().max(1);
        let mut df: HashMap<String, usize> = HashMap::new();
        for idxs in by_min.values() {
            let mut min_toks: HashSet<&str> = HashSet::new();
            for &ci in idxs {
                for w in &live_cues[ci].tokens {
                    if w.len() >= 4 && !STOP_AFFINITY_WORDS.contains(&w.as_str()) {
                        min_toks.insert(w.as_str());
                    }
                }
            }
            for w in min_toks {
                *df.entry(w.to_string()).or_insert(0) += 1;
            }
        }

        let max_rare_df = (total_minutes / 20).max(12);
        let idf: HashMap<String, f64> = df
            .iter()
            .map(|(w, &d)| {
                let score = ((total_minutes as f64 + 1.0) / (d as f64 + 1.0)).ln() + 1.0;
                (w.clone(), score)
            })
            .collect();

        // Build 120s overlapping topic windows (60s step) across the full day
        let mut min_keys: Vec<i64> = by_min.keys().copied().collect();
        min_keys.sort_unstable();
        let mut windows: Vec<LiveTopicWindow> = Vec::with_capacity(min_keys.len());
        for &mk in &min_keys {
            let mut cue_indices = Vec::new();
            for offset in [0i64, 1] {
                if let Some(idxs) = by_min.get(&(mk + offset)) {
                    cue_indices.extend_from_slice(idxs);
                }
            }
            if cue_indices.is_empty() {
                continue;
            }
            cue_indices.sort_unstable();
            let start_dt = live_cues[cue_indices[0]].wall_dt;
            let end_dt = live_cues[*cue_indices.last().unwrap()].end_dt;
            let mut tokens = HashSet::new();
            let mut speakers = HashSet::new();
            for &ci in &cue_indices {
                let lc = &live_cues[ci];
                for w in &lc.tokens {
                    if w.len() >= 4 && !STOP_AFFINITY_WORDS.contains(&w.as_str()) {
                        tokens.insert(w.clone());
                    }
                }
                if let Some(ref spk) = lc.speaker {
                    let low = spk.trim().to_lowercase();
                    if !low.is_empty() && !is_generic_speaker_role(&low) {
                        speakers.insert(low);
                    }
                }
            }
            windows.push(LiveTopicWindow {
                start_dt,
                end_dt,
                tokens,
                speakers,
                cue_indices,
            });
        }

        Self {
            idf,
            max_rare_df,
            df,
            windows,
        }
    }
}

/// Anchors a displaced `EPISODE_ONLY` scene (moved across acts by editors) to its true full-day
/// livestream continuation when rare topic words + speaker cast decisively match one window.
fn find_full_day_topic_anchor(
    cue_indices: &[usize],
    ep_cues_by_idx: &HashMap<usize, &EpisodeCue>,
    live: &LiveIndex,
    topic_idx: &FullDayTopicIndex,
) -> Option<(NaiveDateTime, NaiveDateTime)> {
    if topic_idx.windows.len() < 4 {
        return None;
    }

    let mut ep_rare: HashSet<String> = HashSet::new();
    let mut ep_speakers: HashSet<String> = HashSet::new();
    let mut ep_phrase_units: Vec<(String, usize, String)> = Vec::new();

    for idx in cue_indices {
        let Some(ec) = ep_cues_by_idx.get(idx) else {
            continue;
        };
        if ec.is_sdh_only || ec.is_narrator || ec.is_recap || ec.is_ad_replay {
            continue;
        }
        let norm = strip_boilerplate_prefix(&normalize_text(&ec.text));
        if weak_hint_boilerplate_re().is_match(&norm) || is_boilerplate_anchor(&norm) {
            continue;
        }
        let toks = tokenize(&norm);
        for w in &toks {
            if w.len() >= 4
                && !STOP_AFFINITY_WORDS.contains(&w.as_str())
                && topic_idx
                    .df
                    .get(w)
                    .is_some_and(|&d| d <= topic_idx.max_rare_df)
            {
                ep_rare.insert(w.clone());
            }
        }
        if let Some(ref spk) = ec.speaker {
            let low = spk.trim().to_lowercase();
            if !low.is_empty() && !is_generic_speaker_role(&low) {
                ep_speakers.insert(low);
            }
        }
        if toks.len() >= 4 && has_enough_content_words(&toks, 2) {
            let spk = ec.speaker.as_deref().unwrap_or("").to_lowercase();
            ep_phrase_units.push((norm, toks.len(), spk));
        }
    }

    if ep_rare.len() < 3 {
        return None;
    }

    let mut scored: Vec<(f64, NaiveDateTime, NaiveDateTime)> = Vec::new();
    for win in &topic_idx.windows {
        let shared_rare: Vec<&String> = ep_rare
            .iter()
            .filter(|w| win.tokens.contains(*w))
            .collect();
        if shared_rare.len() < 3 {
            continue;
        }

        let shared_spk = ep_speakers.intersection(&win.speakers).count();
        let has_phrase_hit = !ep_phrase_units.is_empty()
            && win.cue_indices.iter().any(|&l_idx| {
                ep_phrase_units.iter().any(|(en, et_len, es)| {
                    let (sc, conf) = score_live_candidate(
                        en,
                        *et_len,
                        es,
                        &live.cues,
                        l_idx,
                        2.0,
                        &live.cast_names,
                    );
                    !conf && sc >= 84.0
                })
            });

        if shared_rare.len() < 4 && !has_phrase_hit {
            continue;
        }

        if !win.speakers.is_empty() {
            if ep_speakers.len() >= 2 && shared_spk < 2 {
                continue;
            }
            if ep_speakers.len() == 1
                && (shared_spk < 1 || (shared_rare.len() < 5 && !has_phrase_hit))
            {
                continue;
            }
        }

        let idf_sum: f64 = shared_rare
            .iter()
            .map(|w| topic_idx.idf.get(*w).copied().unwrap_or(1.0))
            .sum();
        let total_score =
            idf_sum + (shared_spk as f64) * 3.5 + if has_phrase_hit { 6.0 } else { 0.0 };
        scored.push((total_score, win.start_dt, win.end_dt));
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let &(best_score, best_start, best_end) = scored.first()?;
    if best_score < 16.0 {
        return None;
    }

    let second_far = scored
        .iter()
        .skip(1)
        .find(|&&(_, s, _)| diff_secs(s, best_start).abs() > 600.0);
    if let Some(&(sec_score, _, _)) = second_far
        && (best_score < sec_score * 1.45 || (best_score - sec_score) < 5.0)
    {
        return None;
    }

    Some((best_start, best_end))
}

fn pa_game_call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:this is big brother|all housemates|on the sound of the klaxon|three[,\s]+two[,\s]+one|3[,\s]+2[,\s]+1|the game will begin|it(?:'s| is) time for the (?:first|next|final) game|move on to the final|team (?:green|orange)|(?:green|orange) team|you must (?:shake|pop|place)|once your balloon|vibrating platform|onion rings?|ping[- ]pong|one housemate to go|well done,?\s*housemates|vip screening|coming to cinemas|is out\.?$|wins\.?$|has collected|collected (?:one|two|three|four|five)|take your positions|leave all refreshments|make your way to the|congratulations,\s*housemates|pickers'? friday night games|free to roam the house)\b",
        )
        .unwrap()
    })
}

fn unambiguous_pa_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:on the sound of the klaxon|the game will begin|it(?:'s| is) time for the (?:first|next|final) game|move on to the final round|vibrating platform|toss onion rings|ping[- ]pong ball|one housemate to go|well done,?\s*housemates|vip screening|coming to cinemas|(?:green|orange) team wins|matty is out|^is out\.?$)\b",
        )
        .unwrap()
    })
}

fn edge_shout_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:go(?:[,\s]+go)*|go on(?:[,\s]+guys)?(?:[,\s]+come on)?|come on|keep going(?:[,\s]+keep going)*|let'?s go(?:[,\s]+\w+)*|go[,\s]+\w+[,\s]+let'?s (?:get|go)(?: it)?|(?:you|we|they'?ve?)? ?got (?:it|this)(?:[,\s]+\w+(?: and \w+)?)?|all ?right[,\s]*(?:go(?: get it)?|ready|let'?s get lost in)|drop it|where is it|it'?s on his cheek(?:[,\s]+is it)?|bring it back around|yeah+|yes+|oh+|ow+|ah+|wo+h?o*|hey+|yay+|cheers+|thanks?(?: guys)?|sorry|wrong one|i'?m out(?:[,\s]+i'?m out)*|green machine(?:[,\s]+green machine)*|hoorah(?:[,\s]+hoorah)*|lo(?:[,\s]+lo)*|low(?:[,\s]+low)*|slow|ready|no way|oh[,\s]+my god|oh[,\s]+man|oh[,\s]+no|okay[,\s]+big brother|big brother|cheeky chops|did that|intruder|lifton|charity(?:[,\s]+matty)*|matty(?:[,\s]+charity)*|maddy|pheobe|phoebe|tahlia|heath|ebony|anita|austin|ryan|marshy|kyrah)[\s!.,?]*$",
        )
        .unwrap()
    })
}

fn is_narrator_like_cue(c: &EpisodeCue, prev: Option<&EpisodeCue>) -> bool {
    if c.is_narrator {
        return true;
    }
    if let Some(p) = prev
        && p.is_narrator
        && (c.start - p.end) <= 2.0
        && (c.speaker.is_none() || c.speaker.as_deref() == Some("Big Brother"))
    {
        return true;
    }
    let low = c.text.trim().to_lowercase();
    low.starts_with("in the living room,")
        || low.starts_with("after a heated discussion")
        || low.starts_with("to prevent future ")
        || low.starts_with("since their argument")
        || low.starts_with("however, some housemates")
        || low.starts_with("however, ebony, as head housemate")
}

fn is_pa_announcement_cue(c: &EpisodeCue) -> bool {
    let t = c.text.trim();
    unambiguous_pa_re().is_match(t)
        || ((c.is_big_brother || c.speaker.as_deref() == Some("Big Brother"))
            && pa_game_call_re().is_match(t))
}

fn is_edge_shout_or_filler(c: &EpisodeCue, prev: Option<&EpisodeCue>) -> bool {
    if is_narrator_like_cue(c, prev) || is_pa_announcement_cue(c) {
        return true;
    }
    let t = c.text.trim();
    if edge_shout_re().is_match(t) {
        return true;
    }
    let toks = tokenize(t);
    toks.len() <= 2 && c.speaker.is_none()
}

fn match_text_globally_in_live(
    raw_text: &str,
    ep_spk: &str,
    live: &LiveIndex,
    min_score: f64,
    local_bounds: Option<(NaiveDateTime, NaiveDateTime)>,
) -> Option<(NaiveDateTime, NaiveDateTime, f64, usize)> {
    let raw_norm = normalize_text(raw_text);
    let stripped = strip_boilerplate_prefix(&raw_norm);
    let primary = if stripped.is_empty() {
        raw_norm.as_str()
    } else {
        stripped.as_str()
    };
    let toks = tokenize(primary);
    if toks.len() < 4 || !has_enough_content_words(&toks, 2) || is_boilerplate_anchor(primary) {
        return None;
    }

    let mut cand_counts: HashMap<usize, usize> = HashMap::new();
    for sh in make_shingles(&toks, 3) {
        if let Some(postings) = live.shingle_index.get(&sh) {
            for &l_idx in postings {
                *cand_counts.entry(l_idx).or_insert(0) += 2;
            }
        }
    }
    if cand_counts.is_empty() || toks.len() <= 8 {
        for sh in make_fallback_shingles(&toks) {
            if let Some(postings) = live.fallback_index.get(&sh) {
                for &l_idx in postings {
                    *cand_counts.entry(l_idx).or_insert(0) += 1;
                }
            }
        }
    }
    if raw_norm != primary {
        let full_toks = tokenize(&raw_norm);
        for sh in make_shingles(&full_toks, 3) {
            if let Some(postings) = live.shingle_index.get(&sh) {
                for &l_idx in postings {
                    *cand_counts.entry(l_idx).or_insert(0) += 2;
                }
            }
        }
    }
    if cand_counts.is_empty() {
        return None;
    }

    let is_in_local = |l_idx: usize| -> bool {
        local_bounds.is_some_and(|(lo, hi)| {
            let dt = live.cues[l_idx].wall_dt;
            dt >= lo && dt <= hi
        })
    };

    let mut top_cands: Vec<(usize, usize)> = cand_counts.into_iter().collect();
    top_cands.sort_by(|a, b| {
        is_in_local(b.0)
            .cmp(&is_in_local(a.0))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    top_cands.truncate(32);

    let mut best_local: Option<(NaiveDateTime, NaiveDateTime, f64, usize)> = None;
    let mut best_any: Option<(NaiveDateTime, NaiveDateTime, f64, usize)> = None;
    for (l_idx, _) in top_cands {
        let (sc, has_conflict) = score_live_candidate(
            primary,
            toks.len(),
            ep_spk,
            &live.cues,
            l_idx,
            2.0,
            &live.cast_names,
        );
        if !has_conflict && sc >= min_score {
            let lc = &live.cues[l_idx];
            if is_in_local(l_idx) && best_local.is_none_or(|(_, _, b_sc, _)| sc > b_sc) {
                best_local = Some((lc.wall_dt, lc.end_dt, sc, l_idx));
            }
            if best_any.is_none_or(|(_, _, b_sc, _)| sc > b_sc) {
                best_any = Some((lc.wall_dt, lc.end_dt, sc, l_idx));
            }
        }
    }
    best_local.or(best_any)
}

fn find_nearby_mute_gap(
    mute_gaps: &mut [MuteGap],
    lo: NaiveDateTime,
    hi: NaiveDateTime,
    target_dt: NaiveDateTime,
    scene_dur: f64,
) -> Option<(NaiveDateTime, String)> {
    let mut best: Option<(f64, NaiveDateTime, usize)> = None;
    for (idx, g) in mute_gaps.iter().enumerate() {
        if g.claimed || g.end_dt < lo || g.start_dt > hi {
            continue;
        }
        let avail = g.cursor_dt.unwrap_or(g.start_dt).max(lo);
        let rem = diff_secs(g.end_dt, avail);
        if rem < 5.0 {
            continue;
        }
        let cand = target_dt.clamp(avail, g.end_dt.min(hi));
        let dist = diff_secs(cand, target_dt).abs();
        let src_pen = if matches!(g.source.as_str(), "prod_mute" | "mute_dir") {
            0.0
        } else {
            120.0
        };
        let cost = dist + src_pen;
        if best.is_none_or(|(bc, _, _)| cost < bc) {
            best = Some((cost, cand, idx));
        }
    }
    let (_, slot_dt, g_idx) = best?;
    let g = &mut mute_gaps[g_idx];
    let next_cur = slot_dt + td_secs((scene_dur + 2.0).max(2.0));
    if diff_secs(g.end_dt, next_cur) < 20.0 {
        g.claimed = true;
    } else {
        g.cursor_dt = Some(next_cur);
    }
    Some((slot_dt, g.source.clone()))
}

struct ExclusiveExtractCtx<'a> {
    ep_id: &'a str,
    ep_cues_by_idx: &'a HashMap<usize, &'a EpisodeCue>,
    live: &'a LiveIndex,
    cfg: &'a AlignConfig,
}

/// Extracts only unmatched exclusive cue spans (standalone DRs, embedded DR cutaways, blackouts,
/// and mid-conversation mutes) from any non-wrapper episode scene without modifying spoken live chunks.
fn extract_exclusive_spans_for_scene(
    scene: &AlignedScene,
    cue_indices: &[usize],
    mute_gaps: &mut [MuteGap],
    used_stamps: &mut HashSet<String>,
    ctx: &ExclusiveExtractCtx<'_>,
) -> Vec<ExclusiveSpan> {
    if scene.status == "SKIP_WRAPPER" {
        return Vec::new();
    }

    let cues: Vec<&EpisodeCue> = cue_indices
        .iter()
        .filter_map(|i| ctx.ep_cues_by_idx.get(i).copied())
        .filter(|c| {
            !(c.is_sdh_only
                || c.is_recap
                || c.is_outro
                || c.is_ad_replay
                || c.text.trim().is_empty())
        })
        .collect();
    if cues.is_empty() {
        return Vec::new();
    }

    let is_narr_flags: Vec<bool> = cues
        .iter()
        .enumerate()
        .map(|(i, c)| is_narrator_like_cue(c, i.checked_sub(1).map(|p| cues[p])))
        .collect();

    // EPISODE_ONLY fast path: Pass 1 already confirmed no livestream match and Pass 2 placed it.
    // Never run global live-carving on EPISODE_ONLY scenes; just trim narrator/PA edges and emit 1 span.
    if scene.status == "EPISODE_ONLY" {
        let mut lo = 0usize;
        let mut hi = cues.len() - 1;
        while lo <= hi && (is_narr_flags[lo] || is_pa_announcement_cue(cues[lo])) {
            lo += 1;
        }
        while hi >= lo && (is_narr_flags[hi] || is_pa_announcement_cue(cues[hi])) {
            if hi == 0 {
                lo = 1;
                break;
            }
            hi -= 1;
        }
        if lo > hi {
            return Vec::new();
        }
        let slice = &cues[lo..=hi];
        let ep_s = if lo == 0 {
            scene.ep_start_sec
        } else {
            round3((slice[0].start - 0.25).max(cues[lo - 1].end).max(scene.ep_start_sec))
        };
        let ep_e = if hi + 1 == cues.len() {
            scene.ep_end_sec
        } else {
            round3((slice.last().unwrap().end + 0.30).min(cues[hi + 1].start).min(scene.ep_end_sec))
        };
        let dur = round2(ep_e - ep_s);
        let content_words: HashSet<String> = (lo..=hi)
            .filter(|&k| !is_narr_flags[k])
            .flat_map(|k| tokenize(&cues[k].text))
            .filter(|w| !is_stop_content_word(w) && w.len() >= 3)
            .collect();
        if dur < ctx.cfg.min_exclusive_sec || content_words.len() < 5 {
            return Vec::new();
        }
        let Some(mut dt) = scene
            .insert_dt_iso
            .as_deref()
            .and_then(|s| parse_iso_dt(s).ok())
        else {
            return Vec::new();
        };
        while !used_stamps.insert(dt.format("%Y%m%d_%H%M%S").to_string()) {
            dt += td_secs(1.0);
        }
        let has_real_bb = (lo..=hi).any(|k| {
            !is_narr_flags[k]
                && !is_pa_announcement_cue(cues[k])
                && cues[k].is_big_brother
                && tokenize(&cues[k].text).len() >= 4
        });
        let hm_mentions_bb = (lo..=hi).any(|k| {
            !is_narr_flags[k]
                && !cues[k].is_big_brother
                && cues[k].text.to_lowercase().contains("big brother")
        });
        let kind = if scene.kind == "DIARY_ROOM" || has_real_bb || hm_mentions_bb {
            "DIARY_ROOM".to_string()
        } else {
            scene.kind.clone()
        };
        let speakers: Vec<String> = slice
            .iter()
            .filter_map(|c| c.speaker.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut preview: String = (lo..=hi)
            .filter(|&k| !is_narr_flags[k])
            .take(2)
            .map(|k| cues[k].text.as_str())
            .collect::<Vec<_>>()
            .join(" / ");
        if preview.chars().count() > 105 {
            let clipped: String = preview.chars().take(102).collect();
            preview = format!("{}...", clipped.trim_end());
        }
        let target_name = format!(
            "chunk_{}_{}_{:02}.mp4",
            dt.format("%Y%m%d_%H%M%S"),
            ctx.ep_id,
            scene.scene_id
        );
        return vec![ExclusiveSpan {
            ep_start_sec: ep_s,
            ep_end_sec: ep_e,
            ep_duration_sec: dur,
            cue_count: slice.len(),
            kind,
            speakers,
            preview,
            insert_dt_iso: fmt_iso_ms(dt),
            placement_reason: scene
                .placement_reason
                .clone()
                .unwrap_or_else(|| "exclusive_scene".to_string()),
            target_chunk_name: target_name,
        }];
    }

    // Tight local livestream window for MATCHED_LIVE scenes (Pass 1 live span +/- 2 min)
    let local_bounds: Option<(NaiveDateTime, NaiveDateTime)> = if let Some(ref m) = scene.matched
        && let (Ok(ls), Ok(le)) = (parse_iso_dt(&m.live_start_iso), parse_iso_dt(&m.live_end_iso))
    {
        Some((ls - td_secs(120.0), le + td_secs(120.0)))
    } else {
        None
    };

    let in_local = |dt: NaiveDateTime| -> bool {
        local_bounds.is_some_and(|(lo, hi)| dt >= lo && dt <= hi)
    };

    // 1a. Seed directly from Pass 1 matched_cue_spans so cues matched at 72..76% never leak back out
    // Tuple: (wall_start, wall_end, score, live_cue_idx_or_usize_max)
    let mut live_hits: Vec<Option<(NaiveDateTime, NaiveDateTime, f64, usize)>> =
        vec![None; cues.len()];
    let mut hit_is_verified: Vec<bool> = vec![false; cues.len()];
    if let Some(ref m) = scene.matched {
        for (sp_i, sp) in m.matched_cue_spans.iter().enumerate() {
            let (Some(es), Some(ee)) = (sp.ep_start_sec, sp.ep_end_sec) else {
                continue;
            };
            let (Ok(ws), Ok(we)) = (parse_iso_dt(&sp.wall_iso), parse_iso_dt(&sp.end_iso)) else {
                continue;
            };
            let synth_idx = usize::MAX - sp_i;
            for (i, ec) in cues.iter().enumerate() {
                if ec.end >= es - 0.25 && ec.start <= ee + 0.25 {
                    if live_hits[i].is_none_or(|(_, _, s, _)| sp.score > s) {
                        live_hits[i] = Some((ws, we, sp.score, synth_idx));
                    }
                    hit_is_verified[i] = true;
                }
            }
        }
    }

    // 1b. Single-cue global match (preferring local_bounds; never re-matching PA catchphrases)
    for (i, ec) in cues.iter().enumerate() {
        if live_hits[i].is_some() || is_narr_flags[i] || is_pa_announcement_cue(ec) {
            continue;
        }
        let ep_spk = ec.speaker.as_deref().unwrap_or("").to_lowercase();
        if let Some((ws, we, sc, l_idx)) = match_text_globally_in_live(
            &ec.text,
            &ep_spk,
            ctx.live,
            ctx.cfg.exclusive_match_score,
            local_bounds,
        ) {
            let cw = tokenize(&ec.text)
                .into_iter()
                .filter(|w| !is_stop_content_word(w) && w.len() >= 3)
                .collect::<HashSet<_>>()
                .len();
            live_hits[i] = Some((ws, we, sc, l_idx));
            if in_local(ws) && (sc >= 84.0 || cw >= 3) {
                hit_is_verified[i] = true;
            }
        }
    }

    // 1c. Adjacent unmatched pair match (both halves must share content tokens with the live hit)
    for i in 0..cues.len().saturating_sub(1) {
        if live_hits[i].is_some()
            || live_hits[i + 1].is_some()
            || is_narr_flags[i]
            || is_narr_flags[i + 1]
            || is_pa_announcement_cue(cues[i])
            || is_pa_announcement_cue(cues[i + 1])
        {
            continue;
        }
        let (ec, nxt) = (cues[i], cues[i + 1]);
        if (nxt.start - ec.end) > 2.5 {
            continue;
        }
        let ep_spk = ec.speaker.as_deref().unwrap_or("").to_lowercase();
        let comb = format!("{} {}", ec.text, nxt.text);
        if let Some((ws, we, sc, l_idx)) = match_text_globally_in_live(
            &comb,
            &ep_spk,
            ctx.live,
            ctx.cfg.exclusive_match_score,
            local_bounds,
        ) {
            let mut live_toks: HashSet<&str> = ctx.live.cues[l_idx]
                .tokens
                .iter()
                .map(String::as_str)
                .collect();
            if l_idx > 0
                && ctx.live.cues[l_idx - 1].chunk_name == ctx.live.cues[l_idx].chunk_name
            {
                live_toks.extend(ctx.live.cues[l_idx - 1].tokens.iter().map(String::as_str));
            }
            if let Some(lnxt) = ctx.live.cues.get(l_idx + 1)
                && lnxt.chunk_name == ctx.live.cues[l_idx].chunk_name
            {
                live_toks.extend(lnxt.tokens.iter().map(String::as_str));
            }
            let a_hits = tokenize(&ec.text)
                .iter()
                .any(|t| !is_stop_content_word(t) && live_toks.contains(t.as_str()));
            let b_hits = tokenize(&nxt.text)
                .iter()
                .any(|t| !is_stop_content_word(t) && live_toks.contains(t.as_str()));
            if a_hits && b_hits {
                live_hits[i] = Some((ws, we, sc, l_idx));
                live_hits[i + 1] = Some((ws, we, sc, l_idx));
                if in_local(ws) {
                    hit_is_verified[i] = true;
                    hit_is_verified[i + 1] = true;
                }
            }
        }
    }

    // 1d. Corroboration guard:
    //     Unverified hits (outside local_bounds, or weak local hits) must be corroborated by a
    //     DIFFERENT live cue index (other_l_idx != l_idx) within 90s so 1c pair matches can't
    //     corroborate themselves.
    let snapshot: Vec<Option<(NaiveDateTime, f64, usize)>> = live_hits
        .iter()
        .map(|h| h.map(|(ws, _, sc, l_idx)| (ws, sc, l_idx)))
        .collect();
    for i in 0..live_hits.len() {
        if hit_is_verified[i] {
            continue;
        }
        let Some((ws, _, sc, l_idx)) = live_hits[i] else {
            continue;
        };
        let has_corroboration = sc >= 82.0
            && snapshot.iter().enumerate().any(|(j, other)| {
                j != i
                    && other.is_some_and(|(ows, osc, ol_idx)| {
                        ol_idx != l_idx && osc >= 82.0 && diff_secs(ows, ws).abs() <= 90.0
                    })
            });
        let cw_count = tokenize(&cues[i].text)
            .into_iter()
            .filter(|w| !is_stop_content_word(w) && w.len() >= 3)
            .collect::<HashSet<_>>()
            .len();
        if has_corroboration || (sc >= 92.0 && cw_count >= 6) {
            hit_is_verified[i] = true;
        } else {
            live_hits[i] = None;
        }
    }

    // 2. Bridge narrow unmatched gaps between live-matched cues so montage scraps don't leak
    let mut is_live: Vec<bool> = live_hits.iter().map(Option::is_some).collect();
    let live_positions: Vec<usize> = is_live
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();
    for pair in live_positions.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if b <= a + 1 {
            continue;
        }
        let mid = &cues[(a + 1)..b];
        let mid_dur = mid.last().unwrap().end - mid[0].start;
        let non_narr = ((a + 1)..b)
            .filter(|&k| !is_narr_flags[k] && !is_pa_announcement_cue(cues[k]))
            .count();
        let mid_words: HashSet<String> = ((a + 1)..b)
            .filter(|&k| !is_narr_flags[k] && !is_pa_announcement_cue(cues[k]))
            .flat_map(|k| tokenize(&cues[k].text))
            .filter(|w| !is_stop_content_word(w) && w.len() >= 3)
            .collect();
        if mid_dur < ctx.cfg.min_exclusive_sec || non_narr < 2 || mid_words.len() < 5 {
            for slot in &mut is_live[(a + 1)..b] {
                *slot = true;
            }
        }
    }

    // 3. Collect surviving contiguous unmatched spans
    let mut raw_runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start: Option<usize> = None;
    for (i, &matched) in is_live.iter().enumerate() {
        if !matched {
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(rs) = run_start.take() {
            raw_runs.push((rs, i - 1));
        }
    }
    if let Some(rs) = run_start {
        raw_runs.push((rs, cues.len() - 1));
    }

    let mut spans: Vec<ExclusiveSpan> = Vec::new();
    let mut last_local_ins_dt: Option<NaiveDateTime> = None;

    for (orig_lo, orig_hi) in raw_runs {
        // Trim leading/trailing narrator intros, PA game calls, and short game-shouting filler
        let mut lo = orig_lo;
        let mut hi = orig_hi;
        while lo <= hi && is_edge_shout_or_filler(cues[lo], lo.checked_sub(1).map(|p| cues[p])) {
            lo += 1;
        }
        while hi >= lo && is_edge_shout_or_filler(cues[hi], hi.checked_sub(1).map(|p| cues[p])) {
            if hi == 0 {
                lo = 1;
                break;
            }
            hi -= 1;
        }
        if lo > hi {
            continue;
        }

        let slice = &cues[lo..=hi];
        let hm_indices: Vec<usize> = (lo..=hi)
            .filter(|&k| {
                !is_narr_flags[k] && !cues[k].is_big_brother && !is_pa_announcement_cue(cues[k])
            })
            .collect();
        let housemate_cues = hm_indices.len();
        if housemate_cues == 0 {
            continue;
        }

        let non_narr_indices: Vec<usize> = (lo..=hi)
            .filter(|&k| !is_narr_flags[k] && !is_pa_announcement_cue(cues[k]))
            .collect();
        let words: HashSet<String> = non_narr_indices
            .iter()
            .flat_map(|&k| tokenize(&cues[k].text))
            .filter(|w| !is_stop_content_word(w) && w.len() >= 3)
            .collect();

        let total_hm_words: usize = hm_indices
            .iter()
            .map(|&k| tokenize(&cues[k].text).len())
            .sum();
        let max_hm_words: usize = hm_indices
            .iter()
            .map(|&k| tokenize(&cues[k].text).len())
            .max()
            .unwrap_or(0);
        let avg_hm_words = total_hm_words as f64 / housemate_cues.max(1) as f64;

        let min_s = if lo > 0 {
            cues[lo - 1].end
        } else {
            scene.ep_start_sec
        };
        let max_e = if hi + 1 < cues.len() {
            cues[hi + 1].start
        } else {
            scene.ep_end_sec
        };
        let ep_s = round3((slice[0].start - 0.25).max(min_s).max(scene.ep_start_sec));
        let ep_e = round3(
            (slice.last().unwrap().end + 0.30)
                .min(max_e)
                .min(scene.ep_end_sec),
        );
        let dur = round2(ep_e - ep_s);

        let has_real_bb = (lo..=hi).any(|k| {
            !is_narr_flags[k]
                && !is_pa_announcement_cue(cues[k])
                && cues[k].is_big_brother
                && tokenize(&cues[k].text).len() >= 4
        });
        let hm_mentions_bb = hm_indices
            .iter()
            .any(|&k| cues[k].text.to_lowercase().contains("big brother"));
        let is_dr = scene.kind == "DIARY_ROOM"
            || (housemate_cues >= 1 && (has_real_bb || hm_mentions_bb));

        if dur < ctx.cfg.min_exclusive_sec {
            continue;
        }
        if is_dr {
            if words.len() < 6 {
                continue;
            }
        } else if housemate_cues < 2
            || words.len() < 8
            || (avg_hm_words < 4.5 && max_hm_words < 8)
        {
            continue;
        }

        // Anchor to adjacent verified live-matched cues right before/after this exclusive run
        let prev_live = (0..orig_lo).rev().find_map(|k| live_hits[k]);
        let next_live = ((orig_hi + 1)..cues.len()).find_map(|k| live_hits[k]);

        let (mut ins_dt, reason) = match (prev_live, next_live) {
            (Some((_, p_end, _, _)), Some((n_start, _, _, _)))
                if (-5.0..=600.0).contains(&diff_secs(n_start, p_end)) =>
            {
                let target = (p_end + td_secs(1.0)).min(n_start);
                if let Some((g_dt, src)) = find_nearby_mute_gap(
                    mute_gaps,
                    p_end - td_secs(15.0),
                    n_start + td_secs(15.0),
                    target,
                    dur,
                ) {
                    (g_dt, format!("mid_scene_mute({src})"))
                } else {
                    (target, "mid_scene_anchor".to_string())
                }
            }
            (Some((_, p_end, _, _)), _) => {
                let target = p_end + td_secs(1.0);
                if let Some((g_dt, src)) = find_nearby_mute_gap(
                    mute_gaps,
                    p_end - td_secs(10.0),
                    p_end + td_secs(120.0),
                    target,
                    dur,
                ) {
                    (g_dt, format!("after_live_mute({src})"))
                } else {
                    (target, "after_live_cue".to_string())
                }
            }
            (_, Some((n_start, _, _, _))) => {
                let target = n_start - td_secs(dur + 1.0);
                if let Some((g_dt, src)) = find_nearby_mute_gap(
                    mute_gaps,
                    n_start - td_secs(120.0),
                    n_start + td_secs(10.0),
                    target,
                    dur,
                ) {
                    (g_dt, format!("before_live_mute({src})"))
                } else {
                    (target, "before_live_cue".to_string())
                }
            }
            (None, None) => {
                let Some(dt) = scene
                    .insert_dt_iso
                    .as_deref()
                    .and_then(|s| parse_iso_dt(s).ok())
                else {
                    continue;
                };
                (
                    dt,
                    scene
                        .placement_reason
                        .clone()
                        .unwrap_or_else(|| "scene_anchor".to_string()),
                )
            }
        };

        // Keep multiple local spans from the same MATCHED_LIVE scene monotonic in time
        if in_local(ins_dt) {
            if let Some(prev_dt) = last_local_ins_dt
                && ins_dt < prev_dt
            {
                ins_dt = prev_dt + td_secs(1.0);
            }
            last_local_ins_dt = Some(ins_dt);
        }

        while !used_stamps.insert(ins_dt.format("%Y%m%d_%H%M%S").to_string()) {
            ins_dt += td_secs(1.0);
        }

        let speakers: Vec<String> = slice
            .iter()
            .filter_map(|c| c.speaker.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut preview: String = (lo..=hi)
            .filter(|&k| !is_narr_flags[k])
            .take(2)
            .map(|k| cues[k].text.as_str())
            .collect::<Vec<_>>()
            .join(" / ");
        if preview.chars().count() > 105 {
            let clipped: String = preview.chars().take(102).collect();
            preview = format!("{}...", clipped.trim_end());
        }
        let kind = if is_dr {
            "DIARY_ROOM".to_string()
        } else if scene.kind == "STAGE" {
            "STAGE".to_string()
        } else {
            "EXCLUSIVE_CLIP".to_string()
        };

        let part_idx = spans.len() + 1;
        let target_name = format!(
            "chunk_{}_{}_{:02}{part_idx:02}.mp4",
            ins_dt.format("%Y%m%d_%H%M%S"),
            ctx.ep_id,
            scene.scene_id
        );
        spans.push(ExclusiveSpan {
            ep_start_sec: ep_s,
            ep_end_sec: ep_e,
            ep_duration_sec: dur,
            cue_count: slice.len(),
            kind,
            speakers,
            preview,
            insert_dt_iso: fmt_iso_ms(ins_dt),
            placement_reason: reason,
            target_chunk_name: target_name,
        });
    }

    spans
}

pub fn align_episode_to_livestream(
    sidecar: &EpisodeSidecar,
    live_chunks: &[LiveChunkInfo],
    mute_gaps: &mut [MuteGap],
    cfg: &AlignConfig,
) -> AlignmentPlan {
    let ep_cues_by_idx: HashMap<usize, &EpisodeCue> =
        sidecar.cues.iter().map(|c| (c.idx, c)).collect();
    let live_cues = load_livestream_cues(live_chunks);
    let live = LiveIndex::build(live_cues, Some(&ep_cues_by_idx));

    println!(
        "[Align] Indexed {} livestream cue(s) across {} chunk(s) and {} mute/gap window(s).",
        live.cues.len(),
        live_chunks.len(),
        mute_gaps.len()
    );

    let raw_scene_cues: HashMap<usize, Vec<usize>> = sidecar
        .scenes
        .iter()
        .map(|sc| (sc.scene_id, sc.cue_indices.clone()))
        .collect();

    // Pass 1: Match each non-wrapper scene to livestream
    let mut plan: Vec<AlignedScene> = Vec::with_capacity(sidecar.scenes.len());
    for sc in &sidecar.scenes {
        let mut entry = AlignedScene {
            scene_id: sc.scene_id,
            ep_start_sec: sc.start_sec,
            ep_end_sec: sc.end_sec,
            ep_duration_sec: round2(sc.end_sec - sc.start_sec),
            kind: sc.kind.clone(),
            day_hint: sc.day_hint.clone(),
            flags: sc.flags.clone(),
            speakers: sc.speakers.clone(),
            preview: sc.preview.clone(),
            status: if sc.kind == "WRAPPER" {
                "SKIP_WRAPPER".to_string()
            } else {
                "EPISODE_ONLY".to_string()
            },
            matched: None,
            insert_dt_iso: None,
            placement_reason: None,
            out_of_order: false,
            target_chunk_name: None,
            exclusive_spans: Vec::new(),
        };

        if sc.kind != "WRAPPER"
            && let Some(m) = match_scene_to_livestream(sc, &ep_cues_by_idx, &live, cfg)
        {
            entry.status = "MATCHED_LIVE".to_string();
            entry.insert_dt_iso = Some(m.live_start_iso.clone());
            entry.placement_reason = Some("matched_live".to_string());
            entry.matched = Some(m);
        }
        plan.push(entry);
    }

    let (mut plan, scene_cue_indices) = consolidate_aligned_scenes(
        plan,
        &raw_scene_cues,
        &ep_cues_by_idx,
        &sidecar.black_breaks,
        18.0,
    );

    // Flag out-of-order flashback matches
    let mut last_anchor_dt: Option<NaiveDateTime> = None;
    for item in &mut plan {
        if item.status == "MATCHED_LIVE"
            && let Some(ref m) = item.matched
            && let Ok(cur_dt) = parse_iso_dt(&m.live_start_iso)
        {
            if let Some(last_dt) = last_anchor_dt
                && cur_dt < last_dt - td_secs(15.0 * 60.0)
            {
                item.out_of_order = true;
            } else {
                last_anchor_dt = Some(last_anchor_dt.map_or(cur_dt, |l| l.max(cur_dt)));
            }
        }
    }

    // Pass 1.5: Full-day topic + speaker-cast continuation anchor for displaced EPISODE_ONLY scenes
    let topic_idx = FullDayTopicIndex::build(&live.cues);
    for item in &mut plan {
        if item.status != "EPISODE_ONLY" {
            continue;
        }
        let sc_cues = scene_cue_indices
            .get(&item.scene_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if let Some((win_start, _)) =
            find_full_day_topic_anchor(sc_cues, &ep_cues_by_idx, &live, &topic_idx)
        {
            let target = win_start - td_secs(1.0);
            if let Some((gap_dt, src)) = find_nearby_mute_gap(
                mute_gaps,
                win_start - td_secs(180.0),
                win_start + td_secs(30.0),
                target,
                item.ep_duration_sec.max(10.0),
            ) {
                item.insert_dt_iso = Some(fmt_iso_ms(gap_dt));
                item.placement_reason = Some(format!("full_day_topic_anchor({src})"));
            } else {
                item.insert_dt_iso = Some(fmt_iso_ms(target));
                item.placement_reason = Some("full_day_topic_anchor".to_string());
            }
        }
    }

    // Pass 2: Chronologically slot remaining EPISODE_ONLY scenes between matched anchors
    let anchor_indices: Vec<usize> = plan
        .iter()
        .enumerate()
        .filter(|(_, it)| it.status == "MATCHED_LIVE" && !it.out_of_order)
        .map(|(i, _)| i)
        .collect();

    let slot_ctx = SlotContext {
        scene_cue_indices: &scene_cue_indices,
        ep_cues_by_idx: &ep_cues_by_idx,
        live: &live,
        live_chunks,
        ep_start_override: cfg.ep_start_override,
    };

    if anchor_indices.is_empty() {
        let run: Vec<usize> = (0..plan.len())
            .filter(|&i| plan[i].status == "EPISODE_ONLY" && plan[i].insert_dt_iso.is_none())
            .collect();
        slot_run(
            &mut plan,
            mute_gaps,
            &run,
            SlotBounds {
                t_before: None,
                t_after: None,
                anchor_a_idx: None,
                anchor_b_idx: None,
            },
            &slot_ctx,
        );
    } else {
        let first_a = anchor_indices[0];
        let run_before: Vec<usize> = (0..first_a)
            .filter(|&i| plan[i].status == "EPISODE_ONLY" && plan[i].insert_dt_iso.is_none())
            .collect();
        let t_first = plan[first_a]
            .matched
            .as_ref()
            .and_then(|m| parse_iso_dt(&m.live_start_iso).ok());
        slot_run(
            &mut plan,
            mute_gaps,
            &run_before,
            SlotBounds {
                t_before: None,
                t_after: t_first,
                anchor_a_idx: None,
                anchor_b_idx: None,
            },
            &slot_ctx,
        );

        for pair in anchor_indices.windows(2) {
            let (a_idx, b_idx) = (pair[0], pair[1]);
            let run: Vec<usize> = ((a_idx + 1)..b_idx)
                .filter(|&i| plan[i].status == "EPISODE_ONLY" && plan[i].insert_dt_iso.is_none())
                .collect();
            let t_before = plan[a_idx]
                .matched
                .as_ref()
                .and_then(|m| parse_iso_dt(&m.live_end_iso).ok());
            let t_after = plan[b_idx]
                .matched
                .as_ref()
                .and_then(|m| parse_iso_dt(&m.live_start_iso).ok());
            slot_run(
                &mut plan,
                mute_gaps,
                &run,
                SlotBounds {
                    t_before,
                    t_after,
                    anchor_a_idx: Some(a_idx),
                    anchor_b_idx: Some(b_idx),
                },
                &slot_ctx,
            );
        }

        let last_a = anchor_indices[anchor_indices.len() - 1];
        let run_after: Vec<usize> = ((last_a + 1)..plan.len())
            .filter(|&i| plan[i].status == "EPISODE_ONLY" && plan[i].insert_dt_iso.is_none())
            .collect();
        let t_last = plan[last_a]
            .matched
            .as_ref()
            .and_then(|m| parse_iso_dt(&m.live_end_iso).ok());
        slot_run(
            &mut plan,
            mute_gaps,
            &run_after,
            SlotBounds {
                t_before: t_last,
                t_after: None,
                anchor_a_idx: None,
                anchor_b_idx: None,
            },
            &slot_ctx,
        );
    }

    // Ensure strictly unique chunk timestamps for scene-level targets
    let mut used_stamps: HashSet<String> = HashSet::new();
    for item in &mut plan {
        if item.status == "SKIP_WRAPPER" {
            continue;
        }
        let Some(ref iso) = item.insert_dt_iso else {
            continue;
        };
        let Ok(mut dt) = parse_iso_dt(iso) else {
            continue;
        };
        while !used_stamps.insert(dt.format("%Y%m%d_%H%M%S").to_string()) {
            dt += td_secs(1.0);
        }
        item.insert_dt_iso = Some(fmt_iso_ms(dt));
        item.target_chunk_name = Some(format!(
            "chunk_{}_{}_{:02}.mp4",
            dt.format("%Y%m%d_%H%M%S"),
            sidecar.episode_id,
            item.scene_id
        ));
    }

    // Pass 3: Cue-level exclusive extraction when --exclusive-cues is enabled
    if cfg.exclusive_cues {
        let mut ex_stamps: HashSet<String> = HashSet::new();
        let ex_ctx = ExclusiveExtractCtx {
            ep_id: &sidecar.episode_id,
            ep_cues_by_idx: &ep_cues_by_idx,
            live: &live,
            cfg,
        };
        for item in &mut plan {
            let sc_cues = scene_cue_indices
                .get(&item.scene_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            item.exclusive_spans = extract_exclusive_spans_for_scene(
                item,
                sc_cues,
                mute_gaps,
                &mut ex_stamps,
                &ex_ctx,
            );
        }
    }

    let aired_live_spans: Vec<AiredLiveSpan> = plan
        .iter()
        .filter_map(|it| {
            if it.status != "MATCHED_LIVE" {
                return None;
            }
            let m = it.matched.as_ref()?;
            Some(AiredLiveSpan {
                scene_id: it.scene_id,
                live_start_iso: m.live_start_iso.clone(),
                live_end_iso: m.live_end_iso.clone(),
                live_coverage_ratio: m.live_coverage_ratio,
                confidence: m.confidence,
                matched_cue_spans: m.matched_cue_spans.clone(),
            })
        })
        .collect();

    let total_exclusive_spans: usize = plan.iter().map(|x| x.exclusive_spans.len()).sum();
    let summary = AlignmentSummary {
        total_scenes: plan.len(),
        matched_live: plan.iter().filter(|x| x.status == "MATCHED_LIVE").count(),
        episode_only: plan.iter().filter(|x| x.status == "EPISODE_ONLY").count(),
        skipped_wrappers: plan.iter().filter(|x| x.status == "SKIP_WRAPPER").count(),
        exclusive_spans: total_exclusive_spans,
    };

    AlignmentPlan {
        schema_version: 1,
        episode_id: sidecar.episode_id.clone(),
        generated_at: Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        video_path: sidecar.video_path.clone(),
        srt_path: sidecar.srt_path.clone(),
        sidecar_path: None,
        exclusive_cues: cfg.exclusive_cues,
        summary,
        aired_live_spans,
        scenes: plan,
    }
}

pub fn print_alignment_table(alignment: &AlignmentPlan) {
    let s = &alignment.summary;
    if alignment.exclusive_cues {
        println!(
            "\n=== Alignment Plan (EXCLUSIVE-CUES): {} (exclusive_spans={}, matched={}, ep_only={}, wrappers={}) ===",
            alignment.episode_id, s.exclusive_spans, s.matched_live, s.episode_only, s.skipped_wrappers
        );
    } else {
        println!(
            "\n=== Alignment Plan: {} (matched={}, ep_only={}, wrappers={}) ===",
            alignment.episode_id, s.matched_live, s.episode_only, s.skipped_wrappers
        );
    }
    println!(
        "{:>3} | {:<17} | {:<13} | {:<42} | Preview",
        "ID", "Ep Range", "Status", "Target / Placement"
    );
    println!("{}", "-".repeat(125));
    for sc in &alignment.scenes {
        let ep_rng = format!("{}-{}", fmt_hms(sc.ep_start_sec), fmt_hms(sc.ep_end_sec));
        let target = if sc.status == "SKIP_WRAPPER" {
            let tag = if sc.flags.is_empty() {
                "wrapper".to_string()
            } else {
                sc.flags.join(",")
            };
            format!("SKIP ({tag})")
        } else if sc.status == "MATCHED_LIVE"
            && let Some(ref m) = sc.matched
        {
            let t_s = parse_iso_dt(&m.live_start_iso)
                .map(|d| d.format("%m/%d %H:%M:%S").to_string())
                .unwrap_or_default();
            let t_e = parse_iso_dt(&m.live_end_iso)
                .map(|d| d.format("%H:%M:%S").to_string())
                .unwrap_or_default();
            let mut tags = String::new();
            if sc.out_of_order {
                tags.push_str(" [OOO]");
            }
            if m.has_wide_live_gap {
                tags.push_str(" [WIDE_GAP]");
            }
            format!(
                "LIVE {t_s}-{t_e} (c={:.0},n={},cov={:.2}){tags}",
                m.confidence, m.matched_cue_count, m.live_coverage_ratio
            )
        } else {
            let ins = sc
                .insert_dt_iso
                .as_deref()
                .and_then(|s| parse_iso_dt(s).ok())
                .map(|d| d.format("%m/%d %H:%M:%S").to_string())
                .unwrap_or_else(|| "N/A".to_string());
            let reason = sc.placement_reason.as_deref().unwrap_or("");
            format!("INS {ins} [{}:{reason}]", sc.kind)
        };
        let prev: String = sc.preview.chars().take(45).collect();
        println!(
            "{:>3} | {:<17} | {:<13} | {:<42} | {prev}",
            sc.scene_id, ep_rng, sc.status, target
        );
        if alignment.exclusive_cues {
            for (ei, ex) in sc.exclusive_spans.iter().enumerate() {
                let ex_rng = format!("{}-{}", fmt_hms(ex.ep_start_sec), fmt_hms(ex.ep_end_sec));
                let ins = parse_iso_dt(&ex.insert_dt_iso)
                    .map(|d| d.format("%m/%d %H:%M:%S").to_string())
                    .unwrap_or_else(|_| "N/A".to_string());
                let ex_prev: String = ex.preview.chars().take(45).collect();
                println!(
                    "    | {:<17} | {:<13} | INS {} [{}:{}] | {ex_prev}",
                    ex_rng,
                    format!("EX #{:02}", ei + 1),
                    ins,
                    ex.kind,
                    ex.placement_reason
                );
            }
        }
    }
    println!();
}