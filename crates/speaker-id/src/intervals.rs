use std::collections::HashSet;

pub const ACTOR_CUT_PAD_BEFORE: f64 = 0.25;
pub const ACTOR_CUT_PAD_AFTER: f64 = 0.35;

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Debug, Clone)]
pub struct IntervalCue {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub speaker_slug: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct KeepActorConfig {
    pub total_dur: f64,
    pub bridge_gap_sec: f64,
    pub pad_before: f64,
    pub pad_after: f64,
    pub min_cut_sec: f64,
    pub solo_only: bool,
    pub prev_ended_with_kept: bool,
}

impl Default for KeepActorConfig {
    fn default() -> Self {
        Self {
            total_dur: 60.0,
            bridge_gap_sec: 15.0,
            pad_before: 2.0,
            pad_after: 2.5,
            min_cut_sec: 2.0,
            solo_only: false,
            prev_ended_with_kept: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CutActorConfig {
    pub total_dur: f64,
    pub merge_gap_sec: f64,
    pub bridge_unassigned_max_sec: f64,
}

impl Default for CutActorConfig {
    fn default() -> Self {
        Self {
            total_dur: 60.0,
            merge_gap_sec: 6.0,
            bridge_unassigned_max_sec: 1.8,
        }
    }
}

/// Computes intervals to CUT so only scenes featuring `keep_actor_slugs` remain.
pub fn find_keep_actor_cut_intervals(
    cues: &[IntervalCue],
    keep_actor_slugs: &HashSet<String>,
    cfg: &KeepActorConfig,
) -> (Vec<(f64, f64, f64)>, HashSet<usize>) {
    if keep_actor_slugs.is_empty() || cfg.total_dur <= 0.0 {
        return (Vec::new(), HashSet::new());
    }

    let keep_indices: HashSet<usize> = cues
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            item.speaker_slug
                .as_ref()
                .filter(|sl| keep_actor_slugs.contains(*sl))
                .map(|_| i)
        })
        .collect();

    if keep_indices.is_empty() {
        if cfg.prev_ended_with_kept && !cfg.solo_only && !cues.is_empty() {
            let mut reply_end = 0.0_f64;
            let mut prev_e = 0.0_f64;
            for item in cues {
                let cs = item.start.max(0.0);
                let ce = item.end.min(cfg.total_dur);
                if ce <= cs {
                    continue;
                }
                if reply_end == 0.0 {
                    if cs > 2.5 {
                        break;
                    }
                    reply_end = ce;
                    prev_e = ce;
                } else if (cs - prev_e) <= 3.0 && ce <= 10.0 {
                    reply_end = ce;
                    prev_e = ce;
                } else {
                    break;
                }
            }
            if reply_end >= 0.5 {
                let keep_to = (reply_end + 0.5).min(cfg.total_dur);
                if (cfg.total_dur - keep_to) < cfg.min_cut_sec {
                    return (Vec::new(), HashSet::new());
                }
                return (
                    vec![(
                        round3(keep_to),
                        round3(cfg.total_dur),
                        round3(cfg.total_dur - keep_to),
                    )],
                    HashSet::new(),
                );
            }
        }
        return (
            vec![(0.0, round3(cfg.total_dur), round3(cfg.total_dur))],
            HashSet::new(),
        );
    }

    let mut raw_spans: Vec<(f64, f64)> = Vec::new();
    let mut sorted_idxs: Vec<usize> = keep_indices.iter().copied().collect();
    sorted_idxs.sort_unstable();
    for i in sorted_idxs {
        let s = cues[i].start.max(0.0);
        let e = cues[i].end.min(cfg.total_dur);
        if e > s {
            raw_spans.push((s, e));
        }
    }
    if raw_spans.is_empty() {
        return (
            vec![(0.0, round3(cfg.total_dur), round3(cfg.total_dur))],
            keep_indices,
        );
    }
    raw_spans.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let all_cue_spans: Vec<(f64, f64)> = cues
        .iter()
        .filter(|t| t.end > t.start && !t.text.trim().is_empty())
        .map(|t| (t.start.max(0.0), t.end.min(cfg.total_dur)))
        .collect();

    let mut kept: Vec<(f64, f64)> = Vec::new();

    if cfg.solo_only {
        let mut other_spans = Vec::new();
        let mut blocker_spans = Vec::new();
        for (i, item) in cues.iter().enumerate() {
            if keep_indices.contains(&i) || item.text.trim().is_empty() {
                continue;
            }
            let os_s = item.start.max(0.0);
            let os_e = item.end.min(cfg.total_dur);
            if os_e <= os_s {
                continue;
            }
            other_spans.push((os_s, os_e));
            if item.speaker_slug.is_some() || (os_e - os_s) > 1.8 {
                blocker_spans.push((os_s, os_e));
            }
        }

        let mut grouped: Vec<(f64, f64)> = Vec::new();
        for (s, e) in raw_spans {
            if let Some(last) = grouped.last_mut()
                && (s - last.1) <= cfg.bridge_gap_sec
            {
                let (gap_s, gap_e) = (last.1, s);
                let blocked = gap_e > gap_s
                    && blocker_spans
                        .iter()
                        .any(|&(bs, be)| bs < gap_e && be > gap_s);
                if !blocked {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            grouped.push((s, e));
        }

        for (raw_s, raw_e) in grouped {
            let prev_max_end = other_spans
                .iter()
                .filter(|&&(_, oe)| oe <= raw_s + 0.05)
                .map(|&(_, oe)| oe)
                .reduce(f64::max);
            let next_min_start = other_spans
                .iter()
                .filter(|&&(os_s, _)| os_s >= raw_e - 0.05)
                .map(|&(os_s, _)| os_s)
                .reduce(f64::min);

            let mut ps = (raw_s - ACTOR_CUT_PAD_BEFORE).max(0.0);
            if let Some(pe_other) = prev_max_end {
                ps = ps.max(raw_s.min(pe_other + 0.10));
            }
            let mut pe = (raw_e + ACTOR_CUT_PAD_AFTER).min(cfg.total_dur);
            if let Some(ns_other) = next_min_start {
                pe = pe.min(raw_e.max(ns_other - 0.10));
            }
            if let Some(last) = kept.last_mut()
                && ps <= last.1
            {
                last.1 = last.1.max(pe);
            } else if pe > ps {
                kept.push((ps, pe));
            }
        }
    } else {
        let mut grouped: Vec<(f64, f64)> = Vec::new();
        for (s, e) in raw_spans {
            if let Some(last) = grouped.last_mut()
                && (s - last.1) <= cfg.bridge_gap_sec
            {
                last.1 = last.1.max(e);
            } else {
                grouped.push((s, e));
            }
        }

        if cfg.prev_ended_with_kept && grouped[0].0 <= cfg.bridge_gap_sec {
            grouped[0].0 = 0.0;
        }

        for (s, e) in grouped {
            let mut ps = (s - cfg.pad_before).max(0.0);
            let mut pe = (e + cfg.pad_after).min(cfg.total_dur);

            for &(cs, ce) in &all_cue_spans {
                if cs < ps && ps < ce {
                    ps = if (s - cs) <= 6.0 {
                        (cs - 0.15).max(0.0)
                    } else {
                        s.min(ce + 0.10)
                    };
                    break;
                }
            }
            for &(cs, ce) in &all_cue_spans {
                if cs < pe && pe < ce {
                    pe = if (ce - e) <= 6.0 {
                        (ce + 0.15).min(cfg.total_dur)
                    } else {
                        e.max(cs - 0.10)
                    };
                    break;
                }
            }

            if let Some(last) = kept.last_mut()
                && ps <= last.1 + cfg.min_cut_sec
            {
                last.1 = last.1.max(pe);
            } else {
                kept.push((ps, pe));
            }
        }
    }

    if let Some(first) = kept.first_mut()
        && first.0 < cfg.min_cut_sec
    {
        first.0 = 0.0;
    }
    if let Some(last) = kept.last_mut()
        && (cfg.total_dur - last.1) < cfg.min_cut_sec
    {
        last.1 = cfg.total_dur;
    }

    let mut cuts = Vec::new();
    let mut cursor = 0.0_f64;
    for (ks, ke) in kept {
        if ks - cursor >= 0.25 {
            cuts.push((round3(cursor), round3(ks), round3(ks - cursor)));
        }
        cursor = cursor.max(ke);
    }
    if cfg.total_dur - cursor >= 0.25 {
        cuts.push((
            round3(cursor),
            round3(cfg.total_dur),
            round3(cfg.total_dur - cursor),
        ));
    }

    (cuts, keep_indices)
}

/// Finds merged cut intervals for target speaker slugs with non-cut cue clamping.
pub fn find_cut_actor_intervals(
    cues: &[IntervalCue],
    cut_actor_slugs: &HashSet<String>,
    cfg: &CutActorConfig,
) -> (Vec<(f64, f64, f64)>, HashSet<usize>) {
    if cut_actor_slugs.is_empty() || cues.is_empty() || cfg.total_dur <= 0.0 {
        return (Vec::new(), HashSet::new());
    }

    let cut_indices: HashSet<usize> = cues
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            item.speaker_slug
                .as_ref()
                .filter(|sl| cut_actor_slugs.contains(*sl))
                .map(|_| i)
        })
        .collect();
    if cut_indices.is_empty() {
        return (Vec::new(), HashSet::new());
    }

    let mut kept_spans = Vec::new();
    let mut merge_blocker_spans = Vec::new();
    for (i, item) in cues.iter().enumerate() {
        if cut_indices.contains(&i) || item.text.trim().is_empty() {
            continue;
        }
        let ks = item.start.max(0.0);
        let ke = item.end.min(cfg.total_dur);
        if ke <= ks {
            continue;
        }
        kept_spans.push((ks, ke));
        if item.speaker_slug.is_some() || (ke - ks) > cfg.bridge_unassigned_max_sec {
            merge_blocker_spans.push((ks, ke));
        }
    }

    let mut raw_spans = Vec::new();
    let mut sorted_idxs: Vec<usize> = cut_indices.iter().copied().collect();
    sorted_idxs.sort_unstable();
    for i in sorted_idxs {
        let s = cues[i].start.max(0.0);
        let e = cues[i].end.min(cfg.total_dur);
        if e > s {
            raw_spans.push((s, e));
        }
    }
    if raw_spans.is_empty() {
        return (Vec::new(), cut_indices);
    }
    raw_spans.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut grouped: Vec<(f64, f64)> = Vec::new();
    for (s, e) in raw_spans {
        if let Some(last) = grouped.last_mut()
            && (s - last.1) <= cfg.merge_gap_sec
        {
            let (gap_s, gap_e) = (last.1, s);
            let blocked = gap_e > gap_s
                && merge_blocker_spans
                    .iter()
                    .any(|&(bs, be)| bs < gap_e && be > gap_s);
            if !blocked {
                last.1 = last.1.max(e);
                continue;
            }
        }
        grouped.push((s, e));
    }

    let mut padded: Vec<(f64, f64)> = Vec::new();
    for (raw_s, raw_e) in grouped {
        let prev_max_end = kept_spans
            .iter()
            .filter(|&&(_, ke)| ke <= raw_s + 0.05)
            .map(|&(_, ke)| ke)
            .reduce(f64::max);
        let next_min_start = kept_spans
            .iter()
            .filter(|&&(ks, _)| ks >= raw_e - 0.05)
            .map(|&(ks, _)| ks)
            .reduce(f64::min);

        let mut pad_s = (raw_s - ACTOR_CUT_PAD_BEFORE).max(0.0);
        if let Some(prev_e) = prev_max_end {
            pad_s = pad_s.max(raw_s.min(prev_e + 0.15));
        }

        let mut pad_e = (raw_e + ACTOR_CUT_PAD_AFTER).min(cfg.total_dur);
        if let Some(next_s) = next_min_start {
            pad_e = pad_e.min(raw_e.max(next_s - 0.15));
        }

        if let Some(last) = padded.last_mut()
            && pad_s <= last.1
        {
            last.1 = last.1.max(pad_e);
        } else if pad_e > pad_s {
            padded.push((pad_s, pad_e));
        }
    }

    let out = padded
        .into_iter()
        .map(|(s, e)| (round3(s), round3(e), round3(e - s)))
        .collect();
    (out, cut_indices)
}