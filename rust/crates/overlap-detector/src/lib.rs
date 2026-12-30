pub mod ffmpeg;
pub mod inference;
pub mod srt;
use std::fmt::Debug;

/// Replaces Python's 13 keyword arguments on `detect_overlaps` with a typed config struct.
#[derive(Debug, Clone)]
pub struct OverlapConfig {
    pub sr: usize,
    pub prob_threshold: f64,
    pub min_overlap_sec: f64,
    pub merge_gap_sec: f64,
    pub pad_before: f64,
    pub pad_after: f64,
    pub min_solo_sec: f64,
    pub max_chunk_ratio: f64,
    pub chaos_window_sec: f64,
    pub max_snap_sec: f64,
}

impl Default for OverlapConfig {
    fn default() -> Self {
        Self {
            sr: 16_000,
            prob_threshold: 0.50,
            min_overlap_sec: 0.6,
            merge_gap_sec: 2.5,
            pad_before: 0.15,
            pad_after: 0.20,
            min_solo_sec: 4.0,
            max_chunk_ratio: 0.25,
            chaos_window_sec: 60.0,
            max_snap_sec: 2.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

impl Span {
    pub fn new(start: f64, end: f64) -> Self {
        Self { start, end }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutSpan {
    pub start: f64,
    pub end: f64,
    pub dur: f64,
}

/// Abstraction over ONNX inference: swap between `ort::Session` (Step 2) and test fakes (Step 1).
pub trait OverlapModel {
    type Error: Debug;

    /// Runs inference on one 10-second 16 kHz mono window and returns per-frame 7-class logits.
    fn infer_window(&mut self, window_16k: &[f32]) -> Result<Vec<[f32; 7]>, Self::Error>;
}

#[derive(Debug, Clone, Copy)]
struct CutCandidate {
    raw_start: f64,
    raw_end: f64,
    pad_start: f64,
    pad_end: f64,
}

#[derive(Debug, Clone, Copy)]
struct MergedBurst {
    start: f64,
    end: f64,
    actual_ov: f64,
}

pub fn softmax_7(logits: &[f32; 7]) -> [f32; 7] {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp = logits.map(|x| (x - max_val).exp());
    let sum: f32 = exp.iter().sum();
    exp.map(|x| x / sum)
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn normalize_cue_spans(cues: &[Span], total_dur: f64) -> Vec<Span> {
    let mut spans: Vec<Span> = cues
        .iter()
        .filter_map(|c| {
            let cs = c.start.clamp(0.0, total_dur);
            let ce = c.end.clamp(0.0, total_dur);
            (ce > cs).then_some(Span::new(cs, ce))
        })
        .collect();

    // Rust floats don't implement `Ord` because of NaN; `total_cmp` gives a strict total order.
    spans.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.end.total_cmp(&b.end)));
    spans
}

fn snap_cuts_to_cues(
    items: &[CutCandidate],
    cue_spans: &[Span],
    total_dur: f64,
    max_snap_sec: f64,
) -> Vec<Span> {
    let mut snapped = Vec::with_capacity(items.len());

    for item in items {
        let mut ps = item.pad_start;
        let mut pe = item.pad_end;

        for (i, cue) in cue_spans.iter().enumerate() {
            if cue.start < ps && ps < cue.end {
                if cue.end <= item.raw_start + 0.05 {
                    ps = item.raw_start.min(cue.end + 0.05);
                } else if (item.raw_start - cue.start) <= max_snap_sec {
                    let margin = if i > 0 {
                        let prev_ce = cue_spans[i - 1].end;
                        ((cue.start - prev_ce) * 0.5).clamp(0.0, 0.10)
                    } else {
                        0.10
                    };
                    ps = (cue.start - margin).max(0.0);
                }
                break;
            }
        }

        for (i, cue) in cue_spans.iter().enumerate() {
            if cue.start < pe && pe < cue.end {
                if cue.start >= item.raw_end - 0.05 {
                    pe = item.raw_end.max(cue.start - 0.05);
                } else if (cue.end - item.raw_end) <= max_snap_sec {
                    let margin = if i + 1 < cue_spans.len() {
                        let next_cs = cue_spans[i + 1].start;
                        ((next_cs - cue.end) * 0.5).clamp(0.0, 0.10)
                    } else {
                        0.10
                    };
                    pe = (cue.end + margin).min(total_dur);
                }
                break;
            }
        }

        if pe > ps {
            snapped.push(Span::new(ps, pe));
        }
    }

    snapped
}

pub fn merge_and_filter_solo_islands(
    spans: &[Span],
    total_dur: f64,
    min_solo_sec: f64,
) -> Vec<CutSpan> {
    if spans.is_empty() {
        return Vec::new();
    }

    let mut ordered = spans.to_vec();
    ordered.sort_by(|a, b| a.start.total_cmp(&b.start));

    let gap_lim = min_solo_sec.max(0.0);
    let mut merged: Vec<Span> = Vec::new();

    for span in ordered {
        let s = span.start.clamp(0.0, total_dur);
        let e = span.end.clamp(0.0, total_dur);
        if e <= s {
            continue;
        }
        match merged.last_mut() {
            Some(last) if (s - last.end) < gap_lim || s <= last.end => {
                last.end = last.end.max(e);
            }
            _ => merged.push(Span::new(s, e)),
        }
    }

    if gap_lim > 0.0 && !merged.is_empty() {
        if merged[0].start > 0.0 && merged[0].start < gap_lim {
            merged[0].start = 0.0;
        }
        if let Some(last) = merged.last_mut()
            && last.end < total_dur && (total_dur - last.end) < gap_lim {
                last.end = total_dur;
            }
    }

    merged
        .into_iter()
        .filter(|s| s.end > s.start)
        .map(|s| CutSpan {
            start: round3(s.start),
            end: round3(s.end),
            dur: round3(s.end - s.start),
        })
        .collect()
}

pub fn detect_overlaps<M: OverlapModel + ?Sized>(
    model: &mut M,
    audio_16k: &[f32],
    total_dur: f64,
    cues: Option<&[Span]>,
    cfg: &OverlapConfig,
) -> Result<Vec<CutSpan>, M::Error> {
    if audio_16k.len() < cfg.sr {
        return Ok(Vec::new());
    }

    let win_sec = 10.0_f64;
    let hop_sec = 5.0_f64;
    let win_samples = (win_sec * cfg.sr as f64) as usize;
    let hop_samples = (hop_sec * cfg.sr as f64) as usize;

    let grid_step = 0.02_f64;
    let n_bins = ((total_dur / grid_step).ceil() as usize).max(1);
    let mut prob_sum = vec![0.0_f32; n_bins];
    let mut prob_cnt = vec![0.0_f32; n_bins];

    let limit = if audio_16k.len() >= win_samples {
        audio_16k.len() - win_samples + 1
    } else {
        1
    };
    let mut starts: Vec<usize> = (0..limit).step_by(hop_samples).collect();
    if audio_16k.len() > win_samples
        && let Some(&last) = starts.last()
            && last + win_samples < audio_16k.len() {
                starts.push(audio_16k.len() - win_samples);
            }

    // One reusable window buffer avoids allocating a new 640 KB array per window like `np.pad`.
    let mut window_buf = vec![0.0_f32; win_samples];
    for s_idx in starts {
        let end_idx = (s_idx + win_samples).min(audio_16k.len());
        let chunk = &audio_16k[s_idx..end_idx];
        let actual_dur = chunk.len() as f64 / cfg.sr as f64;

        window_buf[..chunk.len()].copy_from_slice(chunk);
        if chunk.len() < win_samples {
            window_buf[chunk.len()..].fill(0.0);
        }

        let logits = model.infer_window(&window_buf)?;
        if logits.is_empty() {
            continue;
        }

        let start_sec = s_idx as f64 / cfg.sr as f64;
        let valid_lim = total_dur.min(start_sec + actual_dur);
        let frame_step = win_sec / logits.len() as f64;

        for (idx, frame_logits) in logits.iter().enumerate() {
            let t_sec = start_sec + (idx as f64 + 0.5) * frame_step;
            if t_sec > valid_lim {
                break;
            }
            let probs = softmax_7(frame_logits);
            let overlap_p = probs[4] + probs[5] + probs[6];
            let bin = ((t_sec / grid_step) as usize).min(n_bins - 1);
            prob_sum[bin] += overlap_p;
            prob_cnt[bin] += 1.0;
        }
    }

    // 1. Extract raw overlap runs, dropping tiny <0.20s frame blips.
    let min_blip_sec = 0.20_f64.min(cfg.min_overlap_sec);
    let mut raw_spans: Vec<Span> = Vec::new();
    let mut run_start: Option<f64> = None;

    for idx in 0..n_bins {
        let avg_prob = (prob_sum[idx] / prob_cnt[idx].max(1.0)) as f64;
        let is_ov = avg_prob >= cfg.prob_threshold;
        match (is_ov, run_start) {
            (true, None) => run_start = Some(idx as f64 * grid_step),
            (false, Some(start)) => {
                let end = total_dur.min(idx as f64 * grid_step);
                if (end - start) >= min_blip_sec {
                    raw_spans.push(Span::new(start, end));
                }
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = run_start
        && (total_dur - start) >= min_blip_sec {
            raw_spans.push(Span::new(start, total_dur));
        }

    if raw_spans.is_empty() {
        return Ok(Vec::new());
    }

    // 2. Chunk-level chaos ceiling.
    let mut chaos_spans: Vec<Span> = Vec::new();
    if cfg.max_chunk_ratio > 0.0 {
        if total_dur <= cfg.chaos_window_sec * 1.25 {
            let total_ov: f64 = raw_spans.iter().map(|s| s.end - s.start).sum();
            if total_dur > 0.0 && (total_ov / total_dur) >= cfg.max_chunk_ratio {
                let r = round3(total_dur);
                return Ok(vec![CutSpan { start: 0.0, end: r, dur: r }]);
            }
        } else {
            let mut w_start = 0.0;
            while w_start < total_dur {
                let w_end = total_dur.min(w_start + cfg.chaos_window_sec);
                let w_dur = w_end - w_start;
                if w_dur >= 10.0 {
                    let w_ov: f64 = raw_spans
                        .iter()
                        .filter(|s| s.end > w_start && s.start < w_end)
                        .map(|s| (s.end.min(w_end) - s.start.max(w_start)).max(0.0))
                        .sum();
                    if (w_ov / w_dur) >= cfg.max_chunk_ratio {
                        chaos_spans.push(Span::new(w_start, w_end));
                    }
                }
                w_start = w_end;
            }
        }
    }

    // 3. Bridge nearby overlap bursts while tracking actual summed overlap duration.
    let mut merged: Vec<MergedBurst> = Vec::new();
    for s in raw_spans {
        let dur = s.end - s.start;
        match merged.last_mut() {
            Some(last) if (s.start - last.end) <= cfg.merge_gap_sec => {
                last.end = last.end.max(s.end);
                last.actual_ov += dur;
            }
            _ => merged.push(MergedBurst {
                start: s.start,
                end: s.end,
                actual_ov: dur,
            }),
        }
    }

    // 4. Build padded candidate cuts + chaos windows.
    let mut cut_items: Vec<CutCandidate> = Vec::new();
    for b in merged {
        if b.actual_ov < cfg.min_overlap_sec {
            continue;
        }
        cut_items.push(CutCandidate {
            raw_start: b.start,
            raw_end: b.end,
            pad_start: (b.start - cfg.pad_before).max(0.0),
            pad_end: (b.end + cfg.pad_after).min(total_dur),
        });
    }
    for w in chaos_spans {
        cut_items.push(CutCandidate {
            raw_start: w.start,
            raw_end: w.end,
            pad_start: w.start,
            pad_end: w.end,
        });
    }

    if cut_items.is_empty() {
        return Ok(Vec::new());
    }

    // 5. Snap padded edges to Whisper/SRT cue boundaries (when provided).
    let snapped = match cues {
        Some(raw_cues) => {
            let cue_spans = normalize_cue_spans(raw_cues, total_dur);
            if cue_spans.is_empty() {
                cut_items.iter().map(|c| Span::new(c.pad_start, c.pad_end)).collect()
            } else {
                snap_cuts_to_cues(&cut_items, &cue_spans, total_dur, cfg.max_snap_sec)
            }
        }
        None => cut_items.iter().map(|c| Span::new(c.pad_start, c.pad_end)).collect(),
    };

    // 6. Merge overlapping spans and absorb surviving solo islands < min_solo_sec.
    Ok(merge_and_filter_solo_islands(&snapped, total_dur, cfg.min_solo_sec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    struct FakeOverlapModel {
        overlap_spans: Vec<(f64, f64)>,
        n_frames: usize,
    }

    impl FakeOverlapModel {
        fn new(overlap_spans: Vec<(f64, f64)>) -> Self {
            Self { overlap_spans, n_frames: 500 }
        }
    }

    impl OverlapModel for FakeOverlapModel {
        type Error = Infallible;

        fn infer_window(&mut self, window_16k: &[f32]) -> Result<Vec<[f32; 7]>, Self::Error> {
            let win_start = window_16k[0] as f64 * 100.0;
            let mut logits = vec![[0.0_f32; 7]; self.n_frames];
            for (idx, frame) in logits.iter_mut().enumerate() {
                frame[1] = 5.0; // default: single speaker
                let t = win_start + (idx as f64 + 0.5) * (10.0 / self.n_frames as f64);
                if self.overlap_spans.iter().any(|&(s, e)| s <= t && t <= e) {
                    frame[1] = 0.0;
                    frame[4] = 8.0; // speakers 1+2 overlapping
                }
            }
            Ok(logits)
        }
    }

    fn make_ramp_audio(total_dur: f64, sr: usize) -> Vec<f32> {
        let len = (total_dur * sr as f64) as usize;
        (0..len).map(|i| ((i as f32) / (sr as f32)) / 100.0).collect()
    }

    fn assert_approx(actual: f64, expected: f64, delta: f64) {
        assert!(
            (actual - expected).abs() <= delta,
            "expected {actual} to be within {delta} of {expected}"
        );
    }

    #[test]
    fn detector_bridges_bursts_and_ignores_short_backchannels() {
        let audio = make_ramp_audio(20.0, 16_000);
        let mut model = FakeOverlapModel::new(vec![(2.0, 2.5), (10.0, 11.0), (12.0, 13.5)]);
        let cfg = OverlapConfig {
            prob_threshold: 0.55,
            min_overlap_sec: 1.2,
            merge_gap_sec: 2.0,
            pad_before: 0.20,
            pad_after: 0.25,
            min_solo_sec: 4.0,
            max_chunk_ratio: 0.25,
            ..Default::default()
        };

        let cuts = detect_overlaps(&mut model, &audio, 20.0, None, &cfg).unwrap();
        assert_eq!(cuts.len(), 1);
        assert_approx(cuts[0].start, 9.8, 0.1);
        assert_approx(cuts[0].end, 13.75, 0.1);
    }

    #[test]
    fn chaos_ceiling_cuts_whole_60s_chunk() {
        let audio = make_ramp_audio(60.0, 16_000);
        let mut model = FakeOverlapModel::new(vec![(5.0, 11.0), (22.0, 28.0), (40.0, 46.0)]);
        let cfg = OverlapConfig {
            prob_threshold: 0.50,
            min_overlap_sec: 0.6,
            max_chunk_ratio: 0.25,
            ..Default::default()
        };

        let cuts = detect_overlaps(&mut model, &audio, 60.0, None, &cfg).unwrap();
        assert_eq!(cuts, vec![CutSpan { start: 0.0, end: 60.0, dur: 60.0 }]);
    }

    #[test]
    fn solo_island_filter_absorbs_sub_4s_gaps_and_edges() {
        let audio = make_ramp_audio(30.0, 16_000);
        let mut model = FakeOverlapModel::new(vec![(2.5, 4.0), (7.0, 8.5), (26.0, 27.5)]);
        let cfg = OverlapConfig {
            prob_threshold: 0.50,
            min_overlap_sec: 0.6,
            merge_gap_sec: 1.0,
            pad_before: 0.0,
            pad_after: 0.0,
            min_solo_sec: 4.0,
            max_chunk_ratio: 0.0,
            ..Default::default()
        };

        let cuts = detect_overlaps(&mut model, &audio, 30.0, None, &cfg).unwrap();
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[0].start, 0.0);
        assert_approx(cuts[0].end, 8.5, 0.1);
        assert_approx(cuts[1].start, 26.0, 0.1);
        assert_eq!(cuts[1].end, 30.0);
    }

    #[test]
    fn cue_boundary_snapping_expands_contaminated_cues_and_protects_clean_ones() {
        let audio = make_ramp_audio(30.0, 16_000);
        let mut model = FakeOverlapModel::new(vec![(10.0, 14.0)]);
        let cues = vec![
            Span::new(1.0, 9.95),
            Span::new(10.0, 12.0),
            Span::new(12.2, 15.0),
            Span::new(16.0, 25.0),
        ];
        let cfg = OverlapConfig {
            prob_threshold: 0.50,
            min_overlap_sec: 0.6,
            merge_gap_sec: 1.0,
            pad_before: 0.25,
            pad_after: 0.20,
            min_solo_sec: 4.0,
            max_chunk_ratio: 0.0,
            ..Default::default()
        };

        let cuts = detect_overlaps(&mut model, &audio, 30.0, Some(&cues), &cfg).unwrap();
        assert_eq!(cuts.len(), 1);
        assert!(cuts[0].start >= 9.95);
        assert!(cuts[0].end >= 15.0);
        assert!(cuts[0].end < 16.0);
    }
}