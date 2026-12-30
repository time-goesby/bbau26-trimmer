use std::path::Path;

use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

pub const SAMPLE_RATE: usize = 16_000;
const WINDOW_SAMPLES: usize = 512;
const CONTEXT_SAMPLES: usize = 64;
const EFFECTIVE_WINDOW: usize = WINDOW_SAMPLES + CONTEXT_SAMPLES; // 576
const STATE_LEN: usize = 2 * 128; // [2, 1, 128]

#[derive(Debug, Clone, Copy)]
pub struct VadConfig {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub min_speech_ms: usize,
    pub min_silence_ms: usize,
    pub speech_pad_ms: usize,
    pub max_speech_s: f64,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.32,
            neg_threshold: 0.22,
            min_speech_ms: 250,
            min_silence_ms: 200,
            speech_pad_ms: 150,
            max_speech_s: 15.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSegment {
    pub start_sample: usize,
    pub end_sample: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SpeechChunkMap {
    pub speech_start_s: f64,
    pub speech_end_s: f64,
    pub orig_start_s: f64,
}

#[derive(Debug, Clone)]
pub struct CollectedSpeech {
    pub pcm: Vec<f32>,
    pub chunks: Vec<SpeechChunkMap>,
}

pub struct SileroVad {
    session: Session,
    sr_is_scalar: bool,
}

impl SileroVad {
    pub fn load(model_path: &Path) -> Result<Self> {
        let env = media_core::shared_ort_env()?;
		let mut session = Session::builder(env)
			.map_err(|e| anyhow::anyhow!("ort session builder failed: {e}"))?
			.with_intra_threads(1)
			.map_err(|e| anyhow::anyhow!("ort intra_threads failed: {e}"))?
			.commit_from_file(model_path)
			.map_err(|e| {
				anyhow::anyhow!(
					"failed to load Silero VAD ONNX {}: {e}",
					model_path.display()
				)
			})?;

        // Detect whether this ONNX export expects scalar `sr` [] (opset 16) or 1D [1] (opset 15).
        let probe_in =
            Tensor::from_array(([1usize, EFFECTIVE_WINDOW], vec![0.0f32; EFFECTIVE_WINDOW]))?;
        let probe_st = Tensor::from_array(([2usize, 1usize, 128usize], vec![0.0f32; STATE_LEN]))?;
        let sr_1d = Tensor::from_array(([1usize], vec![SAMPLE_RATE as i64]))?;
        let sr_is_scalar = session
            .run(ort::inputs![
                "input" => probe_in,
                "state" => probe_st,
                "sr" => sr_1d,
            ])
            .is_err();

        Ok(Self {
            session,
            sr_is_scalar,
        })
    }

    pub fn detect_speech(&mut self, pcm: &[f32], cfg: &VadConfig) -> Result<Vec<SpeechSegment>> {
        if pcm.is_empty() {
            return Ok(Vec::new());
        }

        let mut state = vec![0.0f32; STATE_LEN];
        let mut context = [0.0f32; CONTEXT_SAMPLES];
        let mut probs: Vec<f32> = Vec::with_capacity(pcm.len() / WINDOW_SAMPLES + 1);

        let mut offset = 0usize;
        while offset < pcm.len() {
            let mut frame = vec![0.0f32; EFFECTIVE_WINDOW];
            frame[..CONTEXT_SAMPLES].copy_from_slice(&context);
            let avail = (pcm.len() - offset).min(WINDOW_SAMPLES);
            frame[CONTEXT_SAMPLES..CONTEXT_SAMPLES + avail]
                .copy_from_slice(&pcm[offset..offset + avail]);

            context.copy_from_slice(&frame[EFFECTIVE_WINDOW - CONTEXT_SAMPLES..]);

            let input_t = Tensor::from_array(([1usize, EFFECTIVE_WINDOW], frame))?;
            let state_t = Tensor::from_array(([2usize, 1usize, 128usize], state.clone()))?;
            let sr_t = if self.sr_is_scalar {
                Tensor::from_array((Vec::<usize>::new(), vec![SAMPLE_RATE as i64]))?
            } else {
                Tensor::from_array(([1usize], vec![SAMPLE_RATE as i64]))?
            };

            let outputs = self.session.run(ort::inputs![
                "input" => input_t,
                "state" => state_t,
                "sr" => sr_t,
            ])?;

            let (_, prob_slice) = outputs["output"].try_extract_tensor::<f32>()?;
            probs.push(prob_slice.first().copied().unwrap_or(0.0));

            let (_, next_state) = outputs["stateN"].try_extract_tensor::<f32>()?;
            if next_state.len() == STATE_LEN {
                state.copy_from_slice(next_state);
            }

            offset += WINDOW_SAMPLES;
        }

        Ok(probs_to_speech_segments(&probs, pcm.len(), cfg))
    }
}

pub fn probs_to_speech_segments(
    probs: &[f32],
    total_samples: usize,
    cfg: &VadConfig,
) -> Vec<SpeechSegment> {
    let min_speech_samples = cfg.min_speech_ms * SAMPLE_RATE / 1000;
    let min_silence_samples = cfg.min_silence_ms * SAMPLE_RATE / 1000;
    let pad_samples = cfg.speech_pad_ms * SAMPLE_RATE / 1000;
    let max_speech_samples = (cfg.max_speech_s * SAMPLE_RATE as f64).round() as usize;

    let mut triggered = false;
    let mut temp_end: Option<usize> = None;
    let mut cur_start = 0usize;
    let mut raw: Vec<SpeechSegment> = Vec::new();

    for (i, &p) in probs.iter().enumerate() {
        let pos = i * WINDOW_SAMPLES;

        if p >= cfg.threshold && temp_end.is_some() {
            temp_end = None;
        }

        if p >= cfg.threshold && !triggered {
            triggered = true;
            cur_start = pos;
            continue;
        }

        if triggered && max_speech_samples > 0 && pos.saturating_sub(cur_start) >= max_speech_samples {
            let cut = temp_end.unwrap_or(pos).min(total_samples);
            if cut.saturating_sub(cur_start) >= min_speech_samples {
                raw.push(SpeechSegment {
                    start_sample: cur_start,
                    end_sample: cut,
                });
            }
            cur_start = pos;
            temp_end = None;
            continue;
        }

        if p < cfg.neg_threshold && triggered {
            let end_anchor = *temp_end.get_or_insert(pos);
            if pos.saturating_sub(end_anchor) >= min_silence_samples {
                if end_anchor.saturating_sub(cur_start) >= min_speech_samples {
                    raw.push(SpeechSegment {
                        start_sample: cur_start,
                        end_sample: end_anchor.min(total_samples),
                    });
                }
                cur_start = 0;
                temp_end = None;
                triggered = false;
            }
        }
    }

    if triggered && total_samples.saturating_sub(cur_start) >= min_speech_samples {
        raw.push(SpeechSegment {
            start_sample: cur_start,
            end_sample: total_samples,
        });
    }

    if raw.is_empty() {
        return raw;
    }

    let mut merged: Vec<SpeechSegment> = Vec::with_capacity(raw.len());
    for seg in raw {
        let s = seg.start_sample.saturating_sub(pad_samples);
        let e = (seg.end_sample + pad_samples).min(total_samples);
        if let Some(prev) = merged.last_mut()
            && s <= prev.end_sample
        {
            prev.end_sample = prev.end_sample.max(e);
        } else {
            merged.push(SpeechSegment {
                start_sample: s,
                end_sample: e,
            });
        }
    }
    merged
}

pub fn collect_speech_chunks(pcm: &[f32], segments: &[SpeechSegment]) -> CollectedSpeech {
    let total: usize = segments
        .iter()
        .map(|s| s.end_sample.saturating_sub(s.start_sample))
        .sum();
    let mut out = Vec::with_capacity(total);
    let mut chunks = Vec::with_capacity(segments.len());

    let mut speech_cursor = 0usize;
    for seg in segments {
        let s = seg.start_sample.min(pcm.len());
        let e = seg.end_sample.min(pcm.len());
        if e <= s {
            continue;
        }
        let len = e - s;
        out.extend_from_slice(&pcm[s..e]);
        chunks.push(SpeechChunkMap {
            speech_start_s: speech_cursor as f64 / SAMPLE_RATE as f64,
            speech_end_s: (speech_cursor + len) as f64 / SAMPLE_RATE as f64,
            orig_start_s: s as f64 / SAMPLE_RATE as f64,
        });
        speech_cursor += len;
    }

    CollectedSpeech { pcm: out, chunks }
}

pub fn restore_timestamp(speech_sec: f64, chunks: &[SpeechChunkMap], is_end: bool) -> f64 {
    if chunks.is_empty() {
        return speech_sec;
    }
    for (i, ch) in chunks.iter().enumerate() {
        let inside = if is_end {
            speech_sec <= ch.speech_end_s + 1e-6 || i + 1 == chunks.len()
        } else {
            speech_sec < ch.speech_end_s - 1e-6 || i + 1 == chunks.len()
        };
        if inside {
            let local =
                (speech_sec - ch.speech_start_s).clamp(0.0, ch.speech_end_s - ch.speech_start_s);
            return ch.orig_start_s + local;
        }
    }
    let last = chunks.last().unwrap();
    last.orig_start_s + (last.speech_end_s - last.speech_start_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_hysteresis_and_timestamp_restore() {
        let mut probs = vec![0.05f32; 125];
        for p in &mut probs[10..30] {
            *p = 0.9;
        }
        for p in &mut probs[80..110] {
            *p = 0.9;
        }
        let cfg = VadConfig {
            speech_pad_ms: 100,
            ..Default::default()
        };
        let segs = probs_to_speech_segments(&probs, 125 * WINDOW_SAMPLES, &cfg);
        assert_eq!(segs.len(), 2);

        let pcm = vec![0.1f32; 125 * WINDOW_SAMPLES];
        let collected = collect_speech_chunks(&pcm, &segs);
        let first_len = collected.chunks[0].speech_end_s - collected.chunks[0].speech_start_s;
        let mapped = restore_timestamp(first_len + 0.05, &collected.chunks, false);
        assert!(mapped > 2.4 && mapped < 2.6, "unexpected mapped ts: {mapped}");
    }
}