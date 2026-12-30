use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, bail};
use media_core::resolve_ffmpeg_ingest_bin;
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use whisper_rs::{
    DtwAhead, DtwMode, DtwModelPreset, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters,
};

use crate::vad::{
    SileroVad, SpeechChunkMap, VadConfig, collect_speech_chunks, restore_timestamp,
};

pub const WHISPER_BASE_PROMPT: &str =
    "Big Brother, housemates, diary room, living area, eviction, nomination, garden.";
pub const MAX_WORD_GAP_SECONDS: f64 = 0.70;
pub const PUNCT_WORD_GAP_SECONDS: f64 = 0.25;
pub const MAX_SINGLE_WORD_SECONDS: f64 = 1.25;

const PROMPT_GENERIC_NAMES: &[&str] = &[
    "big brother",
    "bb",
    "narrator",
    "announcer",
    "audience",
    "housemates",
    "housemate",
    "all",
    "others",
    "man",
    "woman",
    "unknown",
    "models",
];

fn sentence_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"[.?!…]["')\]]*$"#).unwrap())
}

#[derive(Debug, Clone, Deserialize)]
pub struct WordStamp {
    pub start: f64,
    pub end: f64,
    pub word: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RawSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<WordStamp>,
}

#[derive(Debug, Clone)]
pub struct TightCue {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub words: Vec<(f64, f64, String)>,
}

#[derive(Debug, Clone)]
pub struct TranscribeOptions<'a> {
    pub beam_size: usize,
    pub initial_prompt: &'a str,
    pub vad_filter: bool,
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub no_speech_thold: Option<f32>,
    /// Optional full-chunk 16 kHz mono f32 PCM (sliced by `start_sec`/`end_sec` if set).
    pub audio_16k: Option<&'a [f32]>,
}

pub trait Transcriber: Send + Sync {
    fn transcribe_chunk(
        &self,
        mp4_path: &Path,
        beam_size: usize,
        initial_prompt: &str,
        vad_filter: bool,
        start_sec: Option<f64>,
        end_sec: Option<f64>,
    ) -> Result<Vec<RawSegment>>;

    fn transcribe_with_options(
        &self,
        mp4_path: &Path,
        opts: &TranscribeOptions<'_>,
    ) -> Result<Vec<RawSegment>> {
        self.transcribe_chunk(
            mp4_path,
            opts.beam_size,
            opts.initial_prompt,
            opts.vad_filter,
            opts.start_sec,
            opts.end_sec,
        )
    }
}

/// Reads enrolled housemate display names from `voice/` for Whisper `initial_prompt` biasing.
pub fn collect_enrolled_cast_names(voiceprints_dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(voiceprints_dir) else {
        return Vec::new();
    };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort_by(|a, b| {
        a.file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .cmp(&b.file_name().map(|n| n.to_string_lossy().to_lowercase()))
    });

    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for entry in entries {
        let Some(name) = entry.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let low = name.to_lowercase();
        if low.starts_with('.') || low.starts_with('_') || low == "models" {
            continue;
        }
        let mut display: Option<String> = None;
        if entry.is_dir() {
            let aj = entry.join("actor.json");
            if let Ok(txt) = fs::read_to_string(&aj)
                && let Ok(meta) = serde_json::from_str::<Value>(&txt)
            {
                for key in ["name", "display_name", "actor", "speaker"] {
                    if let Some(val) = meta
                        .get(key)
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        display = Some(val.to_string());
                        break;
                    }
                }
            }
            if display.is_none() {
                let samples_dir = entry.join("samples");
                let has_profile = entry.join("voiceprint.npy").is_file()
                    || fs::read_dir(&entry).ok().is_some_and(|mut rd| {
                        rd.any(|e| {
                            e.ok().is_some_and(|f| {
                                let p = f.path();
                                p.is_file()
                                    && (p.extension().is_some_and(|x| x.eq_ignore_ascii_case("npy"))
                                        || p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                                            let nl = n.to_ascii_lowercase();
                                            nl.starts_with("sample_") && nl.ends_with(".json")
                                        }))
                            })
                        })
                    })
                    || (samples_dir.is_dir()
                        && fs::read_dir(&samples_dir).ok().is_some_and(|mut rd| {
                            rd.any(|e| {
                                e.ok().is_some_and(|f| {
                                    f.path()
                                        .extension()
                                        .is_some_and(|x| x.eq_ignore_ascii_case("json"))
                                })
                            })
                        }));
                if has_profile {
                    display = Some(title_case(&name.replace(['_', '-'], " ")));
                }
            }
        } else if entry.is_file()
            && entry
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("npy"))
            && let Some(stem) = entry.file_stem().and_then(|s| s.to_str())
        {
            display = Some(title_case(&stem.replace(['_', '-'], " ")));
        }

        let Some(raw) = display else {
            continue;
        };
        let clean = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        let key = clean.to_lowercase();
        if clean.chars().count() < 2 || PROMPT_GENERIC_NAMES.contains(&key.as_str()) {
            continue;
        }
        seen.entry(key).or_insert(clean);
    }

    let mut out: Vec<String> = seen.into_values().collect();
    out.sort_by_key(|a| a.to_lowercase());
    out
}

fn title_case(s: &str) -> String {
    s.split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str().to_lowercase()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn build_whisper_initial_prompt(voiceprints_dir: &Path) -> String {
    let names = collect_enrolled_cast_names(voiceprints_dir);
    if names.is_empty() {
        WHISPER_BASE_PROMPT.to_string()
    } else {
        format!("{WHISPER_BASE_PROMPT} Housemates: {}.", names.join(", "))
    }
}

fn tighten_span_with_rms(
    audio_16k: Option<&[f32]>,
    start_s: f64,
    end_s: f64,
    max_dur: f64,
) -> (f64, f64) {
    let Some(audio) = audio_16k else {
        return (start_s, end_s);
    };
    if (end_s - start_s) <= max_dur {
        return (start_s, end_s);
    }
    let sr = 16_000usize;
    let i0 = ((start_s * sr as f64).round() as usize).min(audio.len());
    let i1 = ((end_s * sr as f64).round() as usize)
        .min(audio.len())
        .max(i0);
    let seg = &audio[i0..i1];
    let win = 320usize; // 20 ms
    if seg.len() < win * 2 {
        return (start_s.max(end_s - max_dur), end_s);
    }
    let n_frames = seg.len() / win;
    let mut rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let frame = &seg[f * win..(f + 1) * win];
        let sq: f64 = frame.iter().map(|&x| (x as f64) * (x as f64)).sum();
        rms.push((sq / win as f64).sqrt());
    }
    let mut sorted = rms.clone();
    sorted.sort_by(f64::total_cmp);
    let p90_idx = (0.90 * (sorted.len() - 1) as f64).round() as usize;
    let p90 = sorted[p90_idx.min(sorted.len() - 1)];
    if p90 < 1e-4 {
        return (start_s.max(end_s - max_dur), end_s);
    }
    let thresh = p90 * 0.15;
    let (Some(first), Some(last)) = (
        rms.iter().position(|&v| v >= thresh),
        rms.iter().rposition(|&v| v >= thresh),
    ) else {
        return (start_s.max(end_s - max_dur), end_s);
    };
    let mut a_start = start_s + first as f64 * 0.02;
    let a_end = start_s + (last + 1) as f64 * 0.02;
    if (a_end - a_start) > max_dur {
        a_start = a_start.max(a_end - max_dur);
    }
    (start_s.max(a_start), end_s.min(a_end.max(a_start + 0.20)))
}

/// Rebuilds tight cues from `segment.words`, splitting conversational turns on pauses.
pub fn extract_tight_cues(segments: &[RawSegment], audio_16k: Option<&[f32]>) -> Vec<TightCue> {
    let mut cues = Vec::new();
    let rx_end = sentence_end_re();

    for seg in segments {
        if seg.words.is_empty() {
            let text = seg.text.trim();
            if !text.is_empty() {
                cues.push(TightCue {
                    start: seg.start.max(0.0),
                    end: seg.end.max(seg.start + 0.25),
                    text: text.to_string(),
                    words: Vec::new(),
                });
            }
            continue;
        }

        let mut groups: Vec<Vec<&WordStamp>> = Vec::new();
        for w in &seg.words {
            if w.word.trim().is_empty() {
                continue;
            }
            if let Some(last_grp) = groups.last_mut() {
                let prev = last_grp[last_grp.len() - 1];
                let gap = w.start - prev.end;
                let after_punct = rx_end.is_match(prev.word.trim());
                if gap > MAX_WORD_GAP_SECONDS || (after_punct && gap >= PUNCT_WORD_GAP_SECONDS) {
                    groups.push(vec![w]);
                } else {
                    last_grp.push(w);
                }
            } else {
                groups.push(vec![w]);
            }
        }

        for grp in groups {
            let text: String = grp.iter().map(|w| w.word.as_str()).collect();
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let first_w = grp[0];
            let last_w = grp[grp.len() - 1];
            let mut g_start = first_w.start;
            let mut g_end = last_w.end;

            if grp.len() == 1 {
                if (g_end - g_start) > MAX_SINGLE_WORD_SECONDS {
                    (g_start, g_end) =
                        tighten_span_with_rms(audio_16k, g_start, g_end, MAX_SINGLE_WORD_SECONDS);
                }
            } else {
                if (first_w.end - g_start) > MAX_SINGLE_WORD_SECONDS {
                    (g_start, _) = tighten_span_with_rms(
                        audio_16k,
                        g_start,
                        first_w.end,
                        MAX_SINGLE_WORD_SECONDS,
                    );
                }
                if (g_end - last_w.start) > MAX_SINGLE_WORD_SECONDS {
                    (_, g_end) = tighten_span_with_rms(
                        audio_16k,
                        last_w.start,
                        g_end,
                        MAX_SINGLE_WORD_SECONDS,
                    );
                }
            }
            if g_end <= g_start {
                g_end = g_start + 0.25;
            }
            g_start = g_start.max(0.0);

            let words = grp
                .iter()
                .map(|w| {
                    let ws = w.start.clamp(g_start, g_end);
                    let we = w.end.clamp(ws, g_end);
                    (ws, we, w.word.clone())
                })
                .collect();

            cues.push(TightCue {
                start: g_start,
                end: g_end,
                text: text.to_string(),
                words,
            });
        }
    }

    cues
}

#[derive(Debug, Clone)]
pub struct NativeWhisperConfig {
    pub model_path: PathBuf,
    pub vad_model_path: Option<PathBuf>,
    pub language: String,
    pub use_gpu: bool,
    pub gpu_device: i32,
    /// Keep `false` on Pascal (GTX 1060 3GB); enable on Turing/Ampere/Ada if desired.
	pub flash_attn: bool,
    pub n_threads: Option<i32>,
    pub verbose_logs: bool,
    pub vad: VadConfig,
}

impl Default for NativeWhisperConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models").join("ggml-large-v3-turbo-q5_0.bin"),
            vad_model_path: Some(PathBuf::from("models").join("silero_vad.onnx")),
            language: "en".to_string(),
            use_gpu: true,
            gpu_device: 0,
            flash_attn: false,
            n_threads: None,
            verbose_logs: false,
            vad: VadConfig::default(),
        }
    }
}

/// Alignment heads for `large-v3-turbo` (matches `WHISPER_AHEADS_LARGE_V3_TURBO` in whisper.cpp).
const LARGE_V3_TURBO_AHEADS: [DtwAhead; 6] = [
    DtwAhead { n_text_layer: 2, n_head: 4 },
    DtwAhead { n_text_layer: 2, n_head: 11 },
    DtwAhead { n_text_layer: 3, n_head: 3 },
    DtwAhead { n_text_layer: 3, n_head: 6 },
    DtwAhead { n_text_layer: 3, n_head: 11 },
    DtwAhead { n_text_layer: 3, n_head: 14 },
];
const DTW_MEM_SIZE: usize = 128 * 1024 * 1024;

fn resolve_dtw_mode(model_path: &Path) -> Option<DtwMode<'static>> {
    let name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("turbo") {
        Some(DtwMode::Custom {
            aheads: &LARGE_V3_TURBO_AHEADS,
        })
    } else if name.contains("large-v3") || name.contains("large_v3") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::LargeV3,
        })
    } else if name.contains("large-v2") || name.contains("large_v2") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::LargeV2,
        })
    } else if name.contains("large-v1") || name.contains("large_v1") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::LargeV1,
        })
    } else if name.contains("medium.en") || name.contains("medium-en") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::MediumEn,
        })
    } else if name.contains("medium") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::Medium,
        })
    } else if name.contains("small.en") || name.contains("small-en") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::SmallEn,
        })
    } else if name.contains("small") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::Small,
        })
    } else if name.contains("base.en") || name.contains("base-en") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::BaseEn,
        })
    } else if name.contains("base") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::Base,
        })
    } else if name.contains("tiny.en") || name.contains("tiny-en") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::TinyEn,
        })
    } else if name.contains("tiny") {
        Some(DtwMode::ModelPreset {
            model_preset: DtwModelPreset::Tiny,
        })
    } else {
        None
    }
}

struct LoadedWhisper {
    ctx: WhisperContext,
    vad: Option<SileroVad>,
}

/// In-process warm `whisper.cpp` (`whisper-rs`) + ONNX Silero VAD transcriber.
pub struct NativeWhisperTranscriber {
    cfg: NativeWhisperConfig,
    loaded: Mutex<Option<LoadedWhisper>>,
}

impl NativeWhisperTranscriber {
    pub fn new(cfg: NativeWhisperConfig) -> Self {
        Self {
            cfg,
            loaded: Mutex::new(None),
        }
    }

    fn ensure_loaded<'a>(&self, guard: &'a mut Option<LoadedWhisper>) -> Result<&'a mut LoadedWhisper> {
        if guard.is_none() {
            if !self.cfg.model_path.is_file() {
                bail!(
                    "GGML Whisper model not found at {}. Place ggml-large-v3-turbo-q5_0.bin (or q8_0) there, or pass --whisper-model.",
                    self.cfg.model_path.display()
                );
            }
            let backend = if !self.cfg.use_gpu {
                "CPU"
            } else if cfg!(feature = "whisper-cuda") {
                "CUDA"
            } else if cfg!(feature = "whisper-vulkan") {
                "Vulkan"
            } else {
                "CPU (no GPU feature enabled)"
            };
            println!(
                "[Trimmer] Loading native Whisper ({}, {})...",
                self.cfg.model_path.display(),
                backend
            );

            let mut ctx_params = WhisperContextParameters::default();
            ctx_params.use_gpu(self.cfg.use_gpu);
            ctx_params.gpu_device(self.cfg.gpu_device);
            ctx_params.flash_attn(self.cfg.flash_attn);

            let mut dtw_enabled = false;
            if self.cfg.flash_attn {
                eprintln!(
                    "[Trimmer Warning] --whisper-flash-attn disables whisper.cpp DTW word timestamps; cue splitting may be coarser."
                );
            } else if let Some(dtw_mode) = resolve_dtw_mode(&self.cfg.model_path) {
                ctx_params.dtw_parameters.mode = dtw_mode;
                ctx_params.dtw_parameters.dtw_mem_size = DTW_MEM_SIZE;
                dtw_enabled = true;
            }

            let model_str = self
                .cfg
                .model_path
                .to_str()
                .context("whisper model path contains invalid UTF-8")?;
			if !self.cfg.verbose_logs {
				whisper_rs::install_logging_hooks();
			}
            let ctx = WhisperContext::new_with_params(model_str, ctx_params)
                .map_err(|e| anyhow::anyhow!("failed to initialize whisper.cpp context: {e}"))?;

            let vad = match self.cfg.vad_model_path.as_deref() {
                Some(p) if p.is_file() => Some(SileroVad::load(p)?),
                Some(p) => {
                    eprintln!(
                        "[Trimmer Warning] Silero VAD ONNX not found at {}; running Whisper without VAD pre-filter.",
                        p.display()
                    );
                    None
                }
                None => None,
            };

            println!("[Trimmer] Native Whisper ready ({backend}, DTW={dtw_enabled}).");
            *guard = Some(LoadedWhisper { ctx, vad });
        }
        Ok(guard.as_mut().unwrap())
    }
}

fn map_ts(raw_sec: f64, chunk_map: Option<&[SpeechChunkMap]>, offset_sec: f64, is_end: bool) -> f64 {
    let restored = match chunk_map {
        Some(map) => restore_timestamp(raw_sec, map, is_end),
        None => raw_sec,
    };
    restored + offset_sec
}

fn is_special_whisper_token(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.starts_with("[_") && trimmed.ends_with(']')
}

#[derive(Debug, Clone)]
struct RawToken {
    piece: String,
    heur_start: f64,
    heur_end: f64,
    dtw: Option<f64>,
}

/// Merges BPE sub-word tokens into `WordStamp`s, treating `t_dtw` as the token-end anchor
/// so cue starts stay aligned with speech onset and inter-speaker pauses trigger splits.
fn build_word_stamps(
    tokens: &[RawToken],
    seg_start: f64,
    seg_end: f64,
    min_time: f64,
) -> Vec<WordStamp> {
    struct WordAcc {
        word: String,
        heur_start: f64,
        heur_end: f64,
        dtw_first: Option<f64>,
        dtw_last: Option<f64>,
        alnum_dtw_last: Option<f64>,
    }

    let mut accs: Vec<WordAcc> = Vec::new();
    for tok in tokens {
        if tok.piece.is_empty() || is_special_whisper_token(&tok.piece) {
            continue;
        }
        let has_alnum = tok.piece.chars().any(char::is_alphanumeric);
        let starts_new = tok.piece.starts_with(char::is_whitespace) || accs.is_empty();
        if starts_new {
            accs.push(WordAcc {
                word: tok.piece.clone(),
                heur_start: tok.heur_start,
                heur_end: tok.heur_end,
                dtw_first: tok.dtw,
                dtw_last: tok.dtw,
                alnum_dtw_last: if has_alnum { tok.dtw } else { None },
            });
        } else if let Some(prev) = accs.last_mut() {
            prev.word.push_str(&tok.piece);
            prev.heur_end = prev.heur_end.max(tok.heur_end);
            if let Some(d) = tok.dtw {
                prev.dtw_first = Some(prev.dtw_first.map_or(d, |cur| cur.min(d)));
                prev.dtw_last = Some(prev.dtw_last.map_or(d, |cur| cur.max(d)));
                if has_alnum {
                    prev.alnum_dtw_last = Some(prev.alnum_dtw_last.map_or(d, |cur| cur.max(d)));
                }
            }
        }
    }

    let mut out: Vec<WordStamp> = Vec::with_capacity(accs.len());
    for acc in accs {
        let (mut start, mut end) = if let Some(d0) = acc.dtw_first {
            // `t_dtw` marks the right/end edge of each token, not its midpoint.
            // Prefer the last alphanumeric token so trailing punctuation drift doesn't swallow pauses.
            let d1 = acc.alnum_dtw_last.or(acc.dtw_last).unwrap_or(d0).max(d0);
            let span = d1 - d0;
            if span > 0.08 {
                (d0 - 0.14, d1)
            } else {
                let alnum_chars = acc
                    .word
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .count()
                    .max(1);
                let est_dur = ((alnum_chars as f64) * 0.065).clamp(0.08, 0.50);
                (d1 - est_dur, d1)
            }
        } else {
            (acc.heur_start, acc.heur_end)
        };

        start = start.max(min_time).max(seg_start - 0.25);
        end = end.min(seg_end + 0.15).max(start + 0.04);
        if let Some(prev) = out.last()
            && start < prev.end
        {
            start = prev.end;
            end = end.max(start + 0.04);
        }
        out.push(WordStamp {
            start,
            end,
            word: acc.word,
        });
    }
    out
}

/// Decodes MP4/MKV/WAV (or an optional `[start_sec, end_sec]` window) to 16 kHz mono f32 PCM.
pub fn decode_to_16k_mono_f32(
    media_path: &Path,
    start_sec: Option<f64>,
    end_sec: Option<f64>,
) -> Result<Vec<f32>> {
    let ffmpeg = resolve_ffmpeg_ingest_bin();
    let mut cmd = Command::new(&ffmpeg);
    cmd.args(["-nostdin", "-v", "error"]);
    if let Some(s) = start_sec
        && s > 0.0
    {
        cmd.args(["-ss", &format!("{s:.3}")]);
    }
    cmd.arg("-i").arg(media_path);
    if let Some(e) = end_sec {
        let dur = (e - start_sec.unwrap_or(0.0)).max(0.0);
        if dur <= 0.0 {
            return Ok(Vec::new());
        }
        cmd.args(["-t", &format!("{dur:.3}")]);
    }
    let out = cmd
        .args([
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("failed to spawn {ffmpeg} for PCM decode"))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("PCM decode failed for {}: {}", media_path.display(), err.trim());
    }

    let (chunks, _) = out.stdout.as_chunks::<4>();
    let mut pcm = Vec::with_capacity(chunks.len());
    for b in chunks {
        pcm.push(f32::from_le_bytes(*b));
    }
    Ok(pcm)
}

impl Transcriber for NativeWhisperTranscriber {
    fn transcribe_chunk(
        &self,
        mp4_path: &Path,
        beam_size: usize,
        initial_prompt: &str,
        vad_filter: bool,
        start_sec: Option<f64>,
        end_sec: Option<f64>,
    ) -> Result<Vec<RawSegment>> {
        self.transcribe_with_options(
            mp4_path,
            &TranscribeOptions {
                beam_size,
                initial_prompt,
                vad_filter,
                start_sec,
                end_sec,
                no_speech_thold: None,
                audio_16k: None,
            },
        )
    }

    fn transcribe_with_options(
        &self,
        mp4_path: &Path,
        opts: &TranscribeOptions<'_>,
    ) -> Result<Vec<RawSegment>> {
        let offset_sec = opts.start_sec.unwrap_or(0.0).max(0.0);
        let pcm: Cow<'_, [f32]> = if let Some(full_pcm) = opts.audio_16k {
            let i0 = ((offset_sec * 16_000.0).round() as usize).min(full_pcm.len());
            let i1 = match opts.end_sec {
                Some(e) => ((e.max(offset_sec) * 16_000.0).round() as usize).min(full_pcm.len()),
                None => full_pcm.len(),
            };
            Cow::Borrowed(&full_pcm[i0..i1])
        } else {
            Cow::Owned(decode_to_16k_mono_f32(
                mp4_path,
                opts.start_sec,
                opts.end_sec,
            )?)
        };
        if pcm.len() < 400 {
            return Ok(Vec::new());
        }

        let mut guard = self
            .loaded
            .lock()
            .map_err(|_| anyhow::anyhow!("native whisper mutex poisoned"))?;
        let engine = self.ensure_loaded(&mut guard)?;

        let (speech_pcm, chunk_map): (Cow<'_, [f32]>, Option<Vec<SpeechChunkMap>>) =
            if opts.vad_filter && let Some(ref mut vad) = engine.vad {
                let spans = vad.detect_speech(&pcm, &self.cfg.vad)?;
                if spans.is_empty() {
                    return Ok(Vec::new());
                }
                let collected = collect_speech_chunks(&pcm, &spans);
                if collected.pcm.len() < 400 {
                    return Ok(Vec::new());
                }
                (Cow::Owned(collected.pcm), Some(collected.chunks))
            } else {
                (pcm, None)
            };

        let strategy = if opts.beam_size > 1 {
            SamplingStrategy::BeamSearch {
                beam_size: opts.beam_size as i32,
                patience: -1.0,
            }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };

        let mut params = FullParams::new(strategy);
        params.set_language(Some(self.cfg.language.as_str()));
        params.set_translate(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_no_context(true);
        params.set_single_segment(false);
        params.set_temperature(0.0);
        params.set_temperature_inc(0.2);
        params.set_entropy_thold(2.4);
        params.set_no_speech_thold(opts.no_speech_thold.unwrap_or(0.6));
        params.set_token_timestamps(true);
        if let Some(threads) = self.cfg.n_threads {
            params.set_n_threads(threads);
        }
        if !opts.initial_prompt.trim().is_empty() {
            params.set_initial_prompt(opts.initial_prompt);
        }

        // Fresh state per chunk keeps the 874 MB model warm in VRAM while preventing cross-chunk DTW/decoder drift.
        let mut state = engine
            .ctx
            .create_state()
            .map_err(|e| anyhow::anyhow!("whisper create_state failed: {e}"))?;
        state
            .full(params, &speech_pcm)
            .map_err(|e| anyhow::anyhow!("whisper inference failed: {e}"))?;

        let map_ref = chunk_map.as_deref();
        let mut segments = Vec::new();
        let mut prev_seg_end = offset_sec;
        for seg in state.as_iter() {
            let text = seg
                .to_str_lossy()
                .map(|c| c.trim().to_string())
                .unwrap_or_default();
            if text.is_empty() {
                continue;
            }
            let seg_start = map_ts(seg.start_timestamp() as f64 * 0.01, map_ref, offset_sec, false)
                .max(prev_seg_end);
            let seg_end = map_ts(seg.end_timestamp() as f64 * 0.01, map_ref, offset_sec, true)
                .max(seg_start);

            let n_tok = seg.n_tokens();
            let mut raw_tokens = Vec::with_capacity(n_tok.max(0) as usize);
            for ti in 0..n_tok {
                let Some(tok) = seg.get_token(ti) else {
                    continue;
                };
                let piece = match tok.to_str_lossy() {
                    Ok(c) => c.into_owned(),
                    Err(_) => continue,
                };
                let td = tok.token_data();
                let heur_start = map_ts(td.t0 as f64 * 0.01, map_ref, offset_sec, false);
                let heur_end = map_ts(td.t1 as f64 * 0.01, map_ref, offset_sec, true).max(heur_start);
                let dtw = (td.t_dtw >= 0)
                    .then(|| map_ts(td.t_dtw as f64 * 0.01, map_ref, offset_sec, true));
                raw_tokens.push(RawToken {
                    piece,
                    heur_start,
                    heur_end,
                    dtw,
                });
            }

            let words = build_word_stamps(&raw_tokens, seg_start, seg_end, prev_seg_end);
            let (final_start, final_end) = if let (Some(f), Some(l)) = (words.first(), words.last())
            {
                (seg_start.min(f.start).max(prev_seg_end), seg_end.max(l.end))
            } else {
                (seg_start, seg_end)
            };

            if final_end > final_start {
                prev_seg_end = final_end;
                segments.push(RawSegment {
                    start: final_start,
                    end: final_end,
                    text,
                    words,
                });
            }
        }

        Ok(segments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtw_word_stamps_preserve_turn_pause_and_ignore_punct_drift() {
        let tokens = vec![
            RawToken { piece: " I".into(), heur_start: 11.45, heur_end: 11.80, dtw: Some(11.50) },
            RawToken { piece: " think".into(), heur_start: 11.80, heur_end: 12.20, dtw: Some(11.85) },
            RawToken { piece: " it's".into(), heur_start: 12.20, heur_end: 12.50, dtw: Some(12.10) },
            RawToken { piece: " Sun".into(), heur_start: 12.50, heur_end: 12.80, dtw: Some(12.30) },
            RawToken { piece: "day".into(), heur_start: 12.80, heur_end: 13.10, dtw: Some(12.60) },
            // Punctuation drift near the next speaker should not swallow the pause gap.
            RawToken { piece: ".".into(), heur_start: 13.10, heur_end: 13.30, dtw: Some(13.15) },
            RawToken { piece: " That".into(), heur_start: 13.30, heur_end: 13.90, dtw: Some(13.45) },
            RawToken { piece: " is".into(), heur_start: 13.90, heur_end: 14.30, dtw: Some(13.70) },
            RawToken { piece: " exciting.".into(), heur_start: 14.30, heur_end: 15.00, dtw: Some(14.35) },
        ];
        let words = build_word_stamps(&tokens, 11.45, 15.04, 0.0);
        let seg = RawSegment {
            start: 11.45,
            end: 15.04,
            text: "I think it's Sunday. That is exciting.".into(),
            words,
        };
        let cues = extract_tight_cues(&[seg], None);
        assert_eq!(cues.len(), 2, "expected DTW pause split, got {cues:?}");
        assert_eq!(cues[0].text, "I think it's Sunday.");
        assert_eq!(cues[1].text, "That is exciting.");
    }
	
	#[test]
    fn dtw_word_stamps_split_short_single_letter_turn_opener() {
        let tokens = vec![
            RawToken { piece: " Who".into(), heur_start: 15.70, heur_end: 15.95, dtw: Some(15.90) },
            RawToken { piece: " knows".into(), heur_start: 15.95, heur_end: 16.28, dtw: Some(16.28) },
            RawToken { piece: "?".into(), heur_start: 16.28, heur_end: 16.35, dtw: Some(16.35) },
            RawToken { piece: " I".into(), heur_start: 16.55, heur_end: 16.65, dtw: Some(16.62) },
            RawToken { piece: " think".into(), heur_start: 16.65, heur_end: 16.95, dtw: Some(16.92) },
            RawToken { piece: " so.".into(), heur_start: 16.95, heur_end: 17.20, dtw: Some(17.18) },
        ];
        let words = build_word_stamps(&tokens, 15.70, 17.25, 0.0);
        let seg = RawSegment {
            start: 15.70,
            end: 17.25,
            text: "Who knows? I think so.".into(),
            words,
        };
        let cues = extract_tight_cues(&[seg], None);
        assert_eq!(cues.len(), 2, "expected split before 1-letter opener, got {cues:?}");
        assert_eq!(cues[0].text, "Who knows?");
        assert_eq!(cues[1].text, "I think so.");
    }
}