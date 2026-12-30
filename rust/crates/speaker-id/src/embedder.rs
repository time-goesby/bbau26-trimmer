use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::Tensor;
use uuid::Uuid;

use crate::fbank::NUM_MEL_BINS;
use crate::{default_models_dir, l2_normalize, slugify_actor};

const DEFAULT_HF_REPO: &str = "Wespeaker/wespeaker-voxceleb-resnet34-LM";
const DEFAULT_ONNX_FILE: &str = "voxceleb_resnet34_LM.onnx";

pub trait VoiceEmbedder: Send + Sync {
    fn embed_fbank(&self, num_frames: usize, fbank: Vec<f32>) -> Result<Vec<f32>>;
    fn model_name(&self) -> &str;
}

pub struct OnnxWeSpeakerEmbedder {
    model_name: String,
    explicit_onnx: Option<PathBuf>,
    voiceprints_dir: PathBuf,
    intra_threads: usize,
    session: Mutex<Option<Session>>,
}

impl OnnxWeSpeakerEmbedder {
    pub fn new(
        model_name: impl Into<String>,
        explicit_onnx: Option<PathBuf>,
        voiceprints_dir: &Path,
    ) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        Self {
            model_name: model_name.into(),
            explicit_onnx,
            voiceprints_dir: voiceprints_dir.to_path_buf(),
            intra_threads: cpus.min(4),
            session: Mutex::new(None),
        }
    }

    fn resolve_hf_target(&self) -> (&str, &str) {
        match self.model_name.trim().to_lowercase().as_str() {
            "" | "english" | "resnet34" | "wespeaker/wespeaker-voxceleb-resnet34-lm" => {
                (DEFAULT_HF_REPO, DEFAULT_ONNX_FILE)
            }
            "resnet221" | "wespeaker/wespeaker-voxceleb-resnet221-lm" => (
                "Wespeaker/wespeaker-voxceleb-resnet221-LM",
                "voxceleb_resnet221_LM.onnx",
            ),
            "resnet293" | "wespeaker/wespeaker-voxceleb-resnet293-lm" => (
                "Wespeaker/wespeaker-voxceleb-resnet293-LM",
                "voxceleb_resnet293_LM.onnx",
            ),
            _ => (DEFAULT_HF_REPO, DEFAULT_ONNX_FILE),
        }
    }

    pub fn resolve_or_download_onnx(&self) -> Result<PathBuf> {
        if let Some(ref p) = self.explicit_onnx {
            if p.is_file() {
                return Ok(p.clone());
            }
            bail!("Explicit WeSpeaker ONNX file not found: {}", p.display());
        }

        let (repo_id, filename) = self.resolve_hf_target();
        let slug = slugify_actor(repo_id);

        let mut search_dirs = vec![default_models_dir().join(&slug)];
        if let Some(parent) = self.voiceprints_dir.parent() {
            search_dirs.push(parent.join("models").join(&slug));
        }

        for dir in &search_dirs {
            for cand_name in [filename, "model.onnx", "avg_model.onnx"] {
                let p = dir.join(cand_name);
                if p.is_file() && fs::metadata(&p).is_ok_and(|m| m.len() > 1_000_000) {
                    return Ok(p);
                }
            }
        }

        let dst_dir = default_models_dir().join(&slug);
        fs::create_dir_all(&dst_dir)?;
        let dst_path = dst_dir.join(filename);
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{filename}");
        println!(
            "[SpeakerID] Downloading WeSpeaker ONNX ({repo_id}/{filename}) -> {}...",
            dst_path.display()
        );

        let resp = ureq::get(&url)
            .timeout(Duration::from_secs(180))
            .call()
            .with_context(|| {
                format!(
                    "failed to download {url}. You can also pass --wespeaker-onnx <path> \
                     or set BBAU_WESPEAKER_ONNX."
                )
            })?;

        let tmp = dst_path.with_file_name(format!(
            ".{filename}.{}.tmp",
            &Uuid::new_v4().simple().to_string()[..8]
        ));
        let copy_res = (|| -> Result<u64> {
            let mut reader = resp.into_reader();
            let mut out = File::create(&tmp)?;
            let n = io::copy(&mut reader, &mut out)?;
            Ok(n)
        })();

        match copy_res {
            Ok(bytes) if bytes > 1_000_000 => {
                fs::rename(&tmp, &dst_path)?;
                Ok(dst_path)
            }
            Ok(bytes) => {
                let _ = fs::remove_file(&tmp);
                bail!("downloaded ONNX file unexpectedly small ({bytes} bytes) from {url}");
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }
}

impl VoiceEmbedder for OnnxWeSpeakerEmbedder {
    fn embed_fbank(&self, num_frames: usize, fbank: Vec<f32>) -> Result<Vec<f32>> {
        if num_frames == 0 || fbank.len() != num_frames * NUM_MEL_BINS {
            bail!("invalid fbank dimensions ({num_frames} x {NUM_MEL_BINS})");
        }

        let mut guard = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("WeSpeaker session mutex poisoned"))?;
        if guard.is_none() {
            let onnx_path = self.resolve_or_download_onnx()?;
            let env = media_core::shared_ort_env()?;
            let sess = Session::builder(env)
                .map_err(|e| anyhow::anyhow!("ort Session::builder failed: {e}"))?
                .with_intra_threads(self.intra_threads)
                .map_err(|e| anyhow::anyhow!("ort with_intra_threads failed: {e}"))?
                .commit_from_file(&onnx_path)
                .map_err(|e| {
                    anyhow::anyhow!("failed to load ONNX {}: {e}", onnx_path.display())
                })?;
            println!(
                "[SpeakerID] Loaded WeSpeaker ONNX ({}) on CPU ({} threads).",
                onnx_path.display(),
                self.intra_threads
            );
            *guard = Some(sess);
        }

        let sess = guard.as_mut().unwrap();
        let input_tensor = Tensor::from_array(([1usize, num_frames, NUM_MEL_BINS], fbank))
            .map_err(|e| anyhow::anyhow!("ort Tensor::from_array failed: {e}"))?;
        let outputs = sess
            .run(ort::inputs![input_tensor])
            .map_err(|e| anyhow::anyhow!("ort inference failed: {e}"))?;
        let (_shape, raw) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("ort output extraction failed: {e}"))?;

        let norm = l2_normalize(raw);
        if norm.is_empty() || !norm.iter().all(|v| v.is_finite()) {
            bail!("non-finite speaker embedding returned by ONNX model");
        }
        Ok(norm)
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }
}