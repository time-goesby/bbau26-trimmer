use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use ort::session::Session;
use ort::value::TensorRef;

use crate::OverlapModel;

pub const OVERLAP_MODEL_URL: &str =
    "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/main/onnx/model.onnx";

pub fn default_model_path() -> PathBuf {
    PathBuf::from("models")
        .join("pyannote_segmentation_3_0")
        .join("model.onnx")
}

pub fn ensure_model_file(model_path: &Path) -> Result<PathBuf> {
    if fs::metadata(model_path).map(|m| m.len() > 1_000_000).unwrap_or(false) {
        return Ok(model_path.to_path_buf());
    }

    if let Some(parent) = model_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let file_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.onnx");
    let tmp_path = model_path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));

    eprintln!(
        "[Overlap] Downloading pyannote-segmentation-3.0 ONNX (~6 MB) to {}...",
        model_path.display()
    );

    let download_result: Result<()> = (|| {
        let agent = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_body(Some(Duration::from_secs(60)))
            .build()
            .new_agent();

        let resp = agent
            .get(OVERLAP_MODEL_URL)
            .call()
            .context("HTTP request for pyannote ONNX model failed")?;

        let mut reader = resp.into_body().into_reader();
        let mut out = File::create(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        io::copy(&mut reader, &mut out).context("failed while streaming model bytes to disk")?;
        out.sync_all()?;
        // `out` drops here before rename (required on Windows).
        Ok(())
    })();

    if let Err(err) = download_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if model_path.exists() {
        let _ = fs::remove_file(model_path);
    }
    fs::rename(&tmp_path, model_path).with_context(|| {
        format!(
            "failed to move {} -> {}",
            tmp_path.display(),
            model_path.display()
        )
    })?;

    Ok(model_path.to_path_buf())
}

pub struct OrtOverlapModel {
    session: Session,
}

impl OrtOverlapModel {
    pub fn load(model_path: &Path) -> Result<Self> {
        let model_file = ensure_model_file(model_path)?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(4);

        let env = media_core::shared_ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("failed to create ONNX session builder: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("failed to set ONNX intra threads: {e}"))?
            .commit_from_file(&model_file)
            .map_err(|e| {
                anyhow::anyhow!(
                    "failed to load ONNX model from {}: {e}",
                    model_file.display()
                )
            })?;

        Ok(Self { session })
    }
}

impl OverlapModel for OrtOverlapModel {
    type Error = anyhow::Error;

    fn infer_window(&mut self, window_16k: &[f32]) -> Result<Vec<[f32; 7]>> {
        let input = TensorRef::from_array_view(([1usize, 1, window_16k.len()], window_16k))
            .map_err(|e| anyhow::anyhow!("failed to build input tensor view: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![input])
            .map_err(|e| anyhow::anyhow!("ONNX inference failed: {e}"))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("failed to extract output logits tensor: {e}"))?;

        if shape.len() != 3 || shape[2] != 7 {
            bail!("unexpected ONNX output shape {shape:?}, expected [1, num_frames, 7]");
        }

        let num_frames = shape[1] as usize;
        let mut frames = Vec::with_capacity(num_frames);
        for chunk in data.as_chunks::<7>().0.iter().take(num_frames) {
            frames.push([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
            ]);
        }
        Ok(frames)
    }
}