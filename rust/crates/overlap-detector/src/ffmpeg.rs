use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

pub fn decode_pcm_16k(media_path: &Path) -> Result<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(media_path)
        .args(["-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"])
        .output()
        .context("failed to launch ffmpeg (is ffmpeg.exe on PATH?)")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ffmpeg exited with {}: {}",
            output.status,
            stderr.trim()
        );
    }

    let pcm: Vec<f32> = output
        .stdout
        .as_chunks::<4>().0.iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    Ok(pcm)
}