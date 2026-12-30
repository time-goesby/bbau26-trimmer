use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use uuid::Uuid;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

fn unique_suffix() -> String {
    let raw = Uuid::new_v4().simple().to_string();
    raw[..8].to_string()
}

pub fn atomic_write_text(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", unique_suffix()));
    let write_res = fs::write(&tmp, text.as_bytes())
        .with_context(|| format!("failed to write temp file {}", tmp.display()));
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to atomically replace {}", path.display()));
    }
    Ok(())
}

/// Reads a 1D little-endian `f32` (`<f4`) or `f64` (`<f8`) NumPy `.npy` file.
pub fn read_npy_f32_1d(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        bail!("invalid .npy magic in {}", path.display());
    }
    let major = bytes[6];
    let (header_start, header_len) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10usize, len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("truncated .npy v{major} header in {}", path.display());
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12usize, len)
        }
        v => bail!("unsupported .npy version {v} in {}", path.display()),
    };

    let data_start = header_start + header_len;
    if data_start > bytes.len() {
        bail!("truncated .npy header in {}", path.display());
    }
    let header = String::from_utf8_lossy(&bytes[header_start..data_start]);
    let data = &bytes[data_start..];

    if header.contains("'<f4'") || header.contains("\"<f4\"") || header.contains("'|f4'") {
        let (chunks, _) = data.as_chunks::<4>();
        Ok(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
    } else if header.contains("'<f8'") || header.contains("\"<f8\"") {
        let (chunks, _) = data.as_chunks::<8>();
        Ok(chunks
            .iter()
            .map(|&b| f64::from_le_bytes(b) as f32)
            .collect())
    } else {
        bail!("unsupported .npy dtype in {}: {header}", path.display());
    }
}

/// Atomically writes a 1D `f32` (`<f4`) NumPy `.npy` v1.0 file compatible with `np.load()`.
pub fn atomic_write_npy_f32_1d(path: &Path, arr: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
        arr.len()
    );
    // Pad header so preamble (10 bytes) + header + '\n' is a multiple of 64 bytes
    let total = 10 + header.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');

    let mut buf = Vec::with_capacity(10 + header.len() + arr.len() * 4);
    buf.extend_from_slice(NPY_MAGIC);
    buf.push(1); // major
    buf.push(0); // minor
    buf.extend_from_slice(&(header.len() as u16).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    for &v in arr {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vp");
    let tmp = path.with_file_name(format!(".{stem}.{}.npy", unique_suffix()));
    if let Err(e) = fs::write(&tmp, &buf) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to write {}", tmp.display()));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to replace {}", path.display()));
    }
    Ok(())
}

/// Atomically writes mono 16-bit PCM WAV and returns its lowercase SHA-256 hex digest.
pub fn atomic_write_wav_16k(path: &Path, audio_16k: &[f32], sr: u32) -> Result<String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let data_bytes = (audio_16k.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sr * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in audio_16k {
        let scaled = (sample * 32_767.0).clamp(-32_768.0, 32_767.0) as i16;
        wav.extend_from_slice(&scaled.to_le_bytes());
    }

    let digest = Sha256::digest(&wav);
    let sha_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("sample");
    let tmp = path.with_file_name(format!(".{stem}.{}.wav", unique_suffix()));
    if let Err(e) = fs::write(&tmp, &wav) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to write {}", tmp.display()));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed to replace {}", path.display()));
    }
    Ok(sha_hex)
}