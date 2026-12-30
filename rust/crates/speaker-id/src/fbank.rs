use std::f64::consts::PI;
use std::sync::OnceLock;

pub const SAMPLE_RATE: usize = 16_000;
pub const NUM_MEL_BINS: usize = 80;
const FRAME_LEN: usize = 400; // 25 ms @ 16 kHz
const FRAME_SHIFT: usize = 160; // 10 ms @ 16 kHz
const FFT_SIZE: usize = 512; // next power of two >= 400
const NUM_FFT_BINS: usize = FFT_SIZE / 2; // 256 (Nyquist bin 256 has weight 0)
const PREEMPH: f64 = 0.97;
const LOW_FREQ: f64 = 20.0;
const HIGH_FREQ: f64 = 8_000.0;

struct FbankTables {
    hamming: [f64; FRAME_LEN],
    mel_bins: Vec<Vec<(usize, f64)>>,
}

fn mel_scale(freq: f64) -> f64 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

fn fbank_tables() -> &'static FbankTables {
    static TABLES: OnceLock<FbankTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut hamming = [0.0_f64; FRAME_LEN];
        let denom = (FRAME_LEN - 1) as f64;
        for (i, w) in hamming.iter_mut().enumerate() {
            *w = 0.54 - 0.46 * (2.0 * PI * i as f64 / denom).cos();
        }

        let mel_low = mel_scale(LOW_FREQ);
        let mel_high = mel_scale(HIGH_FREQ);
        let mel_delta = (mel_high - mel_low) / (NUM_MEL_BINS + 1) as f64;
        let fft_bin_width = SAMPLE_RATE as f64 / FFT_SIZE as f64;

        let mut mel_bins = Vec::with_capacity(NUM_MEL_BINS);
        for b in 0..NUM_MEL_BINS {
            let left_mel = mel_low + b as f64 * mel_delta;
            let center_mel = mel_low + (b + 1) as f64 * mel_delta;
            let right_mel = mel_low + (b + 2) as f64 * mel_delta;

            let mut weights = Vec::new();
            for k in 0..NUM_FFT_BINS {
                let m = mel_scale(k as f64 * fft_bin_width);
                let up = (m - left_mel) / (center_mel - left_mel);
                let down = (right_mel - m) / (right_mel - center_mel);
                let w = up.min(down).max(0.0);
                if w > 0.0 {
                    weights.push((k, w));
                }
            }
            mel_bins.push(weights);
        }

        FbankTables { hamming, mel_bins }
    })
}

/// In-place radix-2 Cooley-Tukey FFT for `FFT_SIZE = 512`.
fn fft_512(re: &mut [f64; FFT_SIZE], im: &mut [f64; FFT_SIZE]) {
    let mut j = 0usize;
    for i in 1..FFT_SIZE {
        let mut bit = FFT_SIZE >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= FFT_SIZE {
        let half = len >> 1;
        let angle = -2.0 * PI / len as f64;
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0;
        while i < FFT_SIZE {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;

                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Computes WeSpeaker/Kaldi 80-dim log-Mel filterbank features from mono 16 kHz PCM in `[-1.0, 1.0]`.
/// Returns `(num_frames, flat_row_major_f32)` with shape `[num_frames, 80]`.
pub fn compute_kaldi_fbank(audio_16k: &[f32], cmn: bool) -> (usize, Vec<f32>) {
    if audio_16k.len() < FRAME_LEN {
        return (0, Vec::new());
    }
    let num_frames = 1 + (audio_16k.len() - FRAME_LEN) / FRAME_SHIFT;
    let tables = fbank_tables();
    let mut feats = vec![0.0_f32; num_frames * NUM_MEL_BINS];

    let mut frame = [0.0_f64; FRAME_LEN];
    let mut re = [0.0_f64; FFT_SIZE];
    let mut im = [0.0_f64; FFT_SIZE];
    let mut power = [0.0_f64; NUM_FFT_BINS];
    let eps = f32::EPSILON as f64;

    for f in 0..num_frames {
        let start = f * FRAME_SHIFT;
        let mut sum = 0.0_f64;
        for (i, dst) in frame.iter_mut().enumerate() {
            // WeSpeaker scales float PCM [-1, 1] by 2^15 before kaldi.fbank
            let v = audio_16k[start + i] as f64 * 32_768.0;
            *dst = v;
            sum += v;
        }

        // Remove DC offset per frame
        let mean = sum / FRAME_LEN as f64;
        for v in &mut frame {
            *v -= mean;
        }

        // Kaldi preemphasis (index 0 subtracts 0.97 * itself)
        for i in (1..FRAME_LEN).rev() {
            frame[i] -= PREEMPH * frame[i - 1];
        }
        frame[0] *= 1.0 - PREEMPH;

        // Window + zero-pad to 512
        for i in 0..FRAME_LEN {
            re[i] = frame[i] * tables.hamming[i];
            im[i] = 0.0;
        }
        for i in FRAME_LEN..FFT_SIZE {
            re[i] = 0.0;
            im[i] = 0.0;
        }

        fft_512(&mut re, &mut im);

        for k in 0..NUM_FFT_BINS {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        let row = &mut feats[f * NUM_MEL_BINS..(f + 1) * NUM_MEL_BINS];
        for (b, bin_weights) in tables.mel_bins.iter().enumerate() {
            let mut energy = 0.0_f64;
            for &(k, w) in bin_weights {
                energy += power[k] * w;
            }
            row[b] = energy.max(eps).ln() as f32;
        }
    }

    if cmn && num_frames > 0 {
        let mut col_mean = [0.0_f64; NUM_MEL_BINS];
        for f in 0..num_frames {
            let row = &feats[f * NUM_MEL_BINS..(f + 1) * NUM_MEL_BINS];
            for (b, &v) in row.iter().enumerate() {
                col_mean[b] += v as f64;
            }
        }
        for m in &mut col_mean {
            *m /= num_frames as f64;
        }
        for f in 0..num_frames {
            let row = &mut feats[f * NUM_MEL_BINS..(f + 1) * NUM_MEL_BINS];
            for (b, v) in row.iter_mut().enumerate() {
                *v -= col_mean[b] as f32;
            }
        }
    }

    (num_frames, feats)
}