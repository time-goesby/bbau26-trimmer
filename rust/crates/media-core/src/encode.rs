use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::probe::{
    is_nvenc_passthrough_candidate, probe_audio_sample_rate, probe_media_duration_cached,
    probe_nvenc_stream_spec, probe_nvenc_stream_spec_cached, probe_stream_signature_cached,
    specs_avcc_compatible,
};
use crate::{
    MediaSlice, NVENC_LEVEL, NVENC_MAX_TRIM_INPUTS, NVENC_PROFILE, escape_concat_path,
    escape_ffmpeg_filter_path, resolve_ffmpeg_bin, resolve_ffmpeg_ingest_bin,
    resolve_ffmpeg_threads, resolve_filter_threads, resolve_nvenc_surfaces, resolve_nvenc_tune,
};

#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub cq: u32,
    pub preset: String,
    pub max_inputs_per_pass: usize,
    pub label: String,
    pub meta_path: Option<PathBuf>,
    pub audio_fade_sec: f64,
    pub sync_audio: bool,
    pub timeout_sec: u64,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            cq: 21,
            preset: "p1".to_string(),
            max_inputs_per_pass: NVENC_MAX_TRIM_INPUTS,
            label: "NVENC".to_string(),
            meta_path: None,
            audio_fade_sec: 0.0,
            sync_audio: true,
            timeout_sec: 300,
        }
    }
}

/// Shared NVENC mutex so concurrent workers never oversubscribe 3GB GTX 1060 VRAM.
pub fn global_nvenc_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn apply_hidden_flags(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Runs a managed subprocess with timeout enforcement and optional NVENC lock serialization.
pub fn run_managed_command(
    program: &str,
    args: &[String],
    timeout_sec: u64,
    serialize_nvenc: bool,
    label: &str,
) -> (i32, String) {
    let _guard = if serialize_nvenc {
        global_nvenc_lock().lock().ok()
    } else {
        None
    };

    let mut cmd = Command::new(program);
    apply_hidden_flags(&mut cmd);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (-1, format!("{label} spawn failed: {e}")),
    };

    let mut stderr_pipe = child.stderr.take();
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe {
            let _ = std::io::Read::read_to_end(pipe, &mut buf);
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_sec.max(5));
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stderr_handle.join();
                    return (-1, format!("{label} timed out after {timeout_sec}s"));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = stderr_handle.join();
                return (-1, format!("{label} wait error: {e}"));
            }
        }
    };

    let err_msg = stderr_handle.join().unwrap_or_default();
    (exit_code, err_msg)
}

/// Uses `-/filter_complex` on FFmpeg 7.0+ and falls back to `-filter_complex_script` on FFmpeg <= 6.x.
pub fn filter_complex_script_flag() -> &'static str {
    static FLAG: OnceLock<&'static str> = OnceLock::new();
    FLAG.get_or_init(|| {
        let null_dev = if cfg!(windows) { "NUL" } else { "/dev/null" };
        let mut cmd = Command::new(resolve_ffmpeg_bin());
        apply_hidden_flags(&mut cmd);
        let res = cmd
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-/filter_complex",
                null_dev,
                "-f",
                "null",
                "-",
            ])
            .output();
        match res {
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).to_lowercase();
                if err.contains("unrecognized option") {
                    "-filter_complex_script"
                } else {
                    "-/filter_complex"
                }
            }
            Err(_) => "-filter_complex_script",
        }
    })
}

fn push_nvenc_video_args(args: &mut Vec<String>, cq: u32, preset: &str) {
    args.extend([
        "-c:v".into(),
        "h264_nvenc".into(),
        "-profile:v".into(),
        NVENC_PROFILE.into(),
        "-level".into(),
        NVENC_LEVEL.into(),
        "-coder".into(),
        "cabac".into(),
        "-preset".into(),
        preset.into(),
    ]);
    if let Some(tune) = resolve_nvenc_tune() {
        args.push("-tune".into());
        args.push(tune);
    }
    args.extend([
        "-rc".into(),
        "vbr".into(),
        "-cq".into(),
        cq.to_string(),
        "-b:v".into(),
        "0".into(),
        "-maxrate".into(),
        "8M".into(),
        "-bufsize".into(),
        "16M".into(),
        "-g".into(),
        "30".into(),
        "-forced-idr".into(),
        "1".into(),
        "-strict_gop".into(),
        "1".into(),
        "-rc-lookahead".into(),
        "0".into(),
        "-surfaces".into(),
        resolve_nvenc_surfaces(),
        "-spatial-aq".into(),
        "0".into(),
        "-temporal-aq".into(),
        "0".into(),
    ]);
}

/// Encodes `<= max_inputs_per_pass` slices with fast input seeking + NVENC 1s IDR keyframes.
pub fn encode_slice_group(
    slices: &[MediaSlice],
    out_mp4: &Path,
    audio_rate: u32,
    opts: &EncodeOptions,
    target_dims: Option<(u32, u32)>,
) -> bool {
    if slices.is_empty() {
        return false;
    }
    let stem = out_mp4
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("slice");
    let script_path = out_mp4.with_file_name(format!(".{stem}.filter.txt"));

    let mut args = vec![
        "-y".into(),
        "-nostdin".into(),
        "-loglevel".into(),
        "error".into(),
        "-threads".into(),
        resolve_ffmpeg_threads(),
        "-filter_threads".into(),
        resolve_filter_threads(),
    ];

    let dims: Vec<(u32, u32)> = slices
        .iter()
        .filter_map(|sl| probe_stream_signature_cached(&sl.src_mp4))
        .filter_map(|sig| sig.video)
        .filter_map(|v| Some((v.width?, v.height?)))
        .collect();

    let (mixed_dims, scale_dims) = if let Some(td) = target_dims {
        (dims.iter().any(|&d| d != td), Some(td))
    } else {
        let first = dims.first().copied();
        let is_mixed = dims.iter().any(|&d| Some(d) != first);
        let best = if is_mixed {
            dims.iter().copied().max_by_key(|&(w, h)| w * h)
        } else {
            None
        };
        (is_mixed, best)
    };

    let mut filter_lines = Vec::with_capacity(slices.len() + 1);
    let mut concat_pins = String::new();
    let use_fades = opts.audio_fade_sec > 0.0 && slices.len() > 1;

    for (idx, sl) in slices.iter().enumerate() {
        args.extend([
            "-ss".into(),
            format!("{:.3}", sl.start_sec),
            "-t".into(),
            format!("{:.3}", sl.duration_sec),
            "-i".into(),
            sl.src_mp4.to_string_lossy().into_owned(),
        ]);
        let v_chain = if mixed_dims
            && let Some((tw, th)) = scale_dims
        {
            format!(
                "scale={tw}:{th}:force_original_aspect_ratio=decrease:\
                 in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,\
                 pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
            )
        } else {
            "setpts=PTS-STARTPTS".to_string()
        };

        let mut a_chain = format!(
            "aformat=sample_rates={audio_rate}:channel_layouts=stereo,asetpts=PTS-STARTPTS"
        );
        if use_fades && sl.duration_sec >= (opts.audio_fade_sec * 4.0).max(0.30) {
            let fade_out_st = (sl.duration_sec - opts.audio_fade_sec).max(0.0);
            a_chain.push_str(&format!(
                ",afade=t=in:st=0:d={:.3},afade=t=out:st={fade_out_st:.3}:d={:.3}",
                opts.audio_fade_sec, opts.audio_fade_sec
            ));
        }

        filter_lines.push(format!("[{idx}:v]{v_chain}[v{idx}];[{idx}:a]{a_chain}[a{idx}]"));
        concat_pins.push_str(&format!("[v{idx}][a{idx}]"));
    }

    filter_lines.push(format!(
        "{concat_pins}concat=n={}:v=1:a=1[vcat][acat];\
         [vcat]fps=30,setpts=PTS-STARTPTS[outv];\
         [acat]aresample=async=1:first_pts=0,asetpts=PTS-STARTPTS[outa]",
        slices.len()
    ));

    if let Err(e) = fs::write(&script_path, filter_lines.join(";\n")) {
        eprintln!("[{} Error] Failed writing filter script: {e}", opts.label);
        return false;
    }

    let has_meta = opts
        .meta_path
        .as_deref()
        .is_some_and(|p| p.is_file() && fs::metadata(p).is_ok_and(|m| m.len() > 0));
    let meta_idx = slices.len();
    if has_meta && let Some(ref mp) = opts.meta_path {
        args.extend([
            "-f".into(),
            "ffmetadata".into(),
            "-i".into(),
            mp.to_string_lossy().into_owned(),
        ]);
    }

    args.extend([
        filter_complex_script_flag().into(),
        script_path.to_string_lossy().into_owned(),
        "-map".into(),
        "[outv]".into(),
        "-map".into(),
        "[outa]".into(),
    ]);
    if has_meta {
        args.extend([
            "-map_metadata".into(),
            meta_idx.to_string(),
            "-map_chapters".into(),
            meta_idx.to_string(),
        ]);
    }

    push_nvenc_video_args(&mut args, opts.cq, &opts.preset);
    args.extend([
        "-c:a".into(),
        "aac".into(),
        "-ar".into(),
        audio_rate.to_string(),
        "-ac".into(),
        "2".into(),
        "-b:a".into(),
        "128k".into(),
        "-movflags".into(),
        "+faststart".into(),
        out_mp4.to_string_lossy().into_owned(),
    ]);

    let (rc, err_msg) = run_managed_command(
        &resolve_ffmpeg_bin(),
        &args,
        opts.timeout_sec,
        true,
        &opts.label,
    );
    let _ = fs::remove_file(&script_path);

    if rc != 0 || !fs::metadata(out_mp4).is_ok_and(|m| m.len() > 0) {
        eprintln!("[{} Error] {err_msg}", opts.label);
        let _ = fs::remove_file(out_mp4);
        return false;
    }
    true
}

/// Concatenates uniform MP4 files via `-f concat` with optional FFMETADATA1 chapters and AAC resync.
pub fn concat_files_copy(
    input_paths: &[PathBuf],
    out_path: &Path,
    meta_path: Option<&Path>,
    sync_audio: bool,
    audio_rate: u32,
    timeout_sec: u64,
    label: &str,
) -> bool {
    if input_paths.is_empty() {
        return false;
    }
    let stem = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("concat");
    let list_file = out_path.with_file_name(format!(".{stem}.concat.txt"));
    let list_body: String = input_paths
        .iter()
        .map(|p| format!("file '{}'", escape_concat_path(p)))
        .collect::<Vec<_>>()
        .join("\n");
    if let Err(e) = fs::write(&list_file, list_body) {
        eprintln!("[{label} Error] Failed writing concat list: {e}");
        return false;
    }

    let mut args = vec![
        "-y".into(),
        "-nostdin".into(),
        "-loglevel".into(),
        "error".into(),
        "-f".into(),
        "concat".into(),
        "-safe".into(),
        "0".into(),
        "-i".into(),
        list_file.to_string_lossy().into_owned(),
    ];

    let has_meta =
        meta_path.is_some_and(|p| p.is_file() && fs::metadata(p).is_ok_and(|m| m.len() > 0));
    if has_meta && let Some(mp) = meta_path {
        args.extend([
            "-f".into(),
            "ffmetadata".into(),
            "-i".into(),
            mp.to_string_lossy().into_owned(),
        ]);
    }

    args.extend(["-map".into(), "0:v".into(), "-map".into(), "0:a?".into()]);
    if has_meta {
        args.extend([
            "-map_metadata".into(),
            "1".into(),
            "-map_chapters".into(),
            "1".into(),
        ]);
    }

    if sync_audio {
        args.extend([
            "-c:v".into(),
            "copy".into(),
            "-c:a".into(),
            "aac".into(),
            "-ar".into(),
            audio_rate.to_string(),
            "-ac".into(),
            "2".into(),
            "-b:a".into(),
            "128k".into(),
            "-af".into(),
            "aresample=async=1000:first_pts=0".into(),
            "-movflags".into(),
            "+faststart".into(),
            out_path.to_string_lossy().into_owned(),
        ]);
    } else {
        args.extend([
            "-c".into(),
            "copy".into(),
            "-movflags".into(),
            "+faststart".into(),
            out_path.to_string_lossy().into_owned(),
        ]);
    }

    let (rc, err_msg) = run_managed_command(
        &resolve_ffmpeg_ingest_bin(),
        &args,
        timeout_sec,
        false,
        label,
    );
    let _ = fs::remove_file(&list_file);

    if rc != 0 || !fs::metadata(out_path).is_ok_and(|m| m.len() > 0) {
        eprintln!("[{label} Error] {err_msg}");
        let _ = fs::remove_file(out_path);
        return false;
    }
    true
}

/// Extracts and concatenates `slices` into `out_mp4`, batching into sub-clips when needed.
pub fn encode_and_concat_slices(
    slices: &[MediaSlice],
    out_mp4: &Path,
    opts: &EncodeOptions,
) -> bool {
    if opts.max_inputs_per_pass == 0 {
        return false;
    }
    let valid: Vec<MediaSlice> = slices
        .iter()
        .filter(|sl| sl.duration_sec >= 0.25 && sl.src_mp4.is_file())
        .cloned()
        .collect();
    if valid.is_empty() {
        return false;
    }

    let audio_rate = probe_audio_sample_rate(&valid[0].src_mp4, 48_000);
    if valid.len() <= opts.max_inputs_per_pass {
        return encode_slice_group(&valid, out_mp4, audio_rate, opts, None);
    }

    let all_dims: Vec<(u32, u32)> = valid
        .iter()
        .filter_map(|sl| probe_stream_signature_cached(&sl.src_mp4))
        .filter_map(|sig| sig.video)
        .filter_map(|v| Some((v.width?, v.height?)))
        .collect();
    let first_dim = all_dims.first().copied();
    let global_target_dims = if all_dims.iter().any(|&d| Some(d) != first_dim) {
        all_dims.iter().copied().max_by_key(|&(w, h)| w * h)
    } else {
        None
    };

    let stem = out_mp4
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("out");
    let tmp_dir = out_mp4
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!(".trim_{stem}_{}", std::process::id()));
    if fs::create_dir_all(&tmp_dir).is_err() {
        return false;
    }

    let mut sub_opts = opts.clone();
    sub_opts.meta_path = None;
    let mut sub_clips = Vec::new();
    let mut ok = true;

    for (b_idx, group) in valid.chunks(opts.max_inputs_per_pass).enumerate() {
        let sub_mp4 = tmp_dir.join(format!("sub_{:03}.mp4", b_idx + 1));
        if !encode_slice_group(group, &sub_mp4, audio_rate, &sub_opts, global_target_dims) {
            ok = false;
            break;
        }
        sub_clips.push(sub_mp4);
    }

    if ok {
        let copy_label = format!("{} Copy", opts.label);
        ok = concat_files_copy(
            &sub_clips,
            out_mp4,
            opts.meta_path.as_deref(),
            false,
            audio_rate,
            180,
            &copy_label,
        );
    }
    let _ = fs::remove_dir_all(&tmp_dir);
    ok
}

enum StagedItem {
    Encoded(PathBuf, usize),
    Copy(MediaSlice, Box<crate::probe::NvencStreamSpec>),
}

/// Stream-copies already-normalized full-file NVENC `High@L4.1` chunks and re-encodes
/// only non-matching chunks in contiguous runs, verifying raw `avcC` SPS/PPS parity.
/// Returns `(ok, copied_count, encoded_count)`.
pub fn encode_and_concat_hybrid(
    slices: &[MediaSlice],
    out_mp4: &Path,
    opts: &EncodeOptions,
) -> (bool, usize, usize) {
    if opts.max_inputs_per_pass == 0 {
        return (false, 0, 0);
    }
    let valid: Vec<MediaSlice> = slices
        .iter()
        .filter(|sl| sl.duration_sec >= 0.25 && sl.src_mp4.is_file())
        .cloned()
        .collect();
    if valid.is_empty() {
        return (false, 0, 0);
    }

    let audio_rate = probe_audio_sample_rate(&valid[0].src_mp4, 48_000);
    let specs: Vec<_> = valid
        .iter()
        .map(|sl| probe_nvenc_stream_spec_cached(&sl.src_mp4))
        .collect();
    let target_dims = match specs
        .iter()
        .filter_map(|sp| sp.as_ref())
        .filter_map(|sp| Some((sp.width?, sp.height?)))
        .max_by_key(|&(w, h)| w * h)
    {
        Some(d) => d,
        None => return (false, 0, 0),
    };

    let is_cand: Vec<bool> = valid
        .iter()
        .zip(specs.iter())
        .map(|(sl, sp)| {
            let file_dur = probe_media_duration_cached(&sl.src_mp4, 0.0);
            let is_full_file = sl.start_sec <= 0.001
                && file_dur > 0.0
                && (sl.duration_sec - file_dur).abs() <= 0.15;
            is_full_file
                && is_nvenc_passthrough_candidate(&sl.src_mp4, sp.as_ref(), target_dims, audio_rate, 0.10)
        })
        .collect();

    if !is_cand.iter().any(|&c| c) {
        let ok = encode_and_concat_slices(&valid, out_mp4, opts);
        return (ok, 0, if ok { valid.len() } else { 0 });
    }

    let stem = out_mp4
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("hybrid");
    let tmp_dir = out_mp4
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!(".hybrid_{stem}_{}", std::process::id()));
    if fs::create_dir_all(&tmp_dir).is_err() {
        return (false, 0, 0);
    }

    let mut run_opts = opts.clone();
    run_opts.meta_path = None;

    let mut staged: Vec<StagedItem> = Vec::new();
    let mut pending_run: Vec<MediaSlice> = Vec::new();
    let mut run_num = 0usize;
    let mut first_encoded: Option<PathBuf> = None;

    let flush_pending = |pending_run: &mut Vec<MediaSlice>,
                         staged: &mut Vec<StagedItem>,
                         run_num: &mut usize,
                         first_encoded: &mut Option<PathBuf>|
     -> bool {
        while !pending_run.is_empty() {
            let take_n = opts.max_inputs_per_pass.min(pending_run.len());
            let grp: Vec<MediaSlice> = pending_run.drain(..take_n).collect();
            *run_num += 1;
            let sub_mp4 = tmp_dir.join(format!("run_{:03}.mp4", *run_num));
            if !encode_slice_group(&grp, &sub_mp4, audio_rate, &run_opts, Some(target_dims)) {
                return false;
            }
            if first_encoded.is_none() {
                *first_encoded = Some(sub_mp4.clone());
            }
            staged.push(StagedItem::Encoded(sub_mp4, grp.len()));
        }
        true
    };

    let result = (|| -> (bool, usize, usize) {
        for ((sl, sp), cand) in valid.iter().zip(specs).zip(is_cand) {
			if cand && let Some(spec) = sp {
				if !flush_pending(&mut pending_run, &mut staged, &mut run_num, &mut first_encoded) {
					return (false, 0, 0);
				}
				staged.push(StagedItem::Copy(sl.clone(), Box::new(spec)));
			} else {
				pending_run.push(sl.clone());
			}
		}
        if !flush_pending(&mut pending_run, &mut staged, &mut run_num, &mut first_encoded) {
            return (false, 0, 0);
        }

        let check_a_extra = !opts.sync_audio;
        let ref_spec = if let Some(ref enc_p) = first_encoded {
            probe_nvenc_stream_spec(enc_p)
        } else {
            let copy_specs: Vec<_> = staged
                .iter()
                .filter_map(|it| match it {
                    StagedItem::Copy(_, sp) => Some(sp.as_ref()),
                    StagedItem::Encoded(_, _) => None,
                })
                .collect();
            if !copy_specs.is_empty()
                && copy_specs[1..]
                    .iter()
                    .all(|sp| specs_avcc_compatible(Some(sp), Some(copy_specs[0]), check_a_extra))
            {
                Some(copy_specs[0].clone())
            } else {
                let ok = encode_and_concat_slices(&valid, out_mp4, opts);
                return (ok, 0, if ok { valid.len() } else { 0 });
            }
        };

        let mut final_parts: Vec<PathBuf> = Vec::new();
        let mut fix_buf: Vec<MediaSlice> = Vec::new();
        let mut fix_num = 0usize;
        let mut copied_chunks = 0usize;
        let mut encoded_chunks: usize = staged
            .iter()
            .map(|it| match it {
                StagedItem::Encoded(_, cnt) => *cnt,
                StagedItem::Copy(_, _) => 0,
            })
            .sum();

        let mut fix_opts = run_opts.clone();
        fix_opts.label = format!("{} Fix", opts.label);

        let flush_fixes = |fix_buf: &mut Vec<MediaSlice>,
                           final_parts: &mut Vec<PathBuf>,
                           fix_num: &mut usize,
                           encoded_chunks: &mut usize|
         -> bool {
            while !fix_buf.is_empty() {
                let take_n = opts.max_inputs_per_pass.min(fix_buf.len());
                let grp: Vec<MediaSlice> = fix_buf.drain(..take_n).collect();
                *fix_num += 1;
                let fix_mp4 = tmp_dir.join(format!("fix_{:03}.mp4", *fix_num));
                if !encode_slice_group(&grp, &fix_mp4, audio_rate, &fix_opts, Some(target_dims)) {
                    return false;
                }
                final_parts.push(fix_mp4);
                *encoded_chunks += grp.len();
            }
            true
        };

        for item in staged {
            match item {
                StagedItem::Encoded(path, _) => {
                    if !flush_fixes(&mut fix_buf, &mut final_parts, &mut fix_num, &mut encoded_chunks)
                    {
                        return (false, 0, 0);
                    }
                    final_parts.push(path);
                }
                StagedItem::Copy(sl, cand_spec) => {
                    if specs_avcc_compatible(Some(cand_spec.as_ref()), ref_spec.as_ref(), check_a_extra) {
                        if !flush_fixes(
                            &mut fix_buf,
                            &mut final_parts,
                            &mut fix_num,
                            &mut encoded_chunks,
                        ) {
                            return (false, 0, 0);
                        }
                        final_parts.push(sl.src_mp4);
                        copied_chunks += 1;
                    } else {
                        println!(
                            "[{}] Re-encoding {} (avcC/stream spec mismatch)",
                            opts.label,
                            sl.src_mp4
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("chunk")
                        );
                        fix_buf.push(sl);
                    }
                }
            }
        }
        if !flush_fixes(&mut fix_buf, &mut final_parts, &mut fix_num, &mut encoded_chunks) {
            return (false, 0, 0);
        }

        let stitch_label = format!("{} Stitch", opts.label);
        let ok = concat_files_copy(
            &final_parts,
            out_mp4,
            opts.meta_path.as_deref(),
            opts.sync_audio && final_parts.len() > 1,
            audio_rate,
            300,
            &stitch_label,
        );
        if ok {
            (true, copied_chunks, encoded_chunks)
        } else {
            (false, 0, 0)
        }
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    result
}

/// Burns `.srt` subtitles into `mp4_path` using Pascal-safe NVENC `High@L4.1` + audio copy.
pub fn burn_chunk(mp4_path: &Path, srt_path: &Path, out_mp4: &Path, cq: u32, preset: &str) -> Result<bool> {
    if let Some(parent) = out_mp4.parent() {
        fs::create_dir_all(parent)?;
    }
    let stem = out_mp4
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("burned");
    let tmp_mp4 = out_mp4.with_file_name(format!("{stem}.tmp.mp4"));

    let mut args = vec![
        "-y".into(),
        "-nostdin".into(),
        "-loglevel".into(),
        "error".into(),
        "-threads".into(),
        resolve_ffmpeg_threads(),
        "-filter_threads".into(),
        resolve_filter_threads(),
        "-i".into(),
        mp4_path.to_string_lossy().into_owned(),
    ];
    if srt_path.is_file() && fs::metadata(srt_path).is_ok_and(|m| m.len() > 0) {
        args.push("-vf".into());
        args.push(format!("subtitles='{}'", escape_ffmpeg_filter_path(srt_path)));
    }
    push_nvenc_video_args(&mut args, cq, preset);
    args.extend([
        "-c:a".into(),
        "copy".into(),
        "-movflags".into(),
        "+faststart".into(),
        tmp_mp4.to_string_lossy().into_owned(),
    ]);

    let (rc, err_msg) = run_managed_command(&resolve_ffmpeg_bin(), &args, 300, true, "Burn");
    if rc != 0 || !fs::metadata(&tmp_mp4).is_ok_and(|m| m.len() > 0) {
        let _ = fs::remove_file(&tmp_mp4);
        eprintln!(
            "[Burn Error] Failed burning {}: {err_msg}",
            mp4_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("chunk")
        );
        return Ok(false);
    }
    fs::rename(&tmp_mp4, out_mp4)?;
    Ok(true)
}