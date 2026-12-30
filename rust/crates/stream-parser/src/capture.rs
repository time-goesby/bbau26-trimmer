use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration as StdDuration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use chrono::{Duration, Local, NaiveDateTime};
use media_core::probe::{probe_media_duration_cached, probe_stream_signature_cached};
use media_core::{RuntimeDirs, resolve_ffmpeg_ingest_bin};

use crate::{
    LiveFlags, StreamUrlManager, build_ytdlp_dvr_cmd, dvr_earliest_hours_re, dvr_stage_dir,
    dvr_start_behind_re, format_ytdlp_dvr_dt, parse_dvr_time_spec,
};

#[derive(Debug, Clone)]
pub struct CaptureOptions {
    pub live_from_start: bool,
    pub from_start_duration: Option<String>,
    pub to_end_duration: Option<String>,
    pub once: bool,
    pub max_segments: Option<usize>,
    pub trimmer_exe: Option<PathBuf>,
    pub trimmer_args: Vec<String>,
}

struct ChildGuard {
    child: Child,
}

impl ChildGuard {
    fn spawn(name: &'static str, mut cmd: Command) -> Result<Self> {
        let child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn {name}"))?;
        Ok(Self { child })
    }

    fn try_wait(&mut self) -> Result<Option<i32>> {
        if let Some(st) = self.child.try_wait()? {
            return Ok(Some(st.code().unwrap_or(-1)));
        }
        Ok(None)
    }

    fn wait_or_kill(&mut self, timeout: StdDuration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            thread::sleep(StdDuration::from_millis(100));
        }
        self.stop();
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Bridges a `yt-dlp -o -` stdout pipe over a localhost TCP loopback socket so
/// FFmpeg `stage1` can ingest separate video and audio streams concurrently.
struct TcpPipeRelay {
    tcp_url: String,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<u64>>,
}

impl TcpPipeRelay {
    fn start(name: &'static str, mut src: ChildStdout) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .with_context(|| format!("failed to bind TCP relay for {name}"))?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let tcp_url = format!("tcp://127.0.0.1:{port}");
        let stop = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let conn_t = connected.clone();

        let handle = thread::spawn(move || {
            let mut total_bytes = 0u64;
            let mut conn = None;
            while !stop_t.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        conn_t.store(true, Ordering::SeqCst);
                        conn = Some(stream);
                        break;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(StdDuration::from_millis(50));
                    }
                    Err(e) => {
                        eprintln!("[Relay {name}] accept error: {e}");
                        break;
                    }
                }
            }

            let Some(mut stream) = conn else {
                return 0;
            };
            let mut buf = [0u8; 65536];
            while !stop_t.load(Ordering::Relaxed) {
                match src.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if stream.write_all(&buf[..n]).is_err() {
                            break;
                        }
                        total_bytes += n as u64;
                    }
                    Err(_) => break,
                }
            }
            let _ = stream.shutdown(Shutdown::Both);
            total_bytes
        });

        Ok(Self {
            tcp_url,
            stop,
            connected,
            handle: Some(handle),
        })
    }

    fn finish(&mut self, abort: bool) -> u64 {
        if abort || !self.connected.load(Ordering::Relaxed) {
            self.stop.store(true, Ordering::SeqCst);
        }
        self.handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or(0)
    }
}

impl Drop for TcpPipeRelay {
    fn drop(&mut self) {
        self.finish(true);
    }
}

fn install_ctrlc_handler(signal_flag: Arc<AtomicBool>) {
    static INSTALLED: std::sync::OnceLock<Arc<AtomicBool>> = std::sync::OnceLock::new();
    let shared = INSTALLED.get_or_init(|| {
        let flag = Arc::new(AtomicBool::new(false));
        let handler_flag = flag.clone();
        let _ = ctrlc::set_handler(move || {
            if handler_flag.swap(true, Ordering::SeqCst) {
                std::process::exit(130);
            }
            eprintln!("\n[Capture] Ctrl+C received; stopping recorders and flushing staged segments...");
        });
        flag
    });
    let stop_copy = signal_flag;
    let shared_copy = shared.clone();
    thread::spawn(move || {
        while !stop_copy.load(Ordering::Relaxed) {
            if shared_copy.load(Ordering::Relaxed) {
                stop_copy.store(true, Ordering::SeqCst);
                break;
            }
            thread::sleep(StdDuration::from_millis(100));
        }
    });
}

fn ffmpeg_supports_input_thread_queue_size(ffmpeg: &str) -> bool {
    let Ok(out) = Command::new(ffmpeg)
        .args([
            "-nostdin",
            "-loglevel",
            "error",
            "-thread_queue_size",
            "16",
            "-i",
            "pipe:0",
            "-f",
            "null",
            "-",
        ])
        .stdin(Stdio::null())
        .output()
    else {
        return false;
    };
    let err = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
    !err.contains("thread_queue_size")
}

fn spawn_stderr_logger(
    name: &'static str,
    child: &mut Child,
    stop: Arc<AtomicBool>,
) -> Option<thread::JoinHandle<()>> {
    let stderr = child.stderr.take()?;
    Some(thread::spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.lines().map_while(Result::ok) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if line.contains("Found duplicated MOOV Atom. Skipped it") {
                continue;
            }
            if let Some(caps) = dvr_start_behind_re().captures(&line) {
                eprintln!("[{name}] DVR behind live head: {}s", &caps[1]);
            } else if let Some(caps) = dvr_earliest_hours_re().captures(&line) {
                eprintln!("[{name}] Earliest DVR window: {}h ago", &caps[1]);
            } else if !line.contains("[download]") {
                eprintln!("[{name}] {line}");
            }
        }
    }))
}

fn clear_stage(stage_dir: &Path) -> Result<()> {
    fs::create_dir_all(stage_dir)?;
    for entry in fs::read_dir(stage_dir)?.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let _ = fs::remove_dir_all(&p);
        } else if let Some(n) = p.file_name().and_then(|s| s.to_str())
            && (n.starts_with("part_") || n.starts_with(".promote_") || n.starts_with("dvr_sync.json"))
        {
            let _ = fs::remove_file(&p);
        }
    }
    Ok(())
}

fn quarantine_or_drop(
    tmp: &Path,
    orig_name: &str,
    dirs: &RuntimeDirs,
    final_flush: bool,
    reason: &str,
) {
    if final_flush {
        let _ = fs::remove_file(tmp);
        eprintln!("[DVR Promote] Dropped incomplete final segment {orig_name}: {reason}");
        return;
    }
    let _ = fs::create_dir_all(&dirs.corrupt_dir);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let dest = dirs.corrupt_dir.join(format!("dvr_stage_{ts}_{orig_name}"));
    match fs::rename(tmp, &dest) {
        Ok(()) => {
            eprintln!("[DVR Promote] Quarantined {orig_name} -> {} ({reason})", dest.display());
        }
        Err(e) => {
            let _ = fs::remove_file(tmp);
            eprintln!("[DVR Promote] Dropped {orig_name} ({reason}; quarantine rename failed: {e})");
        }
    }
}

fn promote_staged_segments(
    stage_dir: &Path,
    dirs: &RuntimeDirs,
    cursor_dt: &mut NaiveDateTime,
    final_flush: bool,
    max_segments: Option<usize>,
    promoted_total: &mut usize,
) -> Result<usize> {
    let mut parts: Vec<PathBuf> = fs::read_dir(stage_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("part_") && n.ends_with(".mp4"))
        })
        .collect();
    parts.sort();
    if parts.is_empty() {
        return Ok(0);
    }

    let ready = if final_flush {
        &parts[..]
    } else {
        &parts[..parts.len().saturating_sub(1)]
    };

    let mut promoted = 0usize;
    for part in ready {
        if let Some(limit) = max_segments
            && *promoted_total >= limit
        {
            break;
        }
        let orig_name = part
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("part.mp4")
            .to_string();
        let Ok(meta) = fs::metadata(part) else {
            continue;
        };
        if meta.len() == 0 {
            let _ = fs::remove_file(part);
            eprintln!("[DVR Promote] Removed empty 0-byte segment {orig_name}");
            continue;
        }

        let tmp = stage_dir.join(format!(".promote_{orig_name}"));
        if let Err(e) = fs::rename(part, &tmp) {
            eprintln!("[DVR Promote] Skipping {orig_name} (rename busy: {e})");
            continue;
        }

        let Some(sig) = probe_stream_signature_cached(&tmp) else {
            quarantine_or_drop(&tmp, &orig_name, dirs, final_flush, "ffprobe signature failed");
            continue;
        };
        if sig.video.is_none() || sig.audio.is_none() {
            let reason = format!(
                "missing stream (video={}, audio={})",
                sig.video.is_some(),
                sig.audio.is_some()
            );
            quarantine_or_drop(&tmp, &orig_name, dirs, final_flush, &reason);
            continue;
        }

        let dur = probe_media_duration_cached(&tmp, 0.0);
        if dur <= 0.0 {
            quarantine_or_drop(
                &tmp,
                &orig_name,
                dirs,
                final_flush,
                &format!("non-positive duration ({dur:.2}s)"),
            );
            continue;
        }

        let mut candidate_dt = *cursor_dt;
        let dest_name = loop {
            let name = format!("chunk_{}.mp4", candidate_dt.format("%Y%m%d_%H%M%S"));
            let exists = [
                &dirs.chunk_dir,
                &dirs.trim_dir,
                &dirs.mute_dir,
                &dirs.ad_trim_dir,
                &dirs.actor_trim_dir,
            ]
            .iter()
            .any(|d| d.join(&name).exists());
            if !exists {
                break name;
            }
            candidate_dt += Duration::seconds(1);
        };

        let dest = dirs.chunk_dir.join(&dest_name);
        fs::rename(&tmp, &dest)?;
        let step_us = (dur * 1_000_000.0).round() as i64;
        *cursor_dt =
            (*cursor_dt + Duration::microseconds(step_us)).max(candidate_dt + Duration::seconds(1));
        *promoted_total += 1;
        promoted += 1;
        eprintln!("[DVR Promote] {orig_name} -> {} ({dur:.1}s)", dest.display());
    }

    Ok(promoted)
}

fn handoff_to_trimmer(dirs: &RuntimeDirs, opts: &CaptureOptions) -> Result<()> {
    let Some(ref exe) = opts.trimmer_exe else {
        return Ok(());
    };
    if !exe.is_file() {
        bail!("trimmer executable not found at {}", exe.display());
    }
    let mut cmd = Command::new(exe);
    cmd.arg("--backlog-dir").arg(&dirs.chunk_dir);
    for arg in &opts.trimmer_args {
        cmd.arg(arg);
    }
    eprintln!(
        "[Handoff] Running {} --backlog-dir {} ...",
        exe.display(),
        dirs.chunk_dir.display()
    );
    let status = cmd
        .status()
        .with_context(|| format!("failed to launch {}", exe.display()))?;
    if !status.success() {
        bail!("trimmer.exe exited with status {status}");
    }
    Ok(())
}

pub fn run_capture(
    dirs: &RuntimeDirs,
    flags: &LiveFlags,
    url_manager: &StreamUrlManager,
    opts: &CaptureOptions,
) -> Result<()> {
    dirs.ensure_dirs()?;
    let stop = Arc::new(AtomicBool::new(false));
    install_ctrlc_handler(stop.clone());
    let mut interrupted = false;
    let ffmpeg = resolve_ffmpeg_ingest_bin();

    if !opts.live_from_start {
        let (aud_url, vid_url) = url_manager.get_urls(false, flags)?;
        let out_pattern = dirs.chunk_dir.join("chunk_%Y%m%d_%H%M%S.mp4");
        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-nostdin", "-loglevel", "warning", "-copyts"]).args([
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
            "-i",
            &vid_url,
        ]);
        if aud_url != vid_url {
            cmd.args([
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "5",
                "-i",
                &aud_url,
            ])
            .args(["-map", "0:v:0", "-map", "1:a:0"]);
        } else {
            cmd.args(["-map", "0:v:0", "-map", "0:a:0"]);
        }
        cmd.args([
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-avoid_negative_ts",
            "make_zero",
            "-f",
            "segment",
            "-segment_time",
            "60",
            "-segment_format",
            "mp4",
            "-segment_format_options",
            "movflags=+faststart",
            "-reset_timestamps",
            "1",
            "-strftime",
            "1",
            "-strftime_mkdir",
            "1",
        ])
        .arg(&out_pattern)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        let mut guard = ChildGuard::spawn("ffmpeg-live", cmd)?;
        let log_t = spawn_stderr_logger("ffmpeg-live", &mut guard.child, stop.clone());
        let start = Instant::now();
        loop {
            if stop.load(Ordering::Relaxed) {
                interrupted = true;
                guard.stop();
                break;
            }
            if let Some(code) = guard.try_wait()? {
                eprintln!("[Live] ffmpeg exited with code {code}");
                break;
            }
            if opts.once && start.elapsed() >= StdDuration::from_secs(65) {
                guard.stop();
                break;
            }
            thread::sleep(StdDuration::from_millis(500));
        }
        stop.store(true, Ordering::Relaxed);
        if let Some(t) = log_t {
            let _ = t.join();
        }
        if interrupted {
            eprintln!("[Handoff] Skipping trimmer.exe handoff after Ctrl+C.");
            return Ok(());
        }
        handoff_to_trimmer(dirs, opts)?;
        return Ok(());
    }

    let stage_dir = dvr_stage_dir(dirs);
    clear_stage(&stage_dir)?;
    let stage_pattern = stage_dir.join("part_%06d.mp4");

    let launch_dt = Local::now().naive_local();
    let (start_dt, _) = parse_dvr_time_spec(opts.from_start_duration.as_deref(), launch_dt, false);
    let (end_dt, _) = parse_dvr_time_spec(opts.to_end_duration.as_deref(), launch_dt, true);
    let mut cursor_dt = start_dt.unwrap_or(launch_dt);

    let from_arg = start_dt.map(format_ytdlp_dvr_dt);
    let to_arg = end_dt.map(format_ytdlp_dvr_dt);

    let vid_cmd_vec = build_ytdlp_dvr_cmd(
        "137/136/bv*[ext=mp4]/bv*",
        from_arg.as_deref(),
        to_arg.as_deref(),
        &flags.url,
        flags,
    );
    let aud_cmd_vec = build_ytdlp_dvr_cmd(
        "140/ba[ext=m4a]/ba",
        from_arg.as_deref(),
        to_arg.as_deref(),
        &flags.url,
        flags,
    );

    let sync_file = stage_dir.join("dvr_sync.json");
    let vid_tmp = stage_dir.join("_yt_vid");
    let aud_tmp = stage_dir.join("_yt_aud");
    fs::create_dir_all(&vid_tmp)?;
    fs::create_dir_all(&aud_tmp)?;

    let mut vid_cmd = Command::new(&vid_cmd_vec[0]);
    vid_cmd
        .args(&vid_cmd_vec[1..])
        .current_dir(&vid_tmp)
        .env("YTDLP_DVR_SYNC_FILE", &sync_file)
        .env("YTDLP_DVR_SYNC_ROLE", "leader")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut vid_guard = ChildGuard::spawn("yt-dlp-vid", vid_cmd)?;
    let vid_log = spawn_stderr_logger("yt-dlp-vid", &mut vid_guard.child, stop.clone());

    for _ in 0..30 {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        thread::sleep(StdDuration::from_millis(100));
    }

    let mut aud_cmd = Command::new(&aud_cmd_vec[0]);
    aud_cmd
        .args(&aud_cmd_vec[1..])
        .current_dir(&aud_tmp)
        .env("YTDLP_DVR_SYNC_FILE", &sync_file)
        .env("YTDLP_DVR_SYNC_ROLE", "follower")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut aud_guard = ChildGuard::spawn("yt-dlp-aud", aud_cmd)?;
    let aud_log = spawn_stderr_logger("yt-dlp-aud", &mut aud_guard.child, stop.clone());

    let vid_stdout = vid_guard.child.stdout.take().context("missing vid stdout")?;
    let aud_stdout = aud_guard.child.stdout.take().context("missing aud stdout")?;

    let mut vid_relay = TcpPipeRelay::start("vid", vid_stdout)?;
    let mut aud_relay = TcpPipeRelay::start("aud", aud_stdout)?;

    let use_tqs = ffmpeg_supports_input_thread_queue_size(&ffmpeg);
    let mut stage1 = Command::new(&ffmpeg);
    stage1.args([
        "-nostdin",
        "-loglevel",
        "warning",
        "-copyts",
        "-fflags",
        "+discardcorrupt",
    ]);
    if use_tqs {
        stage1.args(["-thread_queue_size", "4096"]);
    }
    stage1
        .args([
            "-probesize",
            "5000000",
            "-analyzeduration",
            "5000000",
            "-i",
            &vid_relay.tcp_url,
            "-fflags",
            "+discardcorrupt",
        ]);
    if use_tqs {
        stage1.args(["-thread_queue_size", "4096"]);
    }
    stage1
        .args([
            "-probesize",
            "5000000",
            "-analyzeduration",
            "5000000",
            "-i",
            &aud_relay.tcp_url,
            "-map",
            "0:v:0?",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-max_interleave_delta",
            "10000000",
            "-f",
            "matroska",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut s1_guard = ChildGuard::spawn("ffmpeg-stage1", stage1)?;
    let s1_log = spawn_stderr_logger("ffmpeg-stage1", &mut s1_guard.child, stop.clone());
    let s1_stdout = s1_guard.child.stdout.take().context("missing stage1 stdout")?;

    let mut stage2 = Command::new(&ffmpeg);
    stage2
        .args([
            "-loglevel",
            "warning",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0?",
            "-map",
            "0:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-af",
            "aresample=async=1000:first_pts=0",
            "-avoid_negative_ts",
            "make_zero",
            "-f",
            "segment",
            "-segment_time",
            "60",
            "-segment_format",
            "mp4",
            "-segment_format_options",
            "movflags=+faststart",
            "-reset_timestamps",
            "1",
        ])
        .arg(&stage_pattern)
        .stdin(Stdio::from(s1_stdout))
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut s2_guard = ChildGuard::spawn("ffmpeg-stage2", stage2)?;
    let s2_log = spawn_stderr_logger("ffmpeg-stage2", &mut s2_guard.child, stop.clone());

    let mut promoted_total = 0usize;
    loop {
        if stop.load(Ordering::Relaxed) {
            interrupted = true;
            eprintln!("[DVR] Stopping yt-dlp/ffmpeg pipes for final flush...");
            break;
        }
        promote_staged_segments(
            &stage_dir,
            dirs,
            &mut cursor_dt,
            false,
            opts.max_segments,
            &mut promoted_total,
        )?;
        if let Some(limit) = opts.max_segments
            && promoted_total >= limit
        {
            eprintln!("[DVR] Reached --max-segments={limit}; stopping capture.");
            break;
        }
        if s1_guard.try_wait()?.is_some() || s2_guard.try_wait()?.is_some() {
            eprintln!("[DVR] FFmpeg pipeline exited; running final flush...");
            break;
        }
        if let Some(code) = vid_guard.try_wait()?
            && code != 0
        {
            eprintln!("[DVR] yt-dlp-vid exited with code {code}; stopping capture...");
            break;
        }
        if let Some(code) = aud_guard.try_wait()?
            && code != 0
        {
            eprintln!("[DVR] yt-dlp-aud exited with code {code}; stopping capture...");
            break;
        }
        thread::sleep(StdDuration::from_secs(1));
    }

    // Stop upstream yt-dlp first so TCP relays send clean EOF -> stage1 -> stage2 flushes moov
    vid_guard.stop();
    aud_guard.stop();
    let vid_bytes = vid_relay.finish(false);
    let aud_bytes = aud_relay.finish(false);
    s1_guard.wait_or_kill(StdDuration::from_secs(5));
    s2_guard.wait_or_kill(StdDuration::from_secs(8));
    eprintln!("[DVR] Relayed vid={vid_bytes} bytes, aud={aud_bytes} bytes.");

    let flushed = promote_staged_segments(
        &stage_dir,
        dirs,
        &mut cursor_dt,
        true,
        opts.max_segments,
        &mut promoted_total,
    )?;
    if flushed > 0 {
        eprintln!("[DVR Flush] Promoted {flushed} remaining staged segment(s) on exit.");
    }

    stop.store(true, Ordering::Relaxed);
    for h in [vid_log, aud_log, s1_log, s2_log].into_iter().flatten() {
        let _ = h.join();
    }
    let _ = fs::remove_dir_all(&vid_tmp);
    let _ = fs::remove_dir_all(&aud_tmp);

    if interrupted {
        eprintln!("[Handoff] Skipping trimmer.exe handoff after Ctrl+C.");
        return Ok(());
    }
    handoff_to_trimmer(dirs, opts)?;
    Ok(())
}