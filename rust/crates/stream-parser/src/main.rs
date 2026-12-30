use std::env;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use chrono::Local;
use clap::Parser;
use media_core::RuntimeDirs;
use stream_parser::capture::{CaptureOptions, run_capture};
use stream_parser::{
    LiveFlags, StreamUrlManager, UrlExtractor, build_ytdlp_dvr_cmd, format_ytdlp_dvr_dt,
    normalize_pipeline_argv, parse_dvr_time_spec,
};

struct YtDlpExtractor;

impl UrlExtractor for YtDlpExtractor {
    fn extract_urls(&self, youtube_url: &str, flags: &LiveFlags) -> Result<(String, String)> {
        let formats = [
            "270+234",
            "232+234",
            "bestvideo[ext=mp4]/bestvideo+bestaudio[ext=m4a]/bestaudio",
            "best[protocol^=m3u8]/best",
        ];
        let mut last_err = None;
        for fmt in formats {
            let mut cmd = Command::new("yt-dlp");
            if let Some(ref c) = flags.cookies {
                cmd.args(["--cookies", &c.to_string_lossy()]);
            } else if let Some(ref b) = flags.cookies_from_browser {
                cmd.args(["--cookies-from-browser", b]);
            }
            cmd.args(["--no-live-from-start", "-f", fmt, "-g", youtube_url])
                .stdin(Stdio::null());
            match cmd.output() {
                Ok(out) if out.status.success() => {
                    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
                        .lines()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .collect();
                    if lines.len() >= 2 {
                        return Ok((lines[1].clone(), lines[0].clone()));
                    }
                    if lines.len() == 1 {
                        return Ok((lines[0].clone(), lines[0].clone()));
                    }
                    last_err = Some(anyhow::anyhow!("no stream URLs returned for {fmt}"));
                }
                Ok(out) => {
                    last_err = Some(anyhow::anyhow!(
                        "{fmt}: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ));
                }
                Err(e) => last_err = Some(e.into()),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("yt-dlp extraction failed")))
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "stream-parser",
    about = "YouTube live-edge & DVR capture CLI feeding into trimmer.exe."
)]
struct Cli {
    #[arg(long)]
    url: Option<String>,

    #[arg(long = "live-from-start")]
    live_from_start: bool,

    #[arg(long = "no-live-from-start")]
    no_live_from_start: bool,

    #[arg(long = "from-start-duration")]
    from_start_duration: Option<String>,

    #[arg(long = "to-end-duration")]
    to_end_duration: Option<String>,

    #[arg(long = "backlog-only")]
    backlog_only: bool,

    #[arg(long)]
    cookies: Option<PathBuf>,

    #[arg(long = "cookies-from-browser")]
    cookies_from_browser: Option<String>,

    #[arg(long = "exec-dvr")]
    exec_dvr: bool,

    #[arg(long)]
    once: bool,

    #[arg(long = "max-segments")]
    max_segments: Option<usize>,

    #[arg(long = "trimmer-exe")]
    trimmer_exe: Option<PathBuf>,

    #[arg(long = "dry-run")]
    dry_run: bool,

    // Pass-through flags forwarded to trimmer.exe
    #[arg(long = "no-mute")]
    no_mute: bool,
    #[arg(long)]
    burn: bool,
    #[arg(long)]
    merge: Option<usize>,
    #[arg(long = "flush-merge")]
    flush_merge: bool,
    #[arg(long = "allow-mixed-res")]
    allow_mixed_res: bool,
    #[arg(long = "beam-size")]
    beam_size: Option<usize>,
    #[arg(long = "cut-actor")]
    cut_actors: Vec<String>,
    #[arg(long = "keep-actor")]
    keep_actors: Vec<String>,
    #[arg(long = "keep-actor-gap")]
    keep_actor_gap: Option<f64>,
    #[arg(long = "keep-actor-solo")]
    keep_actor_solo: bool,
    #[arg(long = "identify-speakers")]
    identify_speakers: bool,
    #[arg(long = "voiceprints-dir")]
    voiceprints_dir: Option<PathBuf>,
    #[arg(long = "speaker-min-sim")]
    speaker_min_sim: Option<f64>,
    #[arg(long = "speaker-margin")]
    speaker_margin: Option<f64>,
    #[arg(long = "speaker-merge-gap")]
    speaker_merge_gap: Option<f64>,
    #[arg(long = "wespeaker-onnx")]
    wespeaker_onnx: Option<PathBuf>,
    #[arg(long = "cut-overlap")]
    cut_overlap: bool,
    #[arg(long = "overlap-min-sec")]
    overlap_min_sec: Option<f64>,
    #[arg(long = "overlap-gap")]
    overlap_gap: Option<f64>,
    #[arg(long = "overlap-threshold")]
    overlap_threshold: Option<f64>,
    #[arg(long = "overlap-min-solo")]
    overlap_min_solo: Option<f64>,
    #[arg(long = "overlap-max-chunk-ratio")]
    overlap_max_chunk_ratio: Option<f64>,
    #[arg(long = "backlog-dir")]
    backlog_dir: Option<PathBuf>,
    #[arg(long = "backlog-wait-process")]
    backlog_wait_process: bool,
}

fn collect_trimmer_args(cli: &Cli) -> Vec<String> {
    let mut args = Vec::new();
    if cli.no_mute {
        args.push("--no-mute".into());
    }
    if cli.burn {
        args.push("--burn".into());
    }
    if let Some(m) = cli.merge {
        args.extend(["--merge".into(), m.to_string()]);
    }
    if cli.flush_merge {
        args.push("--flush-merge".into());
    }
    if cli.allow_mixed_res {
        args.push("--allow-mixed-res".into());
    }
    if let Some(b) = cli.beam_size {
        args.extend(["--beam-size".into(), b.to_string()]);
    }
    for a in &cli.cut_actors {
        args.extend(["--cut-actor".into(), a.clone()]);
    }
    for a in &cli.keep_actors {
        args.extend(["--keep-actor".into(), a.clone()]);
    }
    if let Some(g) = cli.keep_actor_gap {
        args.extend(["--keep-actor-gap".into(), g.to_string()]);
    }
    if cli.keep_actor_solo {
        args.push("--keep-actor-solo".into());
    }
    if cli.identify_speakers {
        args.push("--identify-speakers".into());
    }
    if let Some(ref vp) = cli.voiceprints_dir {
        args.extend(["--voiceprints-dir".into(), vp.to_string_lossy().into_owned()]);
    }
    if let Some(v) = cli.speaker_min_sim {
        args.extend(["--speaker-min-sim".into(), v.to_string()]);
    }
    if let Some(v) = cli.speaker_margin {
        args.extend(["--speaker-margin".into(), v.to_string()]);
    }
    if let Some(v) = cli.speaker_merge_gap {
        args.extend(["--speaker-merge-gap".into(), v.to_string()]);
    }
    if let Some(ref onnx) = cli.wespeaker_onnx {
        args.extend(["--wespeaker-onnx".into(), onnx.to_string_lossy().into_owned()]);
    }
    if cli.cut_overlap {
        args.push("--cut-overlap".into());
    }
    if let Some(v) = cli.overlap_min_sec {
        args.extend(["--overlap-min-sec".into(), v.to_string()]);
    }
    if let Some(v) = cli.overlap_gap {
        args.extend(["--overlap-gap".into(), v.to_string()]);
    }
    if let Some(v) = cli.overlap_threshold {
        args.extend(["--overlap-threshold".into(), v.to_string()]);
    }
    if let Some(v) = cli.overlap_min_solo {
        args.extend(["--overlap-min-solo".into(), v.to_string()]);
    }
    if let Some(v) = cli.overlap_max_chunk_ratio {
        args.extend(["--overlap-max-chunk-ratio".into(), v.to_string()]);
    }
    if let Some(ref bd) = cli.backlog_dir {
        args.extend(["--backlog-dir".into(), bd.to_string_lossy().into_owned()]);
    }
    if cli.backlog_wait_process {
        args.push("--backlog-wait-process".into());
    }
    args
}

fn resolve_trimmer_exe(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if let Ok(cur) = env::current_exe()
        && let Some(dir) = cur.parent()
    {
        let sibling = dir.join(if cfg!(windows) {
            "trimmer.exe"
        } else {
            "trimmer"
        });
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    let cwd_cand = PathBuf::from(if cfg!(windows) {
        "trimmer.exe"
    } else {
        "trimmer"
    });
    cwd_cand.is_file().then_some(cwd_cand)
}

fn main() -> Result<()> {
    let raw_argv: Vec<String> = env::args().collect();
    let normalized = normalize_pipeline_argv(&raw_argv);
    let cli = Cli::parse_from(normalized);

    let dirs = RuntimeDirs::default_from_env();
    dirs.ensure_dirs()?;

    let url = cli
        .url
        .clone()
        .or_else(|| env::var("BBAU_STREAM_URL").ok())
        .unwrap_or_default()
        .trim()
        .to_string();
    if !cli.backlog_only && url.is_empty() {
        bail!("Error: pass --url <YOUTUBE_LIVE_URL> (or set BBAU_STREAM_URL), or use trimmer.exe.");
    }

    let live_from_start = !cli.no_live_from_start
        && (cli.live_from_start
            || cli.from_start_duration.is_some()
            || cli.to_end_duration.is_some());

    let flags = LiveFlags {
        url: url.clone(),
        live_from_start,
        from_start_duration: cli.from_start_duration.clone(),
        to_end_duration: cli.to_end_duration.clone(),
        explicit_no_live_from_start: cli.no_live_from_start,
        backlog_only: cli.backlog_only,
        cookies: cli.cookies.clone(),
        cookies_from_browser: cli.cookies_from_browser.clone(),
    };

    let now = Local::now().naive_local();
    let (start_dt, behind_sec) =
        parse_dvr_time_spec(flags.from_start_duration.as_deref(), now, false);
    let (end_dt, _) = parse_dvr_time_spec(flags.to_end_duration.as_deref(), now, true);
    let trimmer_exe = resolve_trimmer_exe(cli.trimmer_exe.clone());
    let trimmer_args = collect_trimmer_args(&cli);

    let capture_opts = CaptureOptions {
        live_from_start,
        from_start_duration: flags.from_start_duration.clone(),
        to_end_duration: flags.to_end_duration.clone(),
        once: cli.once,
        max_segments: cli.max_segments,
        trimmer_exe,
        trimmer_args,
    };

    let mgr = StreamUrlManager::new(&url, 20, 600.0, Arc::new(YtDlpExtractor));

    if cli.backlog_only {
        if let Some(ref exe) = capture_opts.trimmer_exe {
            let mut cmd = Command::new(exe);
            cmd.arg("--backlog-dir").arg(&dirs.chunk_dir);
            cmd.args(&capture_opts.trimmer_args);
            let status = cmd.status()?;
            if !status.success() {
                bail!("trimmer.exe exited with status {status}");
            }
            return Ok(());
        }
        bail!("--backlog-only requires trimmer.exe alongside stream-parser.exe or via --trimmer-exe.");
    }

    if live_from_start {
        let cmd = build_ytdlp_dvr_cmd(
            "137/136/bv*[ext=mp4]/bv*+140/ba[ext=m4a]/ba",
            start_dt.map(format_ytdlp_dvr_dt).as_deref(),
            end_dt.map(format_ytdlp_dvr_dt).as_deref(),
            &url,
            &flags,
        );
        eprintln!("[StreamParser DVR] start={start_dt:?} (behind={behind_sec:?}s) end={end_dt:?}");
        eprintln!("[StreamParser DVR] Command: {}", cmd.join(" "));
        if cli.dry_run {
            return Ok(());
        }
        if !cli.exec_dvr && capture_opts.trimmer_exe.is_none() {
            bail!(
                "Pass --exec-dvr to run DVR capture (or place trimmer.exe beside stream-parser.exe for handoff)."
            );
        }
        return run_capture(&dirs, &flags, &mgr, &capture_opts);
    }

    if cli.dry_run {
        eprintln!(
            "[StreamParser Live] url={url} segments_dir={}",
            dirs.chunk_dir.display()
        );
        return Ok(());
    }
    let (aud, vid) = mgr
        .get_urls(false, &flags)
        .context("failed to acquire live stream URLs")?;
    println!("[StreamParser Live] video={vid}\n[StreamParser Live] audio={aud}");
    Ok(())
}