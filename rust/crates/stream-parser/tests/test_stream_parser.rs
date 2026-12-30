use std::sync::Arc;

use anyhow::Result;
use chrono::NaiveDate;
use serde_json::json;
use stream_parser::{
    LiveFlags, SilenceEvent, StreamUrlManager, UrlExtractor, build_ytdlp_dvr_cmd,
    normalize_pipeline_argv, parse_dvr_time_spec, parse_silence_line, select_dvr_formats_from_info,
};

struct FakeExtractor;

impl UrlExtractor for FakeExtractor {
    fn extract_urls(&self, _youtube_url: &str, _flags: &LiveFlags) -> Result<(String, String)> {
        Ok((
            "https://example.invalid/aud/expire/1893456000".to_string(),
            "https://example.invalid/vid/expire/1893456000".to_string(),
        ))
    }
}

#[test]
fn test_01_argv_normalization_and_dvr_time_parsing() {
    let args = vec![
        "--from-start-duration".to_string(),
        "-1h".to_string(),
        "--to-end-duration".to_string(),
        "-10m".to_string(),
    ];
    let norm = normalize_pipeline_argv(&args);
    assert_eq!(
        norm,
        vec!["--from-start-duration=-1h", "--to-end-duration=-10m"]
    );
    let ref_dt = NaiveDate::from_ymd_opt(2026, 12, 29)
        .unwrap()
        .and_hms_opt(18, 0, 0)
        .unwrap();
	let (neg_dt, neg_behind) = parse_dvr_time_spec(Some("-1h"), ref_dt, false);
    assert_eq!(neg_behind, Some(3600));
    assert_eq!(
        neg_dt.unwrap().format("%Y-%m-%d %H:%M:%S").to_string(),
        "2026-12-29 17:00:00"
    );
    let (dt, behind) = parse_dvr_time_spec(Some("30m"), ref_dt, false);
    assert_eq!(behind, Some(1800));
    assert_eq!(
        dt.unwrap().format("%Y-%m-%d %H:%M:%S").to_string(),
        "2026-12-29 17:30:00"
    );
}

#[test]
fn test_02_format_selection_silence_and_url_manager() {
    let info = json!({
        "formats": [
            {"format_id": "137", "vcodec": "avc1.640028", "acodec": "none", "protocol": "http_dash_segments_generator"},
            {"format_id": "140", "vcodec": "none", "acodec": "mp4a.40.2", "protocol": "http_dash_segments_generator"},
        ]
    });
    let plan = select_dvr_formats_from_info(&info).unwrap();
    assert!(plan.dual);
    assert_eq!(plan.vid_fmt.as_deref(), Some("137"));
    assert_eq!(plan.aud_fmt.as_deref(), Some("140"));

    assert_eq!(parse_silence_line("[silencedetect] silence_start: 12.4"), Some(SilenceEvent::Start));
    assert_eq!(
        parse_silence_line("[silencedetect] silence_end: 25.0 | silence_duration: 12.6"),
        Some(SilenceEvent::End { duration_sec: 12.6 })
    );

    let flags = LiveFlags::default();
    let mgr = StreamUrlManager::new("https://youtube.invalid/watch?v=1", 20, 600.0, Arc::new(FakeExtractor));
    let (a, v) = mgr.get_urls(false, &flags).unwrap();
    assert!(a.contains("expire/1893456000"));
    assert!(v.contains("expire/1893456000"));

    let cmd = build_ytdlp_dvr_cmd("137+140", Some("29/12/2026 17:00:00"), None, "https://youtube.invalid/watch?v=1", &flags);
    assert!(cmd.iter().any(|s| s == "--from-start-duration=29/12/2026 17:00:00"));
}