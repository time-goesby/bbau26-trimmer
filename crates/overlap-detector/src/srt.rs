use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

use crate::Span;

#[derive(Debug, Clone, PartialEq)]
pub struct SrtCue {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

impl SrtCue {
    pub fn as_span(&self) -> Span {
        Span::new(self.start, self.end)
    }
}

fn parse_timestamp(raw: &str) -> Option<f64> {
    let cleaned = raw.trim().replace(',', ".");
    let mut parts = cleaned.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let s: f64 = parts.next()?.parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + s)
}

pub fn parse_srt_str(content: &str) -> Vec<SrtCue> {
    let normalized = content
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n");
    let mut cues = Vec::new();

    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();

        let Some(ts_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((lhs, rhs)) = lines[ts_idx].split_once("-->") else {
            continue;
        };
        // Strip optional trailing SRT positioning tags after the end timestamp.
        let rhs_ts = rhs.split_whitespace().next().unwrap_or(rhs);

        if let (Some(start), Some(end)) = (parse_timestamp(lhs), parse_timestamp(rhs_ts))
            && end > start {
                let text = lines[ts_idx + 1..].join(" ");
                cues.push(SrtCue { start, end, text });
            }
    }

    cues
}

pub fn parse_srt_file(path: &Path) -> Result<Vec<SrtCue>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read SRT file {}", path.display()))?;
    Ok(parse_srt_str(&raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_crlf_srt_blocks() {
        let sample = "1\r\n00:00:01,500 --> 00:00:04,250\r\nHello world\r\nline two\r\n\r\n2\r\n00:01:00,000 --> 00:01:02,000\r\nSecond cue\r\n";
        let cues = parse_srt_str(sample);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start, 1.5);
        assert_eq!(cues[0].end, 4.25);
        assert_eq!(cues[0].text, "Hello world line two");
        assert_eq!(cues[1].start, 60.0);
    }
}