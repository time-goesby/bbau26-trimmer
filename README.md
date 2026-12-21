# BBAU 26 Live Stream Trimmer & Speaker Filter

Automated Python/FFmpeg pipeline for Big Brother Australia (2026) live stream catchup recordings. Automatically cuts production mutes, ad breaks, and filler cameras, generates speaker-labeled `.srt` subtitles, and optionally cuts out or isolates specific housemates before merging into clean 60-minute episodes.

## Features

* **Mute, ad & filler-cam removal (`--no-mute`):** Strips live production mutes, ad breaks, and filler cameras (`filler_cams/`) out of the video and remaps subtitle timestamps to stay in sync.
* **GPU transcription:** Uses `faster-whisper` (`large-v3-turbo`) to generate full timestamped `.srt` subtitles.
* **15-housemate speaker ID:** Ships with pre-built WeSpeaker voiceprints (`voice/`) for the BBAU 26 cast, audited to 100% Leave-One-Out accuracy across 91 solo exemplars.
* **Housemate filter (`--cut-actor` / `--keep-actor`):** Remove specific housemates or create a highlight reel of only selected housemates with synced `.srt` subtitles.
* **Overlapping-speech removal (`--cut-overlap`):** Cuts crosstalk where 2+ people speak over each other using CPU ONNX `pyannote/segmentation-3.0`, with a chunk-level chaos ceiling, 4-second minimum solo-island filter, and cue-boundary snapping.
* **Fast 60-minute merging:** Merges cleaned 1-minute chunks into 60-minute `.mp4` + `.srt` batches using NVIDIA NVENC (`h264_nvenc`).
* **Optional live capture (`stream_parser.py`):** Side script for capturing directly from a YouTube live stream via `yt-dlp`.

> **Note on included data:** `voice/` contains **numerical 256-dim speaker embeddings only** — no broadcast audio (`.wav`/`.mp4`) and no transcript text are included in this repository. `filler_cams/` contains numerical feature arrays only.

## Requirements

* **Python 3.11** (recommended for WeSpeaker + PyTorch compatibility)
* **FFmpeg & FFprobe** installed and on your system `PATH` (or override via `FFMPEG_BIN`, `FFMPEG_INGEST_BIN`, `FFPROBE_BIN`)
* **NVIDIA GPU with CUDA** (for Faster-Whisper GPU transcription and NVENC encoding; WeSpeaker runs on CPU by default)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/time-goesby/bbau26-trimmer.git
   cd bbau26-trimmer
   ```

2. Create and activate a Python 3.11 virtual environment:
   ```bash
   py -3.11 -m venv venv
   venv\Scripts\activate
   ```

3. Install PyTorch (CUDA 12.1 example — see https://pytorch.org/get-started/locally/ for other CUDA versions):
   ```bash
   pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
   ```

4. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Verify the included voiceprints load cleanly:
   ```bash
   python speakers_cli.py list
   ```

## Usage (`trimmer.py`)

### 1. Clean catchup recordings (cut mutes, ads & filler cams + speaker-labeled subtitles)
```bash
python trimmer.py "D:\path\to\catchup_folder" --no-mute --identify-speakers --merge 60 --flush-merge
```

### 2. Clean catchup recordings AND cut specific housemates
```bash
python trimmer.py "D:\path\to\catchup_folder" --no-mute --cut-actor "Housemate1,Housemate2" --speaker-min-sim 0.45 --speaker-margin 0.04 --merge 60 --flush-merge
```

### 3. Keep only specific housemates (highlight reel mode)
```bash
python trimmer.py "D:\path\to\catchup_folder" --no-mute --keep-actor "Housemate1" --speaker-min-sim 0.45 --speaker-margin 0.04 --merge 60 --flush-merge
```

### 4. Keep live muted housemates (still cuts fishcam, laundry cam & ads)
Omit `--no-mute` to preserve live muted housemate footage (tagged `[PRODUCTION MUTE]` in `.srt`) while still removing filler cameras and ad breaks:
```bash
python trimmer.py "D:\path\to\catchup_folder" --identify-speakers --merge 60 --flush-merge
```

*(Output merged episodes are saved to `bb/`, with synced `.srt` files alongside them.)*

## Optional Live Stream Capture (`stream_parser.py`)
Live-edge capture works with stock `yt-dlp`. To use DVR range capture (`--live-from-start` with `--from-start-duration` / `--to-end-duration`, 7-day DVR probing, and dual-pipe video/audio sync), apply `patches/yt-dlp-dvr.patch` (diffed against `yt-dlp==2026.11.23`) to your virtual environment's `yt-dlp` package:

```bash
pip install yt-dlp==2026.11.23
python -c "import pathlib, subprocess, yt_dlp; sp = pathlib.Path(yt_dlp.__file__).resolve().parent.parent; subprocess.run(['git', 'apply', '--ignore-whitespace', str(pathlib.Path('patches/yt-dlp-dvr.patch').resolve())], cwd=sp, check=True)"
```

To capture directly from a YouTube live stream instead of local files: 

```bash
python stream_parser.py --url "https://www.youtube.com/watch?v=STREAM_ID" --no-mute --identify-speakers --merge 60
```

## Managing Voiceprints (`speakers_cli.py`)

Pre-enrolled BBAU 26 cast profiles included in `voice/`:
`Anita`, `Austin`, `Big Brother`, `Charity`, `Ebony`, `Harmon`, `Heath`, `Kyrah`, `Marshy`, `Matthew`, `Matty`, `Pam`, `Pheobe`, `Ryan`, `Tahlia`.

* **List enrolled speakers:** `python speakers_cli.py list`
* **Enroll a new clean solo clip:** `python speakers_cli.py enroll "clip.mp4" "HousemateName" 12.50 18.20`
* **Remove a sample:** `python speakers_cli.py remove-sample "HousemateName"`
* **Auto-discover clean enrollment candidates** from processed `segments/`:
  ```bash
  python find_samples.py --targets "Housemate1,Housemate2" --write-bat topup.bat
  ```

## Key CLI Options (`trimmer.py`)

| Flag | Description |
|---|---|
| `input_path` / `--backlog-dir` | Folder of recorded catchup files (or a single `.mp4`/`.mkv`/`.ts` file). |
| `--no-mute` | Cut production mutes, ad breaks, and filler cameras out of the video and remap subtitles (omit to keep live muted housemates tagged `[PRODUCTION MUTE]` while still cutting filler cameras and ads). |
| `--identify-speakers` | Enable WeSpeaker speaker labeling on transcribed `.srt` cues (auto-enabled with `--cut-actor` or `--keep-actor`). |
| `--cut-actor "A,B"` | Comma-separated housemate names to cut from output video and `.srt`. |
| `--keep-actor "A,B"` | Comma-separated housemate names to keep (cuts everyone else). |
| `--speaker-min-sim FLOAT` | Minimum cosine similarity to assign a speaker (recommended: `0.45`). |
| `--speaker-margin FLOAT` | Minimum gap over the runner-up speaker (recommended: `0.04`). |
| `--voiceprints-dir PATH` | Path to voiceprints directory (auto-detects `./voice` by default). |
| `--merge N` | Merge cleaned 1-minute chunks into `N`-minute output batches in `bb/`. |
| `--flush-merge` | Merge any remaining chunks on exit even if under `N` minutes. |
| `--burn` | Burn `.srt` subtitles directly into the video frames. |
| `--cut-overlap` | Cut intervals where 2+ people talk over each other (CPU ONNX `pyannote/segmentation-3.0`). |
| `--overlap-threshold FLOAT` | Overlap probability threshold in `(0.0, 1.0]` (default: `0.50`). |
| `--overlap-min-sec FLOAT` | Minimum actual simultaneous-speech seconds per cut (default: `0.6`). |
| `--overlap-gap FLOAT` | Max gap (seconds) to bridge adjacent overlap bursts (default: `2.5`). |
| `--overlap-min-solo FLOAT` | Absorb surviving solo spans shorter than `N` seconds to avoid choppy jump cuts (default: `4.0`). |
| `--overlap-max-chunk-ratio FLOAT` | Archive a whole chunk when actual overlap ratio reaches `R` (default: `0.25`; `0` disables). |

## Notes

* Clear `segments/` (including `segments\.backlog_imported.json`) between separate catchup days so chunks from different days don't merge into the same batch.
* If `transformers` prints a warning about `PyTorch >= 2.6`, you can safely ignore it — Faster-Whisper and WeSpeaker run directly on PyTorch 2.5.1.
