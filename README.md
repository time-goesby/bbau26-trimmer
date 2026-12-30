# BBAU 26 Live Stream + Episode Trimmer and Aligner, Speaker Filter & Highlight Pipeline

Automated Rust & Python/FFmpeg pipeline for Big Brother Australia (2026) live stream catchup recordings and broadcast episodes. Cuts production mutes, ad breaks, filler cameras, crosstalk, and selected housemates, aligns broadcast episodes chronologically into the livestream timeline (or extracts exclusive unaired/Diary Room/muted spans without touching spoken livestream footage), and builds chaptered MKV highlight reels with synced `.srt` subtitles.

> **Standalone Windows Binaries Available (No Python Required):** Download pre-built native Rust executables from the **[GitHub Releases](https://github.com/time-goesby/bbau26-trimmer/releases)** page (`Vulkan` for NVIDIA/AMD/Intel GPUs, or `CUDA 12.8` for NVIDIA GPUs).

## Features

* **Mute, ad & filler-cam removal (`--no-mute`):** Strips live production mutes, ad breaks, and filler cameras (`filler_cams/`) out of the video and remaps subtitle timestamps to stay in sync.
* **GPU transcription:** Native Rust binaries (`trimmer.exe` & `episode-align.exe`) use `whisper.cpp` (`ggml-large-v3-turbo` with DTW word alignment + ONNX Silero VAD on Vulkan or CUDA); the Python pipeline uses `faster-whisper` (`large-v3-turbo`, default `beam_size=5`). Both use cast-aware prompt biasing from `voice/` to generate synced `.srt` subtitles.
* **15-housemate speaker ID:** Ships with pre-built WeSpeaker voiceprints (`voice/`) for the BBAU 26 cast, audited to 100% Leave-One-Out accuracy across 91 solo exemplars.
* **Housemate filter (`--cut-actor` / `--keep-actor`):** Remove specific housemates or create a highlight reel of only selected housemates with synced `.srt` subtitles.
* **Overlapping-speech removal (`--cut-overlap`):** Cuts crosstalk where 2+ people speak over each other using CPU ONNX `pyannote/segmentation-3.0`, with a chunk-level chaos ceiling, 4-second minimum solo-island filter, and cue-boundary snapping.
* **Broadcast episode alignment & exclusive-cue extraction (`episode-align.exe` / `episode_align.py`):** Fuses Whisper, WeSpeaker, black-frame detection (plus speaker-change splits when black frames are absent), and 10 Play Red Bee `.srt` cues to skip recaps/post-ad replays, detect `[PRODUCTION MUTE]` chunks as real mute gaps, anchor displaced scenes across the full day via rare topic + speaker-cast continuity, and either:
  * **Exclusive-cues mode (`--exclusive-cues`, recommended):** Never touches or slices spoken livestream chunks; globally filters out already-aired montage beats and game repeats, inserting only unmatched Diary Rooms, full blackouts, and mid-conversation mute middles.
  * **Scene / cue-cluster merge (`--apply-merge` / `--revert`):** Reversibly splices broadcast scenes into `segments/` or subtracts aired scenes for unseen-only exports (`--exclude-episodes`).
* **6-category highlight discovery & AI refinement (`find-comedy-candidates.exe` & `map-studio-moments.exe`):** Detects Comedy, Heartfelt, StoryBeat, MaskSlip, Confrontation, and Shocking moments via SRT cues, rolling-median RMS spikes, optional PANNs laughter SED, and Pyannote banter diarization; isolates `EPISODE_ONLY` inserts with `[EP##]` / `[EP##-ONLY]` tags in numbered `[L####]` prompt batches + `line_index.json` for AI Studio (or runs `--gemini-refine` via the Gemini Developer API) and maps picks cleanly across livestream and merged `_epNN_` chunks without wall-clock overlap collisions.
* **Fast merging & chaptered highlight MKVs (`trimmer.exe`, `merge.py` & `highlights.exe`):** Merges 1-minute chunks into 60-minute `.mp4` + `.srt` batches in `bb/`, stitches duration-targeted parts (`merge.py`) with mixed-resolution support, or renders single/batched chaptered `.mkv` highlight reels with embedded soft subtitles using hybrid stream-copy + NVIDIA NVENC (`h264_nvenc`).
* **Post-render duplicate scene audit (`duplicates.exe`):** Scans rendered highlight `.srt` + embedded `.mkv`/`.mp4` chapters to flag accidental episode-vs-livestream scene repeats while filtering out number/cast-name mismatches and generic PA templates.
* **Optional live capture (`stream-parser.exe` / `stream_parser.py`):** Side tool for capturing directly from a YouTube live stream via `yt-dlp`.

> **Note on included data:** `voice/` contains **numerical 256-dim speaker embeddings only** — no broadcast audio (`.wav`/`.mp4`) and no transcript text are included in this repository. `filler_cams/` contains numerical feature arrays only.

## Quick Start: Standalone Windows Binaries (No Python)

1. Download a release archive from **[GitHub Releases](https://github.com/time-goesby/bbau26-trimmer/releases)** and extract it into your repo folder (next to `voice/` and `filler_cams/`):
   * **`bbau-trimmer-win-x64-vulkan.zip`** *(Recommended default)* — Works on **NVIDIA, AMD, and Intel GPUs** with no extra GPU DLLs. Includes `trimmer.exe`, `episode-align.exe`, `speakers-cli.exe`, `stream-parser.exe`, `highlights.exe`, `duplicates.exe`, `overlap-detector.exe`, `map-studio-moments.exe`, and `find-comedy-candidates.exe`.
   * **`bbau-trimmer-win-x64-cuda12.zip`** *(Optional, NVIDIA-only, ~676 MB)* — Includes `trimmer-cuda.exe`, `episode-align-cuda.exe`, and portable CUDA 12.8 runtime DLLs (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`) for plug-and-play NVIDIA execution (Pascal GTX 10-series / `sm_61` and newer).
2. Ensure **`ffmpeg`** and **`ffprobe`** are on your system `PATH` (or set `FFMPEG_BIN`, `FFMPEG_INGEST_BIN`, `FFPROBE_BIN`).
3. Download the two required native models into `models/`:
   * **Whisper GGML model** (`models\ggml-large-v3-turbo-q5_0.bin` ~574 MB, or `models\ggml-large-v3-turbo-q8_0.bin` ~874 MB) from [ggerganov/whisper.cpp on Hugging Face](https://huggingface.co/ggerganov/whisper.cpp/tree/main).
   * **Silero VAD ONNX** (`models\silero_vad.onnx` ~2.3 MB) from [snakers4/silero-vad](https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx).
   *(WeSpeaker and Pyannote overlap ONNX models download automatically on first use.)*

> **Windows SmartScreen:** Because the binaries are unsigned, Windows Defender SmartScreen may prompt on first run. Click **More info → Run anyway**, verify the file against `SHA256SUMS.txt` on the Release page, or build from source in `rust/`.

### Native Windows `.exe` End-to-End Workflow

*(Swap `trimmer.exe` / `episode-align.exe` for `trimmer-cuda.exe` / `episode-align-cuda.exe` if using `bbau-trimmer-win-x64-cuda12.zip`.)*

#### 1. Trim catchup recordings (ads, filler cams + speaker labels)
```cmd
:: Standard trim + speaker tagging for episode alignment (omit --no-mute to preserve [PRODUCTION MUTE] gaps)
trimmer.exe "D:\path\to\catchup_folder" --identify-speakers

:: Optional (standalone livestream only — not suggested before episode-align): cut mutes, specific housemates, or crosstalk
trimmer.exe "D:\path\to\catchup_folder" --no-mute --cut-actor "Housemate1,Housemate2" --cut-overlap
trimmer.exe "D:\path\to\catchup_folder" --no-mute --keep-actor "Housemate1" --merge 60 --flush-merge
```

#### 2. Align a broadcast episode, extract exclusive spans, and merge into `segments/`
```cmd
:: Analyze & align with native Whisper + WeSpeaker + Red Bee SRT (recommended: --exclusive-cues)
:: (Not suggested to use episode-align if passing --no-mute with trimmer, as it reduces alignment accuracy)
episode-align.exe --episode ep11 --video episode11.mp4 --srt episode11.srt --days 20261105 --exclusive-cues

:: Apply reversible merge (in --exclusive-cues mode, spoken livestream chunks are never modified)
episode-align.exe --apply-merge ep11_alignment.json

:: Optional: export unseen-only livestream footage (run BEFORE --apply-merge)
episode-align.exe --exclude-episodes ep11_alignment.json --days 20261105 --keep-extended 0.15 -o unseen_day11.txt
highlights.exe --file unseen_day11.txt --batch-size 60 -o day11_unseen.mkv

:: Undo merge cleanly at any time:
episode-align.exe --revert ep11
```

#### 3. Merge aligned `segments/` into `.mp4` + `.srt` batches in `bb/`
```cmd
:: Native merge by chunk count (skips loading Whisper when 0 unprocessed chunks remain)
trimmer.exe --merge 60 --flush-merge --allow-mixed-res
```

#### 4. Discover highlights, map AI Studio picks, render MKVs & audit duplicates
```cmd
:: Dump numbered transcript batches + line_index.json for AI Studio
find-comedy-candidates.exe --day 20261105 --srt-only --gemini-mode windows --gemini-dump-prompts dump_day11_combined

:: Map saved AI Studio picks to chunk slices
map-studio-moments.exe studio_day11.txt --dump-dir dump_day11_combined -o day11_moments.txt

:: Preview and render a single continuous chaptered MKV (add --batch-size 160 to split long reels)
highlights.exe --file day11_moments.txt -o day11_highlights.mkv --dry-run
highlights.exe --file day11_moments.txt --allow-mixed-res -o day11_highlights.mkv

:: Audit rendered highlights for duplicate scenes across chapters
duplicates.exe bb\day11_highlights.srt
```

#### 5. Voiceprint management & optional live capture
```cmd
speakers-cli.exe list
speakers-cli.exe enroll "segments\chunk_20261105_085205.mp4" "HousemateName" 12.50 18.20
speakers-cli.exe audit --last 30

stream-parser.exe --url "https://www.youtube.com/watch?v=STREAM_ID" --no-mute --identify-speakers --merge 60
```

## Python Requirements & Installation

* **Python 3.11** (recommended for WeSpeaker + PyTorch compatibility)
* **FFmpeg & FFprobe** installed and on your system `PATH` (or override via `FFMPEG_BIN`, `FFMPEG_INGEST_BIN`, `FFPROBE_BIN`)
* **NVIDIA GPU with CUDA** (for Faster-Whisper GPU transcription and NVENC encoding; WeSpeaker runs on CPU by default)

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

4. Install core Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. *(Optional)* Install extras only if you use the corresponding `find_comedy_candidates.py` detectors or API mode:
   * **Gemini Developer API refinement (`--gemini-refine`):**
     ```bash
     pip install "google-genai>=2.34.0" pydantic
     ```
   * **Local laughter & banter audio detectors (PANNs + Pyannote):**
     ```bash
     pip install soundfile panns-inference pyannote.audio huggingface_hub
     ```
   *(Not needed for `--srt-only` or `--fast` runs; `episode_align.py`, `map_studio_moments.py`, `highlights.py`, and `merge.py` require no extras beyond `requirements.txt`.)*

6. Verify the included voiceprints load cleanly:
   ```bash
   python speakers_cli.py list
   ```

## Optional Live Stream Capture (`stream_parser.py`)

Live-edge capture works with stock `yt-dlp`. To use DVR range capture (`--live-from-start` with `--from-start-duration` / `--to-end-duration`, 7-day DVR probing, and dual-pipe video/audio sync), apply `patches/yt-dlp-dvr.patch` (diffed against `yt-dlp==2026.11.23`) to your virtual environment's `yt-dlp` package:

```bash
pip install yt-dlp==2026.11.23
python -c "import pathlib, subprocess, yt_dlp; sp = pathlib.Path(yt_dlp.__file__).resolve().parent.parent; subprocess.run(['git', 'apply', '--ignore-whitespace', str(pathlib.Path('patches/yt-dlp-dvr.patch').resolve())], cwd=sp, check=True)"
```

## Managing Voiceprints (`speakers-cli.exe` / `speakers_cli.py`)

Pre-enrolled BBAU 26 cast profiles included in `voice/`:
`Anita`, `Austin`, `Big Brother`, `Charity`, `Ebony`, `Harmon`, `Heath`, `Kyrah`, `Marshy`, `Matthew`, `Matty`, `Pam`, `Pheobe`, `Ryan`, `Tahlia`.

* **List enrolled speakers:** `speakers-cli.exe list` (or `python speakers_cli.py list`)
* **Enroll a new clean solo clip:** `speakers-cli.exe enroll "clip.mp4" "HousemateName" 12.50 18.20`
* **Remove a sample:** `speakers-cli.exe remove-sample "HousemateName"`
* **Auto-discover clean enrollment candidates** from processed `segments/`:
  ```bash
  python find_samples.py --targets "Housemate1,Housemate2" --write-bat topup.bat
  ```

## Key CLI Options

### `trimmer.exe` / `trimmer.py`

| Flag | Description |
| --- | --- |
| `input_path` / `--backlog-dir` | Folder of recorded catchup files (or a single `.mp4`/`.mkv`/`.ts` file). |
| `--no-mute` | Cut production mutes, ad breaks, and filler cameras out of the video and remap subtitles (omit to keep live muted housemates tagged `[PRODUCTION MUTE]` while still cutting filler cameras and ads; recommended to omit when using `episode-align`). |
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
| `--beam-size N` | Whisper beam size (default: `5`; set `1` for faster greedy decoding). |
| `--allow-mixed-res` | Keep mixed-resolution chunks in the same `--merge` batch instead of splitting on resolution changes. |
| `--whisper-model PATH` | *(Native Rust)* Path to GGML Whisper model (auto-detects `models/ggml-large-v3-turbo-q5_0.bin` or `q8_0.bin`). |
| `--silero-vad-onnx PATH` | *(Native Rust)* Path to `silero_vad.onnx` (defaults to `models/silero_vad.onnx`). |
| `--whisper-cpu` / `--whisper-verbose` | *(Native Rust)* Force CPU transcription or enable verbose `whisper.cpp` GPU/buffer logs (quiet by default). |

### `episode-align.exe` / `episode_align.py`

| Flag | Description |
| --- | --- |
| `--episode ID` | Episode ID (e.g. `ep11`) for sidecar creation and dry-run alignment. |
| `--video PATH` / `--srt PATH` | Broadcast episode `.mp4`/`.mkv` and 10 Play Red Bee `.srt`. |
| `--days SPEC` | Broadcast day window (`YYYYMMDD` or `YYYYMMDD..YYYYMMDD`, 05:00 to 04:59 next morning). |
| `--exclusive-cues` | *(Native Rust)* Keep all spoken livestream chunks untouched; globally suppress already-aired montage beats and extract only unmatched Diary Rooms, blackouts, and mid-conversation mute middles. |
| `--exclusive-match-score FLOAT` | *(Native Rust)* Global fuzzy-match cutoff (%) used to suppress already-aired cues in `--exclusive-cues` mode (default: `76.0`). |
| `--min-exclusive-sec FLOAT` | *(Native Rust)* Minimum duration in seconds for an extracted exclusive span (default: `5.0`). |
| `--speakers-dir PATH` | Voiceprints folder for episode speaker tagging (default: `voice`). |
| `--force-sidecar` / `--srt-only` | Rebuild cached `<ep>_sidecar.json`, or run fast Red Bee-only dry-run without Whisper/blackdetect. |
| `--apply-merge ALIGN_JSON` | Reversibly merge episode scenes (or `--exclusive-cues` spans) into `segments/`, archiving any replaced chunks in `replaced_by_ep/<ep>/`. |
| `--revert EP_ID` | Delete merged `_epNN_*` files and restore all archived livestream chunks from `replaced_by_ep/<ep>/`. |
| `--exclude-episodes JSON [...]` | Export unseen livestream slices (`-o unseen.txt`) or filter an existing spec (`--filter-moments`). |
| `--exclude-mode {scene,cue}` | Exclude whole matched scenes (`scene`) or only matched cue spans (`cue`). |
| `--beam-size N` | Whisper beam size for episode sidecar transcription (default: `5`). |
| `--merge-mode {scene,cue}` | Replace whole matched livestream spans (`scene`) or only dense cue sub-clusters (`cue`) to preserve un-aired livestream gaps. |
| `--merge-cue-gap FLOAT` | Minimum un-aired livestream gap (seconds) to preserve intact in `--merge-mode cue` (default: `60.0`). |
| `--merge-cue-pad FLOAT` | Padding (seconds) around each replaced cue sub-cluster in `--merge-mode cue` (default: `3.0`). |
| `--keep-extended FLOAT` | In `--exclude-episodes`, keep livestream scenes where the episode aired `< FLOAT` of live speech (e.g. `0.15`); in `--apply-merge`, auto-switch those scenes to cue-cluster mode. |
| `--whisper-model PATH` / `--whisper-verbose` | *(Native Rust)* Override GGML Whisper model path or enable verbose `whisper.cpp` logs (also supports `--silero-vad-onnx`, `--whisper-cpu`, `--whisper-gpu-device`, `--whisper-flash-attn`). |

### `find-comedy-candidates.exe`, `map-studio-moments.exe`, `highlights.exe`, `merge.py` & `duplicates.exe`

| Tool / Flag | Description |
| --- | --- |
| `find-comedy-candidates.exe --day YYYYMMDD` | Scan one broadcast day (05:00–04:59 next morning); also supports `--since`, `--until`, `--hours`, `--last`, `-i/--input`. |
| `find-comedy-candidates.exe --srt-only` / `--fast` | Instant SRT-only scan (`--srt-only`) or CPU RMS + SRT (`--fast`), skipping PANNs & Pyannote. |
| `find-comedy-candidates.exe --gemini-dump-prompts DIR` | Export `00_system_prompt.txt`, numbered batch `.txt` prompts, and `line_index.json` for AI Studio. |
| `find-comedy-candidates.exe --gemini-refine` | Call Gemini Developer API (`--gemini-model`, `--gemini-mode {candidates,windows}`, `--spec-format {wallclock,chunk}`). |
| `find-comedy-candidates.exe --exclude-episodes JSON [...]` | Skip aired episode spans and merged `_epNN_` chunks (`--exclude-mode`, `--keep-extended`, `--exclude-merge-gap`, `--exclude-pad`). |
| `map-studio-moments.exe FILE --dump-dir DIR` | Map `[L####]-[L####]`, JSON, or `HH:MM:SS` picks to `highlights.exe` chunk slices (`--pad-before`, `--pad-after`, `--neighbor-margin`, `--keep-input-order`). |
| `highlights.exe --file SPEC` / `--merge SPEC [...]` | Render chaptered `.mkv` + `.srt` into `bb/` (`--dry-run`, `--batch-size N`, `--allow-mixed-res`, `--burned`, `-o NAME`). |
| `merge.py -o/--out-dir DIR --target-min N` | Merge pending processed chunks into duration-capped parts (`--dry-run`, `--include-burned`, `--strict-res`; default: `240` min in `bb/`). |
| `duplicates.exe FILE.srt` | Audit rendered highlight `.srt` + `.mkv`/`.mp4` chapters for duplicated scenes (`--video`, `--chapters`, `-t`, `--min-cluster`, `--csv`). |

## Testing

```bash
# Python test suite
python -m unittest discover -s tests -v

# Rust workspace test suite (inside rust/)
cargo test --workspace --no-default-features
```

## Notes

* Clear `segments/` (including `segments\.backlog_imported.json`), `replaced_by_ep/`, and `bb\.merged_plain_chunks.json` between separate catchup days so chunks from different days don't collide or get silently skipped on re-merge.
* Render any `highlights.exe` reels derived from a `dump_*/line_index.json` **before** clearing `segments/` or toggling `--apply-merge` / `--revert`, since `line_index.json` references the exact chunk filenames and offsets active when the dump was created.
* If `transformers` prints a warning about `PyTorch >= 2.6`, you can safely ignore it — Faster-Whisper and WeSpeaker run directly on PyTorch 2.5.1.