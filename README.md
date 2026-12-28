# BBAU 26 Live Stream + Episode Trimmer and Aligner, Speaker Filter & Highlight Pipeline

Automated Python/FFmpeg pipeline for Big Brother Australia (2026) live stream catchup recordings and broadcast episodes. Cuts production mutes, ad breaks, filler cameras, crosstalk, and selected housemates, aligns broadcast episodes chronologically into the livestream timeline (or exports unseen-only livestream footage), and builds chaptered MKV highlight reels with synced `.srt` subtitles.

## Features

* **Mute, ad & filler-cam removal (`--no-mute`):** Strips live production mutes, ad breaks, and filler cameras (`filler_cams/`) out of the video and remaps subtitle timestamps to stay in sync.
* **GPU transcription:** Uses `faster-whisper` (`large-v3-turbo`, default `beam_size=5`) with cast-aware prompt biasing from `voice/`, tight Silero VAD cue splitting, and automatic `IndexError` fallbacks to generate synced `.srt` subtitles.
* **15-housemate speaker ID:** Ships with pre-built WeSpeaker voiceprints (`voice/`) for the BBAU 26 cast, audited to 100% Leave-One-Out accuracy across 91 solo exemplars.
* **Housemate filter (`--cut-actor` / `--keep-actor`):** Remove specific housemates or create a highlight reel of only selected housemates with synced `.srt` subtitles.
* **Overlapping-speech removal (`--cut-overlap`):** Cuts crosstalk where 2+ people speak over each other using CPU ONNX `pyannote/segmentation-3.0`, with a chunk-level chaos ceiling, 4-second minimum solo-island filter, and cue-boundary snapping.
* **Broadcast episode alignment & unseen exports (`episode_align.py`):** Fuses Faster-Whisper, WeSpeaker, black-frame detection (plus speaker-change splits when black frames are absent), and 10 Play Red Bee `.srt` cues to skip recaps/post-ad replays, reject number/cast-name template collisions, slot episode-only/Diary Room scenes into real mute gaps, reversibly merge episodes into `segments/` in whole-scene or depth-preserving bridged cue-cluster mode (`--apply-merge --merge-mode cue` / `--revert`), or subtract aired scenes for unseen-only livestream exports (`--exclude-episodes`).
* **6-category highlight discovery & AI refinement (`find_comedy_candidates.py` & `map_studio_moments.py`):** Detects Comedy, Heartfelt, StoryBeat, MaskSlip, Confrontation, and Shocking moments via SRT cues, rolling-median RMS spikes, optional PANNs laughter SED, and Pyannote banter diarization; isolates `EPISODE_ONLY` inserts with `[EP##]` / `[EP##-ONLY]` tags in numbered `[L####]` prompt batches + `line_index.json` for AI Studio (or runs `--gemini-refine` via the Gemini Developer API) and maps picks cleanly across livestream and merged `_epNN_` chunks without wall-clock overlap collisions.
* **Fast merging & chaptered highlight MKVs (`trimmer.py`, `merge.py` & `highlights.py`):** Merges 1-minute chunks into 60-minute `.mp4` + `.srt` batches in `bb/`, stitches duration-targeted parts (`merge.py`) with mixed-resolution support, or renders single/batched chaptered `.mkv` highlight reels with embedded soft subtitles using hybrid stream-copy + NVIDIA NVENC (`h264_nvenc`).
* **Post-render duplicate scene audit (`duplicates.py`):** Scans rendered highlight `.srt` + embedded `.mkv`/`.mp4` chapters to flag accidental episode-vs-livestream scene repeats while filtering out number/cast-name mismatches and generic PA templates.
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

## Broadcast Episode Alignment & Unseen Exports (`episode_align.py`, `merge.py`)

After `trimmer.py` populates `segments/` for a day (omit `--merge` if you plan to align an episode before stitching):

### 1. Analyze & align a broadcast episode (dry-run)

Builds `<ep>_sidecar.json` (cached Whisper + WeSpeaker + Red Bee SRT + blackdetect) and `<ep>_alignment.json`:

```bash
python episode_align.py --episode ep10 --video episode10.mp4 --srt episode10.srt --days 20261104
```

*(Pass `--srt-only` for a fast Red Bee-only dry-run, or `--force-sidecar` to rebuild a cached sidecar. Re-running without `--force-sidecar` reuses `<ep>_sidecar.json` and re-aligns against updated `segments/`.)*

### 2. *(Optional)* Export unseen-only livestream footage (before `--apply-merge`)

Run this while `segments/` still holds the unmerged livestream chunks so extended chats remain available:

```bash
# Scene-level unseen (keeps extended chats where the episode aired < 15% of live speech)
python episode_align.py --exclude-episodes ep10_alignment.json --days 20261104 --keep-extended 0.15 -o unseen_day10.txt

# Strictly unaired lines only (cue-level subtraction)
python episode_align.py --exclude-episodes ep10_alignment.json --days 20261104 --exclude-mode cue --exclude-merge-gap 8 --exclude-pad 1.5 -o strictunseen_day10.txt
```

Render the exported spec into ~1-hour MKVs with `highlights.py`:

```bash
python highlights.py --file unseen_day10.txt --batch-size 60 -o day10_unseen.mkv --dry-run
python highlights.py --file unseen_day10.txt --batch-size 60 -o day10_unseen.mkv
```

### 3. Merge the episode chronologically into `segments/` (reversible)

Replaces matched livestream spans with broadcast scenes (archiving originals to `replaced_by_ep/<ep>/`, slicing any head/tail remainders, and recording `episode_status` in each episode chunk's `.json` sidecar) and inserts episode-only/Diary Room scenes into matching mute gaps:

```bash
# Default scene mode (replaces each matched livestream span with the broadcast scene)
# You can also combine --merge-mode scene --keep-extended 0.35 during --apply-merge to switch only heavily condensed scenes below that coverage ratio to cue-cluster mode
python episode_align.py --apply-merge ep10_alignment.json

# Cue-cluster mode (keeps un-aired livestream depth > 60s intact while splicing broadcast edits & Diary Rooms in place)
python episode_align.py --apply-merge ep10_alignment.json --merge-mode cue --merge-cue-gap 60
```

Undo cleanly at any time:

```bash
python episode_align.py --revert ep10
```

Stitch the merged `segments/` into duration-targeted `.mp4` + `.srt` parts with `merge.py` (defaults to 240-minute parts in `bb/` with mixed-resolution merging enabled; pass `--strict-res` to split on livestream-vs-1080p resolution changes):

```bash
python merge.py --target-min 240 --out-dir bb --dry-run
python merge.py --target-min 240 --out-dir bb
```

## Highlight Discovery & Reel Rendering (`find_comedy_candidates.py`, `map_studio_moments.py`, `highlights.py`)

### 1. Dump numbered transcript batches for AI Studio (or refine via Gemini API)

```bash
# Combined day (livestream + merged episode scenes in segments/)
python find_comedy_candidates.py --day 20261104 --srt-only --gemini-mode windows --gemini-dump-prompts dump_day10_combined

# Unseen-only dump (run while episode is reverted to keep extended chats)
python find_comedy_candidates.py --day 20261104 --srt-only --gemini-mode windows --gemini-dump-prompts dump_day10_unseen --exclude-episodes ep10_alignment.json --keep-extended 0.15
```

* Each dump writes `00_system_prompt.txt`, numbered batch `.txt` files (`[L0001] ...`), and `line_index.json` (exact chunk + sub-second offsets).
* Merged broadcast clips are tagged `[EP##]` or `[EP##-ONLY]` inline, and standalone `EPISODE_ONLY` inserts get their own `=== BLOCK ... ===` section so AI Studio keeps them separate from surrounding livestream chats.
* To run local audio triggers instead of `--srt-only`, use `--fast` (CPU RMS + SRT cues) or omit both for PANNs laughter + Pyannote banter (`--hf-token $HF_TOKEN`).
* To call the Gemini Developer API directly instead of AI Studio, pass `--gemini-refine --gemini-api-key $GEMINI_API_KEY` (use `--spec-format chunk` when merged `_epNN_` chunks are present).

### 2. Map AI Studio / Gemini picks to chunk slices (`map_studio_moments.py`)

Save AI Studio's output (`[L####]-[L####]`, Markdown headers, `HH:MM:SS-HH:MM:SS`, or Gemini JSON) to a text file and map it using the dump's `line_index.json`:

```bash
python map_studio_moments.py studio_day10.txt --dump-dir dump_day10_combined -o day10_moments.txt
```

*(Automatically clamps `--pad-before` / `--pad-after` away from unselected neighboring lines and episode-scene boundaries, and maps directly by chunk index to avoid overlap collisions on inserted `_epNN_` scenes.)*

### 3. Render chaptered MKV highlight reels (`highlights.py`)

```bash
# Preview slices, SRT matches, and chapters first
python highlights.py --file day10_moments.txt -o day10_highlights.mkv --dry-run

# Render a single continuous MKV with soft subs + chapters into bb/
python highlights.py --file day10_moments.txt -o day10_highlights.mkv

# Split combined (1080p livestream + 720p episode) or long exports/unseen-only reels into partNN.mkv files
python highlights.py --file day10_moments.txt --batch-size 160 --allow-mixed-res -o day10_highlights.mkv

# Optional: audit rendered highlights for cross-chapter duplicate scenes (reads MKV chapters automatically)
python duplicates.py bb\day10_highlights.srt
```

Inline time or chunk ranges are also supported directly:

```bash
python highlights.py --merge "20261104:20:16:00-20:28:35" "chunk_20261104_214205.mp4:25-58" -o clip.mkv
```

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

## Key CLI Options

### `trimmer.py`

| Flag | Description |
| --- | --- |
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
| `--beam-size N` | Faster-Whisper beam size (default: `5`; set `1` for faster greedy decoding). |
| `--allow-mixed-res` | Keep mixed-resolution chunks in the same `--merge` batch instead of splitting on resolution changes. |

### `episode_align.py`

| Flag | Description |
| --- | --- |
| `--episode ID` | Episode ID (e.g. `ep10`) for sidecar creation and dry-run alignment. |
| `--video PATH` / `--srt PATH` | Broadcast episode `.mp4`/`.mkv` and 10 Play Red Bee `.srt`. |
| `--days SPEC` | Broadcast day window (`YYYYMMDD` or `YYYYMMDD..YYYYMMDD`, 05:00 to 04:59 next morning). |
| `--speakers-dir PATH` | Voiceprints folder for episode speaker tagging (default: `voice`). |
| `--force-sidecar` / `--srt-only` | Rebuild cached `<ep>_sidecar.json`, or run fast Red Bee-only dry-run without Whisper/blackdetect. |
| `--apply-merge ALIGN_JSON` | Reversibly merge episode scenes into `segments/`, archiving replaced live chunks in `replaced_by_ep/<ep>/`. |
| `--revert EP_ID` | Delete merged `_epNN_*` files and restore all archived livestream chunks from `replaced_by_ep/<ep>/`. |
| `--exclude-episodes JSON [...]` | Export unseen livestream slices (`-o unseen.txt`) or filter an existing spec (`--filter-moments`). |
| `--exclude-mode {scene,cue}` | Exclude whole matched scenes (`scene`) or only matched cue spans (`cue`). |
| `--beam-size N` | Faster-Whisper beam size for episode sidecar transcription (default: `5`). |
| `--merge-mode {scene,cue}` | Replace whole matched livestream spans (`scene`) or only dense cue sub-clusters (`cue`) to preserve un-aired livestream gaps. |
| `--merge-cue-gap FLOAT` | Minimum un-aired livestream gap (seconds) to preserve intact in `--merge-mode cue` (default: `60.0`). |
| `--merge-cue-pad FLOAT` | Padding (seconds) around each replaced cue sub-cluster in `--merge-mode cue` (default: `3.0`). |
| `--keep-extended FLOAT` | In `--exclude-episodes`, keep livestream scenes where the episode aired `< FLOAT` of live speech (e.g. `0.15`); in `--apply-merge`, auto-switch those scenes to cue-cluster mode. |

### `find_comedy_candidates.py`, `map_studio_moments.py`, `highlights.py`, `merge.py` & `duplicates.py`

| Script / Flag | Description |
| --- | --- |
| `find_comedy_candidates.py --day YYYYMMDD` | Scan one broadcast day (05:00–04:59 next morning); also supports `--since`, `--until`, `--hours`, `--last`, `-i/--input`. |
| `find_comedy_candidates.py --srt-only` / `--fast` | Instant SRT-only scan (`--srt-only`) or CPU RMS + SRT (`--fast`), skipping PANNs & Pyannote. |
| `find_comedy_candidates.py --gemini-dump-prompts DIR` | Export `00_system_prompt.txt`, numbered batch `.txt` prompts, and `line_index.json` for AI Studio. |
| `find_comedy_candidates.py --gemini-refine` | Call Gemini Developer API (`--gemini-model`, `--gemini-mode {candidates,windows}`, `--spec-format {wallclock,chunk}`). |
| `find_comedy_candidates.py --exclude-episodes JSON [...]` | Skip aired episode spans and merged `_epNN_` chunks (`--exclude-mode`, `--keep-extended`, `--exclude-merge-gap`, `--exclude-pad`). |
| `map_studio_moments.py FILE --dump-dir DIR` | Map `[L####]-[L####]`, JSON, or `HH:MM:SS` picks to `highlights.py` chunk slices (`--pad-before`, `--pad-after`, `--neighbor-margin`, `--keep-input-order`). |
| `highlights.py --file SPEC` / `--merge SPEC [...]` | Render chaptered `.mkv` + `.srt` into `bb/` (`--dry-run`, `--batch-size N`, `--allow-mixed-res`, `--burned`, `-o NAME`). |
| `merge.py -o/--out-dir DIR --target-min N` | Merge pending processed chunks into duration-capped parts (`--dry-run`, `--include-burned`, `--strict-res`; default: `240` min in `bb/`). |
| `duplicates.py FILE.srt` | Audit rendered highlight `.srt` + `.mkv`/`.mp4` chapters for duplicated scenes (`--video`, `--chapters`, `-t`, `--min-cluster`, `--csv`). |

## Testing

```bash
python -m unittest discover -s tests -v
```

## Notes

* Clear `segments/` (including `segments\.backlog_imported.json`), `replaced_by_ep/`, and `bb\.merged_plain_chunks.json` between separate catchup days so chunks from different days don't collide or get silently skipped on re-merge.
* Render any `highlights.py` reels derived from a `dump_*/line_index.json` **before** clearing `segments/` or toggling `--apply-merge` / `--revert`, since `line_index.json` references the exact chunk filenames and offsets active when the dump was created.
* If `transformers` prints a warning about `PyTorch >= 2.6`, you can safely ignore it — Faster-Whisper and WeSpeaker run directly on PyTorch 2.5.1.