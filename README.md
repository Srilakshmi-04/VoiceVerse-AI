# 🎙️ VoiceVerse AI

**Enhancing Speaker Identity Preservation in AI-Powered Multilingual Video Translation**

VoiceVerse AI is a Streamlit web application that translates a video into another
language while attempting to preserve the original speaker's voice identity,
using zero-shot voice cloning. This repository is **Version 1**: a complete,
runnable baseline pipeline, architected so that future versions can plug in a
real, optimization-driven speaker-identity-preservation system without a
rewrite.

---

## Table of Contents

1. [Features](#features)
2. [Tech Stack](#tech-stack)
3. [Folder Structure](#folder-structure)
4. [Architecture](#architecture)
5. [Installation](#installation)
6. [Usage / Workflow](#usage--workflow)
7. [Generated Outputs](#generated-outputs)
8. [Configuration](#configuration)
9. [Dependency Notes & Substitutions](#dependency-notes--substitutions)
10. [Licensing Note (XTTS-v2)](#licensing-note-xtts-v2)
11. [Limitations of V1](#limitations-of-v1)
12. [Future Scope](#future-scope)
13. [Research Contribution](#research-contribution)
14. [Troubleshooting](#troubleshooting)
15. [License](#license)

---

## Features

- 📤 Upload a video (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`)
- ▶️ In-browser video preview
- 🎧 Automatic audio extraction
- 📝 Speech-to-text transcription
- 🌍 Automatic source-language detection
- 🔁 Translation into a user-selected target language
- 🗣️ Zero-shot voice cloning of the original speaker, in the target language
- 🎬 Merging the translated, voice-cloned audio back into the original video
- 📜 Display of the original transcript
- 📜 Display of the translated transcript
- 🏳️ Display of the detected source language
- 🏁 Display of the selected target language
- 📊 Placeholder speaker-similarity score (research extension point)
- 🙂 Placeholder emotion-detection label (research extension point)
- ⬇️ Download the translated audio
- ⬇️ Download the translated video

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Python 3.10 |
| Speech recognition | Faster-Whisper |
| Translation | Deep Translator |
| Voice cloning | Coqui XTTS-v2 (via the `coqui-tts` package — see [Dependency Notes](#dependency-notes--substitutions)) |
| Video/audio editing | MoviePy + FFmpeg (bundled via `imageio-ffmpeg`) |
| Future-only placeholders | Resemblyzer, SpeechBrain, Cosine Similarity, AdamW Optimizer |

## Folder Structure

```
VoiceVerse-AI/
│
├── app.py                       # Streamlit UI (thin — delegates to modules/pipeline.py)
├── config.py                    # Central paths, model settings, supported languages
├── requirements.txt
├── README.md
├── .gitignore
│
├── modules/
│   ├── extract_audio.py         # Video -> audio (MoviePy/FFmpeg)
│   ├── speech_to_text.py        # Audio -> transcript + detected language (Faster-Whisper)
│   ├── translate.py             # Transcript -> translated text (Deep Translator)
│   ├── voice_clone.py           # Translated text -> cloned-voice audio (XTTS-v2)
│   ├── merge_video.py           # Cloned audio + original video -> translated video
│   ├── pipeline.py              # Orchestrates all stages above (UI-agnostic)
│   ├── speaker_verification.py  # PLACEHOLDER — future Resemblyzer/cosine-similarity scoring
│   ├── emotion_detection.py     # PLACEHOLDER — future SpeechBrain emotion classification
│   └── optimizer.py             # PLACEHOLDER — future AdamW speaker-identity optimization loop
│
├── utils/
│   ├── logger.py                # Centralized console + rotating-file logging
│   └── helpers.py                # Filenames, text I/O, per-job folders, language lookups
│
├── models/                      # Downloaded model weights (auto-created, git-ignored)
├── input/                       # Uploaded source videos (auto-created, git-ignored)
├── output/                      # Per-job generated artifacts (auto-created, git-ignored)
└── logs/                        # logs/project.log (auto-created, git-ignored)
```

All four data folders (`models/`, `input/`, `output/`, `logs/`) are created
automatically on startup by `Config.ensure_directories()` — you never need to
create them by hand.

## Architecture

VoiceVerse AI follows a **modular, single-responsibility pipeline**:

```
 Streamlit UI (app.py)
        │
        ▼
 VideoTranslationPipeline (modules/pipeline.py)
        │
        ├─▶ AudioExtractor          (modules/extract_audio.py)
        ├─▶ SpeechToText            (modules/speech_to_text.py)
        ├─▶ Translator              (modules/translate.py)
        ├─▶ VoiceCloner             (modules/voice_clone.py)
        ├─▶ VideoMerger             (modules/merge_video.py)
        ├─▶ SpeakerVerifier         (modules/speaker_verification.py)  [placeholder]
        └─▶ EmotionDetector         (modules/emotion_detection.py)     [placeholder]
```

Design decisions worth noting:

- **`app.py` contains no business logic.** It only renders UI and calls
  `VideoTranslationPipeline.run()`. This means the exact same pipeline could
  be driven from a CLI script, a test suite, or a future REST API with no
  changes to the processing code.
- **Each stage is its own class** with a clear, typed input/output contract,
  its own exception handling, and its own logger. Stages can be replaced
  independently (e.g. swapping Faster-Whisper for another STT engine touches
  only `speech_to_text.py`).
- **Heavy ML models are lazy-loaded, process-wide singletons.** Whisper and
  XTTS-v2 weights are loaded once on first use and reused for the rest of the
  session, instead of being reloaded on every Streamlit re-run.
- **Placeholders are real classes with final method signatures**, not bare
  stubs — `modules/optimizer.py`, `speaker_verification.py`, and
  `emotion_detection.py` already define the exact interface a future,
  fully-implemented version will use, so V2 work is additive rather than a
  refactor.

## Installation

### Prerequisites

- Python **3.10**
- pip
- ~6 GB free disk space (for Whisper + XTTS-v2 model weights, downloaded on
  first run)
- Windows 11, macOS, or Linux — all CPU-only, no GPU required

> **FFmpeg note:** you do **not** need to install FFmpeg separately. The
> `imageio-ffmpeg` package bundles a static FFmpeg binary that MoviePy uses
> automatically, even on a clean Windows machine with nothing on `PATH`.

### Steps

```bash
# 1. Clone or unzip the repository, then enter it
cd VoiceVerse-AI

# 2. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

> ⏳ **First run will be slow.** Faster-Whisper (~500 MB) and XTTS-v2 (~2 GB)
> model weights are downloaded automatically into `models/` the first time
> each is used, then cached for every run after that.

## Usage / Workflow

1. **Upload** a video in the left panel.
2. **Preview** it to confirm it's the right file.
3. **Choose a target language** from the dropdown.
4. Click **🚀 Translate Video**.
5. Watch the **progress bar** and **status messages** as the pipeline:
   extracts audio → transcribes it → detects the source language →
   translates the transcript → clones the speaker's voice in the target
   language → merges the new audio into the video.
6. Review the **original transcript**, **translated transcript**,
   **detected language**, **target language**, **speaker similarity**, and
   **emotion** cards.
7. **Download** the translated audio and/or video, or preview the translated
   video directly in the browser.

## Generated Outputs

Each translation run creates its own sub-folder under `output/<job_id>/`
(so concurrent runs never collide) containing:

| File | Description |
|---|---|
| `audio.wav` | Audio extracted from the uploaded video |
| `transcript.txt` | Original-language transcript |
| `translated_text.txt` | Translated transcript |
| `translated_audio.wav` | Voice-cloned audio in the target language |
| `translated_video.mp4` | Final video with the translated audio merged in |

Application-wide logs are written to `logs/project.log` (rotated at 5 MB,
3 backups kept).

## Configuration

All tunable settings live in `config.py`:

- `WHISPER_MODEL_SIZE` — Faster-Whisper model size (`base`, `small`, `medium`, `large-v3`). Defaults to `small` for a good CPU speed/accuracy balance.
- `WHISPER_COMPUTE_TYPE` — quantization mode (`int8` by default, fastest on CPU).
- `XTTS_MODEL_NAME` — the Coqui TTS model identifier used for voice cloning.
- `SUPPORTED_LANGUAGES` — the language dropdown's contents; restricted to the
  intersection of languages Deep Translator and XTTS-v2 both support.
- `MAX_UPLOAD_SIZE_MB` / `ALLOWED_VIDEO_EXTENSIONS` — upload constraints.

## Dependency Notes & Substitutions

Per the project brief, any incompatible dependency was replaced with the most
stable available alternative. Two substitutions were made, both documented
inline in `requirements.txt` as well:

1. **`TTS` → `coqui-tts`.** The original Coqui `TTS` package is unmaintained
   (Coqui AI shut down in 2024). `coqui-tts` is the actively maintained
   community fork that keeps the exact same `TTS.api.TTS` interface and still
   ships the XTTS-v2 model, so the codebase (`modules/voice_clone.py`)
   requires no API changes — only the installed package name differs.
2. **MoviePy pinned to `1.0.3`.** MoviePy 2.x removed the simple
   `moviepy.editor` import path used throughout this project and
   restructured several APIs. Pinning to the stable 1.x line keeps the code
   simple and avoids forcing a rewrite for a non-functional reason.
3. **`numpy` pinned below 2.0.** Several audio/ML libraries in this stack
   (older `numba`/`librosa` releases used transitively) are not yet
   compatible with NumPy 2.x, so `numpy==1.26.4` is pinned for stability.
4. **Resemblyzer / SpeechBrain / scikit-learn left commented out by
   default.** These are listed in `requirements.txt` for transparency (per
   the brief's "future placeholder modules" requirement) but are **not**
   installed automatically, because Resemblyzer's `webrtcvad` dependency
   needs a native C/C++ build toolchain that often isn't present on a clean
   Windows machine. Since no V1 code path actually imports them (see
   `speaker_verification.py` / `emotion_detection.py` / `optimizer.py`),
   leaving them commented out keeps `pip install -r requirements.txt`
   reliably green out of the box. Uncomment them when you start implementing
   the real versions of those modules.

## Licensing Note (XTTS-v2)

The XTTS-v2 model weights are distributed by Coqui under the **Coqui Public
Model License (CPML)**, which permits non-commercial use freely but requires
a separate commercial license for commercial deployment. Review the model
card's license terms before using VoiceVerse AI in a commercial product.

## Limitations of V1

- Voice cloning is a **single zero-shot pass** — there is no feedback loop
  that measures and improves similarity to the original speaker.
- Speaker similarity and emotion scores shown in the UI are **fixed
  placeholders**, not real model outputs (by design — see Future Scope).
- Translation and cloning operate on the **full transcript as one block**,
  not per-sentence with timestamp alignment, so lip-sync is not addressed in V1.
- CPU-only inference means processing time scales with video length;
  multi-minute videos can take several minutes to process on a typical laptop.

## Future Scope

This architecture was deliberately built to support the following upgrades
without a redesign:

1. **Real speaker-similarity scoring** — implement `SpeakerVerifier` using
   Resemblyzer or a SpeechBrain ECAPA-TDNN speaker encoder, computing actual
   Cosine Similarity between the original and cloned voice embeddings.
2. **AdamW-driven identity optimization** — implement
   `SpeakerIdentityOptimizer` (`modules/optimizer.py`) to iteratively refine
   the cloning conditioning vector using `torch.optim.AdamW`, minimizing
   `1 - cosine_similarity` across a small number of re-synthesis steps.
3. **Real emotion-aware synthesis** — implement `EmotionDetector` with a
   SpeechBrain classifier and feed detected emotion into voice-cloning
   prosody control.
4. **Segment-level timing alignment** — use the `segments` already returned
   by `SpeechToText.transcribe()` (with start/end timestamps) to translate
   and clone sentence-by-sentence for tighter lip-sync.
5. **GPU acceleration** — `Config.WHISPER_DEVICE` / `Config.TTS_DEVICE` are
   already isolated in one place, so adding CUDA support is a one-line change.
6. **Multi-speaker diarization** — extend the pipeline to detect and clone
   multiple distinct speakers within a single video.

## Research Contribution

The project this repository supports is titled **"Enhancing Speaker Identity
Preservation in AI-Powered Multilingual Video Translation."** V1 establishes
a reproducible, zero-shot voice-cloning **baseline** (XTTS-v2, single pass,
no feedback). The research contribution is the planned **optimization-driven
V2**: using a real speaker-embedding model (Resemblyzer/SpeechBrain) to
quantify identity drift via Cosine Similarity, then using an `AdamW`
optimization loop to actively close that gap — turning "speaker identity
preservation" from a fixed property of the cloning model into a **tunable,
measurable objective**. The placeholder modules in this repository
(`speaker_verification.py`, `emotion_detection.py`, `optimizer.py`) exist
specifically so that comparison — baseline vs. optimized — can be run on the
exact same pipeline scaffolding, isolating the effect of the optimization
step itself.

## Troubleshooting

- **`Missing required dependencies` error on startup** — run
  `pip install -r requirements.txt` inside the same virtual environment
  you're launching `streamlit run app.py` from.
- **First translation is very slow** — this is expected; Whisper and
  XTTS-v2 weights are downloading. Subsequent runs are much faster.
- **`RuntimeError: The uploaded video does not contain an audio track`** —
  VoiceVerse AI requires the source video to have audio to transcribe.
- **Windows long-path errors during model download** — enable long path
  support (`git config --system core.longpaths true` or the Windows 11
  "Enable Win32 long paths" group policy setting) if you hit path-length
  errors while `pip` or the model downloader writes nested cache folders.
- **Out-of-memory on a low-RAM machine** — lower `WHISPER_MODEL_SIZE` to
  `"base"` in `config.py`.

## License

This repository's source code is provided under the MIT License. Note that
the XTTS-v2 **model weights** carry their own separate license — see
[Licensing Note](#licensing-note-xtts-v2) above.
# VoiceVerse-AI
