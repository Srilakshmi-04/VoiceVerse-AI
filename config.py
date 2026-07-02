"""
config.py
=========
Central configuration module for VoiceVerse AI.

Every path, filename, and model setting used across the application is
defined here so the rest of the codebase has a single source of truth.
This makes it trivial to retarget models, add languages, or move output
locations in future versions without hunting through every module.
"""

from pathlib import Path
from typing import Dict, Tuple


def _ensure_ffmpeg_on_path() -> None:
    """
    Configure FFmpeg for macOS/Homebrew and fallback to static_ffmpeg.
    """
    import os

    # Homebrew FFmpeg (Apple Silicon Macs)
    homebrew_ffmpeg = "/opt/homebrew/bin/ffmpeg"
    homebrew_bin = "/opt/homebrew/bin"

    if os.path.exists(homebrew_ffmpeg):
        os.environ["IMAGEIO_FFMPEG_EXE"] = homebrew_ffmpeg

        if homebrew_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = homebrew_bin + ":" + os.environ.get("PATH", "")

    try:
        import static_ffmpeg
        static_ffmpeg.add_paths()
    except ImportError:
        pass


def _ensure_runtime_env() -> None:
    """Set environment defaults required for non-interactive model downloads."""
    import os

    # Coqui XTTS-v2 requires CPML acceptance before first model download.
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    _ensure_ffmpeg_on_path()


_ensure_runtime_env()


class Config:
    """Application-wide configuration (paths, model settings, constants)."""

    # ------------------------------------------------------------------
    # Project paths (resolved relative to this file, so the app behaves
    # the same no matter which directory it is launched from)
    # ------------------------------------------------------------------
    BASE_DIR: Path = Path(__file__).resolve().parent

    INPUT_DIR: Path = BASE_DIR / "input"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    MODELS_DIR: Path = BASE_DIR / "models"
    LOGS_DIR: Path = BASE_DIR / "logs"

    LOG_FILE: Path = LOGS_DIR / "project.log"

    # ------------------------------------------------------------------
    # Generated artifact filenames (kept consistent so the UI and any
    # future automation can always find them inside a job folder)
    # ------------------------------------------------------------------
    EXTRACTED_AUDIO_FILENAME: str = "audio.wav"
    TRANSCRIPT_FILENAME: str = "transcript.txt"
    TRANSLATED_TEXT_FILENAME: str = "translated_text.txt"
    TRANSLATED_AUDIO_FILENAME: str = "translated_audio.wav"
    TRANSLATED_VIDEO_FILENAME: str = "translated_video.mp4"

    # ------------------------------------------------------------------
    # Speech-to-Text (Faster-Whisper) settings
    # ------------------------------------------------------------------
    # "small" balances accuracy and CPU speed well. Drop to "base" for
    # faster (but less accurate) transcription on low-end machines, or
    # raise to "medium"/"large-v3" if more CPU/RAM is available.
    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"  # int8 quantization is fastest on CPU

    # ------------------------------------------------------------------
    # Voice Cloning (Coqui XTTS-v2) settings
    # ------------------------------------------------------------------
    XTTS_MODEL_NAME: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    TTS_DEVICE: str = "cpu"

    # ------------------------------------------------------------------
    # Speaker Verification (Resemblyzer) settings
    # ------------------------------------------------------------------
    RESEMBLYZER_MODELS_DIR: Path = MODELS_DIR / "resemblyzer"

    # ------------------------------------------------------------------
    # Emotion Detection (SpeechBrain) settings
    # ------------------------------------------------------------------
    SPEECHBRAIN_EMOTION_MODEL: str = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
    SPEECHBRAIN_EMOTION_MODELS_DIR: Path = MODELS_DIR / "speechbrain_emotion"

    # ------------------------------------------------------------------
    # Supported languages
    # Display name -> ISO code, valid for both Deep Translator and the
    # XTTS-v2 `language` parameter (XTTS-v2 supports a subset of
    # languages; this list is restricted to that intersection).
    # ------------------------------------------------------------------
    SUPPORTED_LANGUAGES: Dict[str, str] = {
        "English": "en",
        "Spanish": "es",
        "French": "fr",
        "German": "de",
        "Italian": "it",
        "Portuguese": "pt",
        "Polish": "pl",
        "Turkish": "tr",
        "Russian": "ru",
        "Dutch": "nl",
        "Czech": "cs",
        "Arabic": "ar",
        "Chinese": "zh-cn",
        "Japanese": "ja",
        "Hungarian": "hu",
        "Korean": "ko",
        "Hindi": "hi",
    }

    # ------------------------------------------------------------------
    # Upload constraints
    # ------------------------------------------------------------------
    MAX_UPLOAD_SIZE_MB: int = 500
    ALLOWED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov", ".mkv", ".avi", ".webm")

    @classmethod
    def ensure_directories(cls) -> None:
        """Create every required project directory if it does not already exist."""
        for directory in (cls.INPUT_DIR, cls.OUTPUT_DIR, cls.MODELS_DIR, cls.LOGS_DIR):
            directory.mkdir(parents=True, exist_ok=True)


# Guarantee the folder structure exists the moment this module is imported,
# anywhere in the app (satisfies the "automatic folder creation" requirement).
Config.ensure_directories()
