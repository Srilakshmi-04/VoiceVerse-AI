"""
modules/speech_to_text.py
==========================
Speech-to-text and automatic language detection, powered by Faster-Whisper.

Faster-Whisper is a CTranslate2 re-implementation of OpenAI's Whisper that
runs efficiently on CPU with int8 quantization, which is what keeps
VoiceVerse AI fully usable on a standard Windows 11 laptop with no GPU.
"""

from pathlib import Path
from typing import List, Tuple, Union

from faster_whisper import WhisperModel

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class SpeechToText:
    """Wraps Faster-Whisper for transcription plus automatic language detection."""

    _model_instance: WhisperModel = None  # lazy-loaded, process-wide singleton

    def __init__(self) -> None:
        self.model = self._get_model()

    @classmethod
    def _get_model(cls) -> WhisperModel:
        """
        Lazily load and cache the Whisper model so the (relatively large)
        weights are only loaded into memory once per process, no matter how
        many times `SpeechToText()` is instantiated.
        """
        if cls._model_instance is None:
            logger.info(
                f"Loading Faster-Whisper model '{Config.WHISPER_MODEL_SIZE}' "
                f"on {Config.WHISPER_DEVICE} (compute_type={Config.WHISPER_COMPUTE_TYPE})..."
            )
            cls._model_instance = WhisperModel(
                Config.WHISPER_MODEL_SIZE,
                device=Config.WHISPER_DEVICE,
                compute_type=Config.WHISPER_COMPUTE_TYPE,
                download_root=str(Config.MODELS_DIR / "whisper"),
            )
            logger.info("Faster-Whisper model loaded successfully.")
        return cls._model_instance

    def transcribe(self, audio_path: Union[str, Path]) -> Tuple[str, str, List[dict]]:
        """
        Transcribe an audio file and detect its spoken language.

        Args:
            audio_path: Path to a WAV/MP3/etc. audio file.

        Returns:
            A tuple of (full_transcript, detected_language_code, segments).
            `segments` is a list of {"start", "end", "text"} dicts, kept for
            potential future timing-aware voice cloning (see README roadmap).

        Raises:
            FileNotFoundError: If the audio file does not exist.
            RuntimeError: If transcription fails.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Transcribing audio: {audio_path}")
        try:
            segments_iter, info = self.model.transcribe(
                str(audio_path),
                beam_size=5,
                vad_filter=True,  # voice-activity detection trims silence/noise
            )

            segments: List[dict] = []
            full_text_parts: List[str] = []

            for segment in segments_iter:
                text = segment.text.strip()
                segments.append({"start": segment.start, "end": segment.end, "text": text})
                full_text_parts.append(text)

            full_transcript = " ".join(full_text_parts).strip()
            detected_language = info.language

            logger.info(
                f"Transcription complete. Detected language: '{detected_language}' "
                f"(confidence={info.language_probability:.2f})"
            )

            if not full_transcript:
                raise RuntimeError(
                    "No speech could be detected in the uploaded video's audio track."
                )

            return full_transcript, detected_language, segments

        except Exception as exc:
            logger.exception("Speech-to-text transcription failed.")
            raise RuntimeError(f"Failed to transcribe audio: {exc}") from exc
