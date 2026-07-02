"""
modules/voice_clone.py
========================
Voice cloning module, powered by Coqui XTTS-v2.

XTTS-v2 is a zero-shot multilingual voice-cloning model: given a short
reference clip of the original speaker plus target-language text, it
synthesizes speech that approximates the timbre of the original voice.

V1 LIMITATIONS (by design):
This is a zero-shot baseline — exactly one cloning pass, no feedback loop.
It approximates, but does not guarantee, perfect speaker-identity
preservation. Future versions close this gap with a measurable,
optimization-driven refinement step — see `modules/speaker_verification.py`
and `modules/optimizer.py`, and the "Future Scope" section of the README.
"""

from pathlib import Path
from typing import Union

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class VoiceCloner:
    """Wraps Coqui XTTS-v2 for zero-shot multilingual voice cloning."""

    _tts_instance = None  # lazy-loaded, process-wide singleton

    def __init__(self) -> None:
        self.tts = self._get_tts_engine()

    @classmethod
    def _get_tts_engine(cls):
        """
        Lazily import and load the XTTS-v2 model.

        The import of `TTS.api` is deliberately deferred to inside this
        method (rather than at module level) because it is a heavy,
        optional dependency — deferring it keeps app startup fast and lets
        the rest of the app run even before/while this dependency
        finishes installing.
        """
        if cls._tts_instance is None:
            try:
                from TTS.api import TTS  # provided by the `coqui-tts` package
            except ImportError as exc:
                raise RuntimeError(
                    "The 'coqui-tts' package is not installed. "
                    "Run: pip install -r requirements.txt"
                ) from exc

            logger.info(
                f"Loading XTTS-v2 model '{Config.XTTS_MODEL_NAME}' on "
                f"{Config.TTS_DEVICE}. On first run the model is downloaded "
                f"automatically (~2 GB) and cached for future use."
            )
            cls._tts_instance = TTS(Config.XTTS_MODEL_NAME).to(Config.TTS_DEVICE)
            logger.info("XTTS-v2 model loaded successfully.")
        return cls._tts_instance

    def clone(
        self,
        text: str,
        speaker_wav_path: Union[str, Path],
        language: str,
        output_path: Union[str, Path],
    ) -> Path:
        """
        Synthesize `text` in the target `language`, cloning the voice
        characteristics found in `speaker_wav_path`.

        Args:
            text: Translated text to synthesize.
            speaker_wav_path: Path to a reference clip of the original
                speaker's voice (the extracted original audio works well;
                a clean 10-30s clip gives the best results).
            language: Target language ISO code — must be one of XTTS-v2's
                supported languages (see Config.SUPPORTED_LANGUAGES).
            output_path: Destination path for the synthesized WAV file.

        Returns:
            Path to the generated audio file.

        Raises:
            FileNotFoundError: If the speaker reference audio is missing.
            RuntimeError: If synthesis fails.
        """
        speaker_wav_path = Path(speaker_wav_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not speaker_wav_path.exists():
            raise FileNotFoundError(f"Speaker reference audio not found: {speaker_wav_path}")
        if not text or not text.strip():
            raise RuntimeError("Cannot synthesize empty text.")

        logger.info(f"Cloning voice for {len(text)} characters of text in '{language}'.")

        try:
            self.tts.tts_to_file(
                text=text,
                speaker_wav=str(speaker_wav_path),
                language=language,
                file_path=str(output_path),
            )
            logger.info(f"Voice-cloned audio saved to: {output_path}")
            return output_path

        except Exception as exc:
            logger.exception("Voice cloning failed.")
            raise RuntimeError(f"Failed to clone voice: {exc}") from exc
