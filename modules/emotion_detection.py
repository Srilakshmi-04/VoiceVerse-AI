"""
modules/emotion_detection.py
==============================
Emotion detection from speech using a SpeechBrain wav2vec2 classifier
trained on IEMOCAP.
"""

from pathlib import Path
from typing import Tuple, Union

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class EmotionDetector:
    """
    Speech-emotion recognition component backed by SpeechBrain.

    Classifies the emotional tone of an audio clip and returns a label
    (e.g. Happy, Sad, Angry, Neutral) plus a confidence score.
    """

    _classifier_instance = None  # lazy-loaded, process-wide singleton

    def __init__(self) -> None:
        self.classifier = self._get_classifier()

    @classmethod
    def _get_classifier(cls):
        """
        Lazily load and cache the SpeechBrain emotion classifier so weights
        are only downloaded and loaded once per process.
        """
        if cls._classifier_instance is None:
            try:
                from speechbrain.inference.interfaces import foreign_class
            except ImportError as exc:
                raise RuntimeError(
                    "The 'speechbrain' package is not installed. "
                    "Run: pip install -r requirements.txt"
                ) from exc

            Config.SPEECHBRAIN_EMOTION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            logger.info(
                f"Loading SpeechBrain emotion model "
                f"'{Config.SPEECHBRAIN_EMOTION_MODEL}'..."
            )
            cls._classifier_instance = foreign_class(
                source=Config.SPEECHBRAIN_EMOTION_MODEL,
                pymodule_file="custom_interface.py",
                classname="CustomEncoderWav2vec2Classifier",
                savedir=str(Config.SPEECHBRAIN_EMOTION_MODELS_DIR),
            )
            logger.info("SpeechBrain emotion classifier loaded successfully.")
        return cls._classifier_instance

    def detect(self, audio_path: Union[str, Path]) -> Tuple[str, float]:
        """
        Detect the emotional tone of the given audio.

        Args:
            audio_path: Path to the audio file to analyze.

        Returns:
            A tuple of (emotion_label, confidence_score) where confidence is
            in [0.0, 1.0].

        Raises:
            FileNotFoundError: If the audio file does not exist.
            RuntimeError: If classification fails.
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Detecting emotion (SpeechBrain) for '{audio_path.name}'")

        try:
            _out_prob, score, _index, text_lab = self.classifier.classify_file(
                str(audio_path)
            )

            if isinstance(text_lab, (list, tuple)):
                label = str(text_lab[0])
            else:
                label = str(text_lab)

            if hasattr(score, "__getitem__"):
                confidence = float(score[0])
            else:
                confidence = float(score)

            confidence = max(0.0, min(1.0, confidence))
            logger.info(
                f"Emotion detected: '{label}' (confidence={confidence:.4f})"
            )
            return label, confidence

        except Exception as exc:
            logger.exception("Emotion detection failed.")
            raise RuntimeError(f"Failed to detect emotion: {exc}") from exc
