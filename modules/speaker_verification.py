"""
modules/speaker_verification.py
=================================
Speaker identity verification using Resemblyzer speaker embeddings and
cosine similarity scoring.

Compares the original speaker's reference audio against the voice-cloned
output by encoding both clips with a shared VoiceEncoder and measuring
how closely their embedding vectors align.
"""

from pathlib import Path
from typing import Union

import numpy as np

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


def cosine_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two embedding vectors.

    Args:
        embedding_a: First speaker embedding vector.
        embedding_b: Second speaker embedding vector.

    Returns:
        Cosine similarity in [-1.0, 1.0]. Values near 1.0 indicate strong
        speaker identity match.
    """
    a = np.asarray(embedding_a, dtype=np.float64).flatten()
    b = np.asarray(embedding_b, dtype=np.float64).flatten()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class SpeakerVerifier:
    """
    Speaker-verification component backed by Resemblyzer.

    Encodes both audio files into fixed-length speaker embeddings and
    returns their cosine similarity as a score in [0.0, 1.0].
    """

    _encoder_instance = None  # lazy-loaded, process-wide singleton

    def __init__(self) -> None:
        self.encoder = self._get_encoder()

    @classmethod
    def _get_encoder(cls):
        """
        Lazily load and cache the Resemblyzer VoiceEncoder so weights are
        only loaded once per process.
        """
        if cls._encoder_instance is None:
            try:
                from resemblyzer import VoiceEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "The 'resemblyzer' package is not installed. "
                    "Run: pip install -r requirements.txt"
                ) from exc

            Config.RESEMBLYZER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            logger.info("Loading Resemblyzer VoiceEncoder...")
            cls._encoder_instance = VoiceEncoder()
            logger.info("Resemblyzer VoiceEncoder loaded successfully.")
        return cls._encoder_instance

    def _embed(self, audio_path: Path) -> np.ndarray:
        """Encode one audio file into a Resemblyzer speaker embedding."""
        from resemblyzer import preprocess_wav

        wav = preprocess_wav(str(audio_path))
        return self.encoder.embed_utterance(wav)

    def compute_similarity(
        self,
        original_audio_path: Union[str, Path],
        cloned_audio_path: Union[str, Path],
    ) -> float:
        """
        Compute speaker similarity between two audio files.

        Args:
            original_audio_path: Path to the original speaker's audio.
            cloned_audio_path: Path to the voice-cloned output audio.

        Returns:
            A similarity score in [0.0, 1.0] derived from cosine similarity
            between Resemblyzer speaker embeddings.

        Raises:
            FileNotFoundError: If either audio file does not exist.
            RuntimeError: If embedding or scoring fails.
        """
        original_audio_path = Path(original_audio_path)
        cloned_audio_path = Path(cloned_audio_path)

        if not original_audio_path.exists():
            raise FileNotFoundError(f"Original audio not found: {original_audio_path}")
        if not cloned_audio_path.exists():
            raise FileNotFoundError(f"Cloned audio not found: {cloned_audio_path}")

        logger.info(
            f"Computing speaker similarity (Resemblyzer + cosine): "
            f"'{original_audio_path.name}' vs '{cloned_audio_path.name}'"
        )

        try:
            emb_original = self._embed(original_audio_path)
            emb_cloned = self._embed(cloned_audio_path)
            raw_score = cosine_similarity(emb_original, emb_cloned)
            # API contract: return a display-friendly score in [0, 1].
            score = float(np.clip(raw_score, 0.0, 1.0))
            logger.info(
                f"Speaker similarity computed: {score:.4f} "
                f"(raw cosine={raw_score:.4f})"
            )
            return score

        except Exception as exc:
            logger.exception("Speaker similarity computation failed.")
            raise RuntimeError(f"Failed to compute speaker similarity: {exc}") from exc
