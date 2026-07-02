"""
modules/translate.py
======================
Text translation module, powered by Deep Translator (Google Translate engine).

Long transcripts are automatically split into sentence-respecting chunks
since free translation backends impose a per-request character limit.
"""

import re
from typing import List

from deep_translator import GoogleTranslator

from utils.logger import get_logger

logger = get_logger(__name__)


class Translator:
    """Translates text between languages using Deep Translator."""

    # Kept comfortably under Google Translate's ~5000 character request limit.
    MAX_CHUNK_CHARS: int = 4500

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Translate `text` from `source_lang` to `target_lang`.

        Args:
            text: The text to translate.
            source_lang: ISO code of the source text's language ("auto" allowed).
            target_lang: ISO code to translate into.

        Returns:
            The translated text.

        Raises:
            RuntimeError: If translation fails.
        """
        if not text or not text.strip():
            logger.warning("Empty text passed to Translator; returning empty string.")
            return ""

        logger.info(f"Translating text from '{source_lang}' to '{target_lang}'.")

        try:
            chunks = self._chunk_text(text, self.MAX_CHUNK_CHARS)
            translator = GoogleTranslator(source=source_lang or "auto", target=target_lang)

            translated_chunks: List[str] = []
            for i, chunk in enumerate(chunks):
                logger.debug(f"Translating chunk {i + 1}/{len(chunks)} ({len(chunk)} chars)")
                translated_chunks.append(translator.translate(chunk))

            translated_text = " ".join(translated_chunks).strip()
            logger.info("Translation completed successfully.")
            return translated_text

        except Exception as exc:
            logger.exception("Translation failed.")
            raise RuntimeError(f"Failed to translate text: {exc}") from exc

    @staticmethod
    def _chunk_text(text: str, max_chars: int) -> List[str]:
        """
        Split `text` into sentence-respecting chunks no longer than
        `max_chars`, so long transcripts never exceed the translation
        API's per-request limits and sentences are never cut mid-way.
        """
        if len(text) <= max_chars:
            return [text]

        sentences = re.split(r"(?<=[.!?])\s+", text)
        chunks: List[str] = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= max_chars:
                current = f"{current} {sentence}".strip()
            else:
                if current:
                    chunks.append(current)
                current = sentence

        if current:
            chunks.append(current)

        return chunks
