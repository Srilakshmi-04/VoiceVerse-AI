"""
modules/pipeline.py
=====================
End-to-end orchestration of the VoiceVerse AI translation pipeline.

This module wires every individual processing stage — audio extraction,
transcription, translation, voice cloning, video merging, and the
placeholder analysis stages — into a single, UI-agnostic pipeline class.

Keeping orchestration logic here (instead of inside `app.py`) keeps the
Streamlit front-end thin and lets the exact same pipeline be reused from
a CLI script, a test suite, or a future background worker/API — without
touching any Streamlit-specific code.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from config import Config
from modules.emotion_detection import EmotionDetector
from modules.extract_audio import AudioExtractor
from modules.merge_video import VideoMerger
from modules.speaker_verification import SpeakerVerifier
from modules.speech_to_text import SpeechToText
from modules.translate import Translator
from modules.voice_clone import VoiceCloner
from utils.helpers import generate_unique_id, get_job_dir, save_text_file
from utils.logger import get_logger

logger = get_logger(__name__)

# A progress callback receives (stage_description, percent_complete).
ProgressCallback = Optional[Callable[[str, int], None]]


@dataclass
class PipelineResult:
    """Structured container for everything one pipeline run produces."""

    job_id: str
    audio_path: Path
    transcript: str
    transcript_path: Path
    detected_language: str
    translated_text: str
    translated_text_path: Path
    translated_audio_path: Path
    translated_video_path: Path
    speaker_similarity: float
    emotion_label: str
    emotion_confidence: float
    segments: List[dict] = field(default_factory=list)


class VideoTranslationPipeline:
    """
    Orchestrates the full upload -> translated-video workflow.

    Each stage is delegated to its own single-responsibility module, so
    individual stages can be swapped, tested, or upgraded (e.g. replacing
    the placeholder `SpeakerVerifier` with a real embedding model in a
    future version) without touching this class's control flow at all.
    """

    def __init__(self) -> None:
        # These wrapper objects are cheap to construct: the heavy ML
        # engines (Whisper, XTTS) lazy-load their underlying model
        # weights internally on first use, not on construction.
        self.extractor = AudioExtractor()
        self.stt_engine = SpeechToText()
        self.translator = Translator()
        self.cloner = VoiceCloner()
        self.merger = VideoMerger()
        self.verifier = SpeakerVerifier()
        self.emotion_detector = EmotionDetector()

    def run(
        self,
        video_path: Path,
        target_lang_code: str,
        progress_callback: ProgressCallback = None,
    ) -> PipelineResult:
        """
        Execute the full pipeline on a single video file.

        Args:
            video_path: Path to the uploaded source video.
            target_lang_code: ISO code of the language to translate into.
            progress_callback: Optional `callable(stage_description, percent)`
                used to report progress to a UI (e.g. a Streamlit progress bar).

        Returns:
            A populated `PipelineResult`.
        """

        def report(stage: str, percent: int) -> None:
            logger.info(f"[{percent:3d}%] {stage}")
            if progress_callback:
                progress_callback(stage, percent)

        job_id = generate_unique_id()
        job_dir = get_job_dir(job_id)
        logger.info(f"Starting pipeline run '{job_id}' for video: {video_path}")

        # 1. Extract audio ---------------------------------------------------
        report("Extracting audio from video", 5)
        audio_path = job_dir / Config.EXTRACTED_AUDIO_FILENAME
        self.extractor.extract(video_path, audio_path)

        # 2. Speech-to-text + language detection -----------------------------
        report("Transcribing speech and detecting language", 25)
        transcript, detected_language, segments = self.stt_engine.transcribe(audio_path)
        transcript_path = job_dir / Config.TRANSCRIPT_FILENAME
        save_text_file(transcript, transcript_path)

        # 3. Translate ---------------------------------------------------------
        report(f"Translating transcript to '{target_lang_code}'", 45)
        translated_text = self.translator.translate(
            transcript, source_lang=detected_language, target_lang=target_lang_code
        )
        translated_text_path = job_dir / Config.TRANSLATED_TEXT_FILENAME
        save_text_file(translated_text, translated_text_path)

        # 4. Voice clone ---------------------------------------------------------
        report("Cloning speaker voice in target language", 70)
        translated_audio_path = job_dir / Config.TRANSLATED_AUDIO_FILENAME
        self.cloner.clone(translated_text, audio_path, target_lang_code, translated_audio_path)

        # 5. Merge into final video -------------------------------------------------
        report("Merging translated audio into video", 88)
        translated_video_path = job_dir / Config.TRANSLATED_VIDEO_FILENAME
        self.merger.merge(video_path, translated_audio_path, translated_video_path)

        # 6. Speaker verification + emotion analysis -----------------------------------
        report("Scoring speaker similarity and detecting emotion", 97)
        similarity = self.verifier.compute_similarity(audio_path, translated_audio_path)
        emotion_label, emotion_conf = self.emotion_detector.detect(audio_path)

        report("Done", 100)
        logger.info(f"Pipeline run '{job_id}' completed successfully.")

        return PipelineResult(
            job_id=job_id,
            audio_path=audio_path,
            transcript=transcript,
            transcript_path=transcript_path,
            detected_language=detected_language,
            translated_text=translated_text,
            translated_text_path=translated_text_path,
            translated_audio_path=translated_audio_path,
            translated_video_path=translated_video_path,
            speaker_similarity=similarity,
            emotion_label=emotion_label,
            emotion_confidence=emotion_conf,
            segments=segments,
        )
