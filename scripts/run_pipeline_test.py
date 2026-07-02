"""
End-to-end pipeline verification script.

Runs every stage the Streamlit app depends on and prints a structured
pass/fail report. Used for automated smoke testing.
"""

import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402 — triggers ffmpeg bootstrap
from modules.pipeline import VideoTranslationPipeline  # noqa: E402


def verify_outputs(result) -> None:
    checks = {
        "extracted audio": result.audio_path,
        "transcript file": result.transcript_path,
        "translated text file": result.translated_text_path,
        "cloned audio": result.translated_audio_path,
        "merged video": result.translated_video_path,
    }
    for label, path in checks.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
        if Path(path).stat().st_size == 0:
            raise RuntimeError(f"Empty {label}: {path}")

    if not result.transcript.strip():
        raise RuntimeError("Transcript is empty")
    if not result.translated_text.strip():
        raise RuntimeError("Translated text is empty")
    if not result.detected_language:
        raise RuntimeError("Detected language is empty")
    if not (0.0 <= result.speaker_similarity <= 1.0):
        raise RuntimeError(f"Invalid speaker similarity: {result.speaker_similarity}")
    if not result.emotion_label:
        raise RuntimeError("Emotion label is empty")
    if not (0.0 <= result.emotion_confidence <= 1.0):
        raise RuntimeError(f"Invalid emotion confidence: {result.emotion_confidence}")


def main() -> int:
    sample_video = PROJECT_ROOT / "input" / "sample_test.mp4"
    if not sample_video.exists():
        print(f"ERROR: Sample video not found at {sample_video}")
        return 1

    print("=" * 60)
    print("VoiceVerse AI — Full Pipeline Test")
    print("=" * 60)
    print(f"Sample video : {sample_video}")
    print(f"Target lang  : Spanish (es)")
    print()

    stages_seen = []

    def on_progress(stage: str, percent: int) -> None:
        stages_seen.append((percent, stage))
        print(f"[{percent:3d}%] {stage}")

    try:
        pipeline = VideoTranslationPipeline()
        result = pipeline.run(
            sample_video,
            target_lang_code="es",
            progress_callback=on_progress,
        )
        verify_outputs(result)

        print()
        print("=" * 60)
        print("PIPELINE TEST PASSED")
        print("=" * 60)
        print(f"Job ID              : {result.job_id}")
        print(f"Detected language   : {result.detected_language}")
        print(f"Transcript          : {result.transcript[:120]}...")
        print(f"Translated text     : {result.translated_text[:120]}...")
        print(f"Speaker similarity  : {result.speaker_similarity * 100:.1f}%")
        print(f"Emotion             : {result.emotion_label} ({result.emotion_confidence * 100:.1f}%)")
        print(f"Output video        : {result.translated_video_path}")
        print(f"Downloadable audio  : {result.translated_audio_path}")
        print(f"Stages completed    : {len(stages_seen)}")
        return 0

    except Exception as exc:
        print()
        print("=" * 60)
        print("PIPELINE TEST FAILED")
        print("=" * 60)
        print(f"Error: {exc}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
