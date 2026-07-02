"""
modules/extract_audio.py
=========================
Audio extraction module.

Pulls the audio track out of an uploaded video file and saves it as a
mono-friendly WAV file suitable for both speech-to-text (Faster-Whisper)
and voice cloning (XTTS-v2) downstream.
"""

from pathlib import Path
from typing import Union

from moviepy.editor import VideoFileClip

from utils.logger import get_logger

logger = get_logger(__name__)


class AudioExtractor:
    """Extracts audio from a video file using MoviePy (backed by FFmpeg)."""

    # 22.05 kHz is a good balance: high enough quality for Whisper and
    # XTTS-v2, low enough to keep extraction and processing fast.
    DEFAULT_SAMPLE_RATE: int = 22050

    def extract(self, video_path: Union[str, Path], output_audio_path: Union[str, Path]) -> Path:
        """
        Extract the audio track from a video file and write it to disk as WAV.

        Args:
            video_path: Path to the source video file.
            output_audio_path: Destination path for the extracted .wav file.

        Returns:
            Path to the extracted audio file.

        Raises:
            FileNotFoundError: If the video file does not exist.
            RuntimeError: If the video has no audio track or extraction fails.
        """
        video_path = Path(video_path)
        output_audio_path = Path(output_audio_path)
        output_audio_path.parent.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        logger.info(f"Extracting audio from video: {video_path}")

        clip = None
        try:
            clip = VideoFileClip(str(video_path))

            if clip.audio is None:
                raise RuntimeError("The uploaded video does not contain an audio track.")

            clip.audio.write_audiofile(
                str(output_audio_path),
                fps=self.DEFAULT_SAMPLE_RATE,
                nbytes=2,
                codec="pcm_s16le",
                logger=None,  # silence MoviePy's own progress bar; we log ourselves
            )
            logger.info(f"Audio successfully extracted to: {output_audio_path}")
            return output_audio_path

        except Exception as exc:
            logger.exception("Audio extraction failed.")
            raise RuntimeError(f"Failed to extract audio: {exc}") from exc

        finally:
            if clip is not None:
                clip.close()
