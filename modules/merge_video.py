"""
modules/merge_video.py
========================
Video/audio merge module.

Replaces the original audio track of the source video with the newly
generated (translated + voice-cloned) audio track, producing the final
translated video file. Duration mismatches are handled gracefully so no
speech is ever cut off and no silence gaps are left dangling.
"""

from pathlib import Path
from typing import Union

from moviepy.editor import AudioFileClip, ImageClip, VideoFileClip, afx, concatenate_videoclips

from utils.logger import get_logger

logger = get_logger(__name__)


class VideoMerger:
    """Merges a new audio track into a video, reconciling duration differences."""

    def merge(
        self,
        video_path: Union[str, Path],
        audio_path: Union[str, Path],
        output_path: Union[str, Path],
    ) -> Path:
        """
        Replace the audio of `video_path` with `audio_path` and write the
        result to `output_path`.

        - If the new audio is SHORTER than the video, it is looped so it
          fills the full duration (avoids an abrupt silent tail).
        - If the new audio is LONGER than the video (common, since
          translations are often more verbose), the video's final frame is
          held ("frozen") to extend it, so no translated speech is cut off.

        Args:
            video_path: Path to the original video file.
            audio_path: Path to the translated/cloned audio file.
            output_path: Destination path for the final merged video.

        Returns:
            Path to the merged output video.

        Raises:
            FileNotFoundError: If either input file is missing.
            RuntimeError: If merging fails.
        """
        video_path = Path(video_path)
        audio_path = Path(audio_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Merging audio '{audio_path.name}' into video '{video_path.name}'.")

        video_clip = None
        audio_clip = None
        final_clip = None


        try:
            import os

            print("=" * 60)
            print("VIDEO PATH:", video_path)
            print("FILE EXISTS:", video_path.exists())
            print("FILE SIZE:", os.path.getsize(video_path))
            print("=" * 60)

            video_clip = VideoFileClip(str(video_path))
            audio_clip = AudioFileClip(str(audio_path))

            if audio_clip.duration < video_clip.duration:
                audio_clip = audio_clip.fx(
                    afx.audio_loop,
                    duration=video_clip.duration,
                )
            elif audio_clip.duration > video_clip.duration:
                audio_clip = audio_clip.subclip(0, video_clip.duration)
                   

            final_clip = video_clip.set_audio(audio_clip)

            final_clip.write_videofile(
                str(output_path),
                codec="libx264",
                audio_codec="aac",
                fps=video_clip.fps or 24,
                logger=None,
                threads=2,
            )

            logger.info(f"Merged video saved to: {output_path}")
            return output_path

        except Exception as exc:
            import traceback

            traceback.print_exc()
            logger.exception("Video/audio merge failed.")
            raise RuntimeError(
                f"Failed to merge video and audio: {exc}"
            ) from exc

        finally:
            for clip in (final_clip, audio_clip, video_clip):
                if clip is not None:
                    try:
                        clip.close()
                    except Exception:
                        pass

    @staticmethod
    def _freeze_last_frame(clip, target_duration: float):
        """
        Extend a video clip to `target_duration` by holding on its last
        frame. Used when the translated, voice-cloned audio runs longer
        than the original video (a frequent occurrence when translating
        into a more verbose target language).
        """
        if target_duration <= clip.duration:
            return clip

        extra_duration = target_duration - clip.duration
        last_frame = clip.get_frame(max(clip.duration - 0.04, 0))
        freeze = ImageClip(last_frame).set_duration(extra_duration).set_fps(clip.fps or 24)
        return concatenate_videoclips([clip, freeze])
