"""
utils/helpers.py
=================
Small, generic helper functions shared across VoiceVerse AI modules:
unique IDs, safe filenames, text file I/O, per-job output folders, and
language-code <-> language-name lookups.
"""

import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Union

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


def generate_unique_id() -> str:
    """Generate a short unique identifier used to namespace a processing job."""
    return uuid.uuid4().hex[:8]


def timestamp() -> str:
    """Return a filesystem-safe current timestamp string, e.g. 20260626_143000."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def is_valid_video_file(filename: str) -> bool:
    """Check whether a filename has one of the application's allowed video extensions."""
    return Path(filename).suffix.lower() in Config.ALLOWED_VIDEO_EXTENSIONS


def safe_filename(filename: str) -> str:
    """Strip unsafe characters from a filename, keeping it filesystem-safe on Windows/Linux/macOS."""
    name = Path(filename).stem
    ext = Path(filename).suffix
    clean_name = re.sub(r"[^A-Za-z0-9_\-]", "_", name)
    return f"{clean_name}{ext}"


def save_text_file(text: str, path: Union[str, Path]) -> Path:
    """Save a text string to disk, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text or "", encoding="utf-8")
    logger.debug(f"Saved text file: {path}")
    return path


def read_text_file(path: Union[str, Path]) -> str:
    """Read and return the contents of a text file, or '' if it doesn't exist."""
    path = Path(path)
    if not path.exists():
        logger.warning(f"Attempted to read a missing file: {path}")
        return ""
    return path.read_text(encoding="utf-8")


def get_job_dir(job_id: str) -> Path:
    """
    Return (and create) a dedicated output sub-directory for one processing
    job, so concurrent users/runs never overwrite each other's files.
    """
    job_dir = Config.OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir


def human_readable_size(num_bytes: int) -> str:
    """Convert a byte count into a human-readable string (KB/MB/GB)."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def language_name_from_code(code: str) -> str:
    """
    Map an ISO language code (e.g. 'en', 'fr') back to its human-readable
    display name using Config.SUPPORTED_LANGUAGES. Falls back to the raw
    (upper-cased) code if it isn't in the supported list — this can happen
    when Whisper detects a language outside the app's translate/clone set.
    """
    if not code:
        return "Unknown"
    for name, lang_code in Config.SUPPORTED_LANGUAGES.items():
        if lang_code == code:
            return name
    return code.upper()
