"""
utils/logger.py
================
Centralized logging utility for VoiceVerse AI.

Provides a single `get_logger()` function that returns a fully configured
`logging.Logger`, writing simultaneously to the console and to a rotating
log file at `logs/project.log`. Every module in the project should fetch
its logger through this function so log formatting and destinations stay
consistent app-wide.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from config import Config

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Keep track of loggers we've already configured so repeated calls to
# get_logger() (e.g. on Streamlit re-runs) don't stack duplicate handlers.
_configured_loggers: dict = {}


def get_logger(name: str = "voiceverse") -> logging.Logger:
    """
    Return a configured logger instance.

    Args:
        name: Logger name — typically `__name__` of the calling module,
            which makes log lines traceable to their source file.

    Returns:
        A `logging.Logger` with both a console handler (INFO+) and a
        rotating file handler (DEBUG+) writing to `logs/project.log`.
    """
    if name in _configured_loggers:
        return _configured_loggers[name]

    Config.ensure_directories()

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # avoid duplicate lines via the root logger

    if not logger.handlers:
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        # Console handler — keeps terminal output readable.
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # Rotating file handler — full DEBUG-level history for diagnostics.
        file_handler = RotatingFileHandler(
            filename=str(Config.LOG_FILE),
            maxBytes=5 * 1024 * 1024,  # 5 MB per file
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    _configured_loggers[name] = logger
    return logger
