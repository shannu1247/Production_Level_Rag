"""
Production logging configuration.

Supports two modes:
  - TEXT (default, for development): human-readable colored output
  - JSON (for production): structured JSON logs for log aggregation

Configuration via environment variables:
  - LOG_LEVEL: DEBUG | INFO | WARNING | ERROR (default: INFO)
  - LOG_FORMAT: text | json (default: text)

Log files:
  - app.log:   all application logs (rotation at 10 MB, 30-day retention)
  - error.log: ERROR and above only (rotation at 5 MB, 30-day retention)
"""

import os
import sys

from loguru import logger

from app.config.settings import LOG_DIR

# ============================================================
# Configuration
# ============================================================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.getenv("LOG_FORMAT", "text").lower()

# ============================================================
# Remove default loguru handler
# ============================================================

logger.remove()

# ============================================================
# Console handler (always text, for dev convenience)
# ============================================================

logger.add(
    sys.stderr,
    level=LOG_LEVEL,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    ),
    colorize=True,
)

# ============================================================
# Ensure log directory exists
# ============================================================

LOG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# File handler — app.log (all levels)
# ============================================================

if LOG_FORMAT == "json":
    logger.add(
        LOG_DIR / "app.log",
        level=LOG_LEVEL,
        rotation="10 MB",
        retention="30 days",
        serialize=True,  # JSON output
    )
else:
    logger.add(
        LOG_DIR / "app.log",
        level=LOG_LEVEL,
        rotation="10 MB",
        retention="30 days",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
            "{name}:{function}:{line} — {message}"
        ),
    )

# ============================================================
# File handler — error.log (ERROR+ only)
# ============================================================

logger.add(
    LOG_DIR / "error.log",
    level="ERROR",
    rotation="5 MB",
    retention="30 days",
    format=(
        "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
        "{name}:{function}:{line} — {message}"
    ),
)

__all__ = ["logger"]