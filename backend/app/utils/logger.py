"""
Application logger
==================
Configures a single logger that writes to both the console and a
rotating log file (logs/app.log).

Usage
-----
    from backend.app.utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Student registered: %s", student_id)
"""

import os
import logging
from logging.handlers import RotatingFileHandler

_configured = False

LOG_DIR  = os.path.join(os.path.dirname(__file__), "../../../logs")
LOG_FILE = os.getenv("LOG_FILE", os.path.join(LOG_DIR, "app.log"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

_FORMAT = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
_DATE   = "%Y-%m-%d %H:%M:%S"


def _configure():
    global _configured
    if _configured:
        return

    os.makedirs(LOG_DIR, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter(_FORMAT, _DATE))
    root.addHandler(ch)

    # Rotating file handler (10 MB × 5 backups)
    fh = RotatingFileHandler(LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5,
                             encoding="utf-8")
    fh.setFormatter(logging.Formatter(_FORMAT, _DATE))
    root.addHandler(fh)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    _configure()
    return logging.getLogger(name)
