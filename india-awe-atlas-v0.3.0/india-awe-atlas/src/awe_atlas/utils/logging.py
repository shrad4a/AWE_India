"""Central logging configuration (console + rotating file in outputs/)."""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level = os.environ.get("AWE_LOG_LEVEL", "INFO").upper()
        root = logging.getLogger("awe_atlas")
        root.setLevel(level)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
        log_dir = Path(os.environ.get("AWE_OUTPUT_DIR", "outputs")) / "logs"
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(log_dir / "awe_atlas.log", maxBytes=5_000_000, backupCount=3)
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:
            root.warning("File logging unavailable; console only")
        _CONFIGURED = True
    if not name.startswith("awe_atlas"):
        name = f"awe_atlas.{name}"
    return logging.getLogger(name)
