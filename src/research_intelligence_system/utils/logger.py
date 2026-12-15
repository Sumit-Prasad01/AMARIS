from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone

from src.research_intelligence_system.utils.observability import get_log_context

LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOGS_DIR, f"log_{datetime.now().strftime('%Y-%m-%d')}.log")


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with correlation IDs."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(get_log_context())
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class ContextTextFormatter(logging.Formatter):
    """Human-readable fallback formatter when LOG_FORMAT=text."""

    def format(self, record: logging.LogRecord) -> str:
        ctx = get_log_context()
        ctx_str = " ".join(f"{k}={v}" for k, v in ctx.items())
        base = super().format(record)
        return f"{base} [{ctx_str}]" if ctx_str else base


def _build_formatter() -> logging.Formatter:
    fmt = os.getenv("LOG_FORMAT", "json").strip().lower()
    if fmt == "text":
        return ContextTextFormatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    return JsonFormatter()


def _configure_root() -> None:
    root = logging.getLogger()
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    root.setLevel(level)

    if any(getattr(h, "_amaris_configured", False) for h in root.handlers):
        return

    formatter = _build_formatter()

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler._amaris_configured = True  # type: ignore[attr-defined]

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler._amaris_configured = True  # type: ignore[attr-defined]

    root.addHandler(file_handler)
    root.addHandler(stream_handler)


_configure_root()


def get_logger(name: str) -> logging.Logger:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    return logger
