from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict


class SecretRedactingFormatter(logging.Formatter):
    """
    Formats log records as single-line JSON for log aggregators (ELK, Datadog, Loki)
    and redacts common API keys / bearer tokens before writing.
    """

    _SECRET_PATTERNS = [
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*\b"),
        re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*['\"]?[\w\-]{10,}['\"]?"),
    ]

    def _redact(self, value: str) -> str:
        redacted = value
        for pattern in self._SECRET_PATTERNS:
            redacted = pattern.sub("[REDACTED]", redacted)
        return redacted

    def format(self, record: logging.LogRecord) -> str:
        message = self._redact(record.getMessage())

        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }

        for field in ("request_id", "tenant_id", "user_id", "latency_ms", "model"):
            if hasattr(record, field):
                val = getattr(record, field)
                payload[field] = self._redact(str(val)) if isinstance(val, str) else val

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            payload["exception"] = self._redact(exc_text)

        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO", logger_name: str = "enterprise_genai") -> logging.Logger:
    """
    Idempotently configures root/app JSON logging to stdout (container-friendly).
    """
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(SecretRedactingFormatter())
        logger.addHandler(handler)
        logger.propagate = False

    return logger