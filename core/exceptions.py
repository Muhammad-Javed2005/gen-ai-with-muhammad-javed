from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class GenAIError(Exception):
    """
    Base enterprise exception for Gen AI pipelines.
    Separates safe client-facing messages from internal diagnostic details.
    """

    message: str
    error_code: str = "GENAI_ERROR"
    status_code: int = 500
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__init__(self.message)

    def to_dict(self, request_id: str | None = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "error": {
                "code": self.error_code,
                "message": self.message,
            }
        }
        if request_id:
            payload["error"]["request_id"] = request_id
        return payload


class ConfigurationError(GenAIError):
    """Raised when required settings, keys, or models are misconfigured."""

    def __init__(self, message: str = "Service configuration error.", details: Dict[str, Any] | None = None) -> None:
        super().__init__(
            message=message,
            error_code="CONFIG_ERROR",
            status_code=500,
            details=details or {},
        )


class SecurityGuardrailError(GenAIError):
    """Raised when input/output guardrails block a request or response."""

    def __init__(self, message: str = "Request blocked by security policy.", details: Dict[str, Any] | None = None) -> None:
        super().__init__(
            message=message,
            error_code="GUARDRAIL_BLOCKED",
            status_code=400,
            details=details or {},
        )


class RateLimitExceededError(GenAIError):
    """Raised when a client exceeds allowed request/token quotas."""

    def __init__(
        self,
        message: str = "Rate limit exceeded. Please retry later.",
        retry_after_seconds: float = 60.0,
        details: Dict[str, Any] | None = None,
    ) -> None:
        merged = {"retry_after_seconds": retry_after_seconds, **(details or {})}
        super().__init__(
            message=message,
            error_code="RATE_LIMIT_EXCEEDED",
            status_code=429,
            details=merged,
        )


class ProviderError(GenAIError):
    """Raised when an upstream LLM, embedding, or vector DB call fails."""

    def __init__(self, message: str = "Upstream AI provider unavailable.", details: Dict[str, Any] | None = None) -> None:
        super().__init__(
            message=message,
            error_code="UPSTREAM_PROVIDER_ERROR",
            status_code=502,
            details=details or {},
        )


class IngestionError(GenAIError):
    """Raised when document loading, validation, or chunking fails."""

    def __init__(self, message: str = "Document ingestion failed.", details: Dict[str, Any] | None = None) -> None:
        super().__init__(
            message=message,
            error_code="INGESTION_ERROR",
            status_code=422,
            details=details or {},
        )