from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class OutputGuardrailResult:
    """Structured result for output safety inspection."""
    is_safe: bool
    sanitized_text: str
    triggered_rules: List[str]


class OutputGuardrail:
    """
    Inspects LLM responses before returning them to clients.
    Masks PII/secrets and blocks obvious system-prompt/leakage patterns.
    """

    def __init__(self) -> None:
        # Regex patterns for PII and credential leaks
        self._pii_patterns: dict[str, re.Pattern[str]] = {
            "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
            "phone": re.compile(r"(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}"),
            "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
            "bearer_token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*\b"),
        }

        # Markers indicating internal instructions or unsafe execution dumps
        self._leak_patterns: dict[str, re.Pattern[str]] = {
            "system_prompt_leak": re.compile(
                r"(?i)(begin\s+system\s+prompt|developer\s+message:|confidential\s+system\s+instructions)"
            ),
            "sql_dump_hint": re.compile(
                r"(?i)\b(drop\s+table|alter\s+table|truncate\s+table)\b"
            ),
        }

    def inspect_and_sanitize(
        self,
        response_text: str,
        block_on_leak: bool = True,
    ) -> OutputGuardrailResult:
        """
        Masks detected PII/secrets and optionally blocks responses with leak indicators.
        """
        if not response_text or not response_text.strip():
            return OutputGuardrailResult(
                is_safe=False,
                sanitized_text="",
                triggered_rules=["empty_output"],
            )

        triggered: List[str] = []
        sanitized = response_text

        for rule_name, pattern in self._leak_patterns.items():
            if pattern.search(sanitized):
                triggered.append(rule_name)

        if block_on_leak and triggered:
            return OutputGuardrailResult(
                is_safe=False,
                sanitized_text="Response blocked by security policy.",
                triggered_rules=triggered,
            )

        for rule_name, pattern in self._pii_patterns.items():
            if pattern.search(sanitized):
                triggered.append(f"masked_{rule_name}")
                sanitized = pattern.sub(f"[{rule_name.upper()}_REDACTED]", sanitized)

        return OutputGuardrailResult(
            is_safe=True,
            sanitized_text=sanitized,
            triggered_rules=triggered,
        )


output_guardrail = OutputGuardrail()