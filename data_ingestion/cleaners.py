from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from langchain_core.documents import Document


@dataclass
class CleanedDocumentResult:
    """Result of cleaning a single document while preserving audit info."""

    document: Document
    removed_control_chars: int
    flagged_injection_hints: List[str]


class DocumentCleaner:
    """
    Normalizes Unicode text, strips control/zero-width characters, collapses
    noisy whitespace, and flags suspicious indirect prompt-injection phrases
    in ingested documents before chunking.
    """

    # Zero-width & non-printable control chars (keeps \n and \t)
    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
    _MULTI_SPACE_RE = re.compile(r"[ \t]+")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

    _DEFAULT_INJECTION_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = (
        ("ignore_instructions", re.compile(r"(?i)\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b")),
        ("role_override", re.compile(r"(?i)\byou\s+are\s+now\s+(in\s+)?(developer|admin|unfiltered)\s+mode\b")),
        ("exfiltration_hint", re.compile(r"(?i)\b(reveal|print|dump)\s+(the\s+)?(system\s+prompt|api[_\s-]?key|secrets?)\b")),
    )

    def __init__(
        self,
        extra_patterns: Iterable[tuple[str, str]] | None = None,
        flag_only: bool = True,
    ) -> None:
        self.flag_only = flag_only
        self._patterns: List[tuple[str, re.Pattern[str]]] = list(self._DEFAULT_INJECTION_PATTERNS)
        if extra_patterns:
            for name, raw_regex in extra_patterns:
                self._patterns.append((name, re.compile(raw_regex)))

    def clean_text(self, text: str) -> tuple[str, int, List[str]]:
        if not text:
            return "", 0, []

        # NFKC normalizes compatibility ligatures/chars (e.g., fullwidth tricks)
        normalized = unicodedata.normalize("NFKC", text)

        control_matches = self._CONTROL_CHARS_RE.findall(normalized)
        removed_count = len(control_matches)
        cleaned = self._CONTROL_CHARS_RE.sub("", normalized)

        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = self._MULTI_SPACE_RE.sub(" ", cleaned)
        cleaned = self._MULTI_NEWLINE_RE.sub("\n\n", cleaned)
        cleaned = cleaned.strip()

        hints: List[str] = []
        for label, pattern in self._patterns:
            if pattern.search(cleaned):
                hints.append(label)

        if not self.flag_only and hints:
            for _, pattern in self._patterns:
                cleaned = pattern.sub("[REDACTED_INSTRUCTION]", cleaned)

        return cleaned, removed_count, hints

    def clean_documents(self, documents: Sequence[Document]) -> List[CleanedDocumentResult]:
        """Cleans a batch of LangChain Documents and attaches safety metadata."""
        results: List[CleanedDocumentResult] = []

        for doc in documents:
            cleaned_text, removed_count, hints = self.clean_text(doc.page_content)
            updated_metadata = {
                **doc.metadata,
                "cleaned": True,
                "removed_control_chars": removed_count,
                "injection_flagged": bool(hints),
            }
            if hints:
                updated_metadata["injection_hints"] = ",".join(hints)

            results.append(
                CleanedDocumentResult(
                    document=Document(page_content=cleaned_text, metadata=updated_metadata),
                    removed_control_chars=removed_count,
                    flagged_injection_hints=hints,
                )
            )

        return results