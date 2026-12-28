from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Set

from langchain_core.documents import Document

from core.exceptions import IngestionError

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]


class SecureDocumentLoader:
    """
    Loads TXT, MD, and PDF documents safely with path-traversal checks,
    extension allowlisting, and byte-size caps before chunking.
    """

    DEFAULT_ALLOWED_EXTENSIONS: Set[str] = {".txt", ".md", ".pdf"}

    def __init__(
        self,
        base_dir: str | Path = ".",
        max_file_size_mb: float = 25.0,
        allowed_extensions: Optional[Iterable[str]] = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.max_file_size_bytes = int(max_file_size_mb * 1024 * 1024)
        exts = allowed_extensions if allowed_extensions is not None else self.DEFAULT_ALLOWED_EXTENSIONS
        self.allowed_extensions = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}

    def _validate_path(self, file_path: str | Path) -> Path:
        raw = Path(file_path)
        resolved = (self.base_dir / raw).resolve() if not raw.is_absolute() else raw.resolve()

        # Prevent path traversal / symlink escapes outside base_dir
        if resolved != self.base_dir and self.base_dir not in resolved.parents:
            raise IngestionError(
                message="File path is outside the allowed ingestion directory.",
                details={"requested_path": str(file_path)},
            )

        if not resolved.exists() or not resolved.is_file():
            raise IngestionError(
                message="Target document does not exist or is not a regular file.",
                details={"resolved_path": str(resolved)},
            )

        ext = resolved.suffix.lower()
        if ext not in self.allowed_extensions:
            raise IngestionError(
                message=f"Unsupported file extension '{ext}'.",
                details={"extension": ext, "allowed": sorted(self.allowed_extensions)},
            )

        size = resolved.stat().st_size
        if size == 0:
            raise IngestionError(message="Uploaded document is empty.", details={"file": resolved.name})
        if size > self.max_file_size_bytes:
            raise IngestionError(
                message="Document exceeds maximum allowed size.",
                details={"file": resolved.name, "size_bytes": size, "limit": self.max_file_size_bytes},
            )

        return resolved

    def _load_text(self, path: Path) -> List[Document]:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise IngestionError(
                message="Unable to decode text file as UTF-8.",
                details={"file": path.name},
            ) from exc

        cleaned = text.strip()
        if not cleaned:
            raise IngestionError(message="Text file contains no readable content.", details={"file": path.name})

        return [
            Document(
                page_content=cleaned,
                metadata={"source": path.name, "file_type": path.suffix.lower().lstrip(".")},
            )
        ]

    def _load_pdf(self, path: Path) -> List[Document]:
        if PdfReader is None:
            raise IngestionError(
                message="PDF support requires 'pypdf' to be installed.",
                details={"dependency": "pypdf"},
            )

        try:
            reader = PdfReader(str(path))
        except Exception as exc:
            raise IngestionError(
                message="Failed to parse PDF document.",
                details={"file": path.name, "error": type(exc).__name__},
            ) from exc

        docs: List[Document] = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": path.name,
                            "file_type": "pdf",
                            "page": idx,
                        },
                    )
                )

        if not docs:
            raise IngestionError(
                message="PDF has no extractable text (may be scanned; OCR required).",
                details={"file": path.name},
            )
        return docs

    def load(self, file_path: str | Path) -> List[Document]:
        """Validates and loads a single document into LangChain Document objects."""
        safe_path = self._validate_path(file_path)
        ext = safe_path.suffix.lower()

        if ext in {".txt", ".md"}:
            return self._load_text(safe_path)
        if ext == ".pdf":
            return self._load_pdf(safe_path)

        raise IngestionError(message=f"No loader registered for '{ext}'.")