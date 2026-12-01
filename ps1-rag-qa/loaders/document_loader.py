"""Load and preprocess PDF and TXT documents while preserving page numbers."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from models import LoadedDocument, PageContent

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class DocumentLoadError(Exception):
    """Raised when a document cannot be read, parsed, or contains no usable text."""


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines to a single blank line
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_pdf_pages(raw_bytes: bytes, filename: str) -> list[PageContent]:
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfReadError, Exception) as exc:
        raise DocumentLoadError(f"Failed to parse PDF '{filename}': {exc}") from exc

    pages: list[PageContent] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Failed extracting page %d of %s: %s", idx, filename, exc)
            continue
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(PageContent(page_number=idx, text=cleaned))

    if not pages:
        raise DocumentLoadError(
            f"PDF '{filename}' contains no extractable text (it may be empty or scanned)."
        )
    return pages


def _extract_txt_pages(raw_bytes: bytes, filename: str) -> list[PageContent]:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise DocumentLoadError(f"Unable to decode text file '{filename}': {exc}") from exc

    # Support optional form-feed page breaks in TXT files
    raw_pages = text.split("\f")
    pages: list[PageContent] = []
    for idx, raw_page in enumerate(raw_pages, start=1):
        cleaned = clean_text(raw_page)
        if cleaned:
            pages.append(PageContent(page_number=idx, text=cleaned))

    if not pages:
        raise DocumentLoadError(f"Text file '{filename}' is empty.")
    return pages


def load_document_bytes(filename: str, raw_bytes: bytes) -> LoadedDocument:
    """Load a PDF or TXT document from raw bytes and return a LoadedDocument."""
    if not filename:
        raise DocumentLoadError("Filename must not be empty.")
    if not raw_bytes:
        raise DocumentLoadError(f"File '{filename}' is empty (0 bytes).")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type '{ext}' for '{filename}'. Allowed: .pdf, .txt"
        )

    if ext == ".pdf":
        pages = _extract_pdf_pages(raw_bytes, filename)
        file_type = "pdf"
    else:
        pages = _extract_txt_pages(raw_bytes, filename)
        file_type = "txt"

    logger.info(
        "Loaded document filename=%s file_type=%s pages=%d",
        filename,
        file_type,
        len(pages),
    )
    return LoadedDocument(filename=Path(filename).name, file_type=file_type, pages=pages)


def load_document_file(file_path: str | Path) -> LoadedDocument:
    """Load a PDF or TXT document from disk."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")
    return load_document_bytes(path.name, path.read_bytes())
