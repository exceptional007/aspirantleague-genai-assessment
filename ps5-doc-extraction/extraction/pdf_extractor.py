"""PDF text extraction using pdfplumber, with corrupt/encrypted/scanned-PDF detection."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

from core.exceptions import (
    FileTooLargeError,
    InvalidPDFError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPDF:
    """Extracted text and metadata from a PDF upload."""

    text: str
    num_pages: int
    extraction_method: str  # "pdf_text" or "ocr"


def _run_ocr_on_pdf(raw_bytes: bytes, filename: str) -> ExtractedPDF:
    """Optional OCR path using pdfplumber page rendering + pytesseract."""
    try:
        import pytesseract  # type: ignore
    except ImportError as exc:
        raise ScannedPDFError(
            f"'{filename}' appears to be a scanned/image-only PDF and OCR is required, "
            "but pytesseract is not installed."
        ) from exc

    pages_text: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            num_pages = len(pdf.pages)
            for idx, page in enumerate(pdf.pages, start=1):
                pil_img = page.to_image(resolution=200).original
                ocr_text = pytesseract.image_to_string(pil_img) or ""
                if ocr_text.strip():
                    pages_text.append(f"--- Page {idx} ---\n{ocr_text.strip()}")
    except Exception as exc:
        raise ScannedPDFError(
            f"OCR failed on scanned PDF '{filename}': {exc}"
        ) from exc

    combined = "\n\n".join(pages_text).strip()
    if not combined:
        raise ScannedPDFError(
            f"OCR could not extract readable text from '{filename}'."
        )
    return ExtractedPDF(text=combined, num_pages=num_pages, extraction_method="ocr")


def extract_pdf_text(
    filename: str,
    raw_bytes: bytes,
    max_upload_bytes: int = 5 * 1024 * 1024,
    min_text_chars: int = 30,
    enable_ocr: bool = False,
) -> ExtractedPDF:
    """Validate and extract text from a PDF byte buffer."""
    if len(raw_bytes) > max_upload_bytes:
        raise FileTooLargeError(
            f"File '{filename}' ({len(raw_bytes)} bytes) exceeds limit of {max_upload_bytes} bytes."
        )

    ext = Path(filename or "").suffix.lower()
    if ext != ".pdf":
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or 'unknown'}'. Only PDF files are accepted."
        )

    if not raw_bytes:
        raise InvalidPDFError(f"Uploaded PDF '{filename}' is empty (0 bytes).")

    if not raw_bytes.lstrip().startswith(b"%PDF"):
        raise UnsupportedFileTypeError(
            f"File '{filename}' does not have a valid %PDF header."
        )

    # Check encryption and basic PDF structure with pypdf
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            raise InvalidPDFError(
                f"PDF '{filename}' is password-protected and cannot be processed."
            )
    except InvalidPDFError:
        raise
    except Exception as exc:
        raise InvalidPDFError(f"PDF '{filename}' is corrupted or unreadable: {exc}") from exc

    # Extract text with pdfplumber
    pages_text: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            num_pages = len(pdf.pages)
            if num_pages == 0:
                raise InvalidPDFError(f"PDF '{filename}' has 0 pages.")
            for idx, page in enumerate(pdf.pages, start=1):
                page_txt = page.extract_text(layout=True) or page.extract_text() or ""
                if page_txt.strip():
                    pages_text.append(f"--- Page {idx} ---\n{page_txt.strip()}")
    except InvalidPDFError:
        raise
    except Exception as exc:
        raise InvalidPDFError(f"Failed to read PDF '{filename}' with pdfplumber: {exc}") from exc

    combined = "\n\n".join(pages_text).strip()
    non_ws_len = len("".join(combined.split()))

    if non_ws_len < min_text_chars:
        logger.warning(
            "Scanned or image-only PDF detected",
            extra={"extra_data": {"filename": filename, "non_ws_chars": non_ws_len}},
        )
        if enable_ocr:
            return _run_ocr_on_pdf(raw_bytes, filename)
        raise ScannedPDFError(
            f"PDF '{filename}' appears to be scanned or image-only "
            f"(extracted only {non_ws_len} non-whitespace characters). OCR is required."
        )

    return ExtractedPDF(text=combined, num_pages=num_pages, extraction_method="pdf_text")
