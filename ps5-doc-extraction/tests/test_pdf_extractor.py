"""Tests for PDF extraction, error status mapping, and scanned-PDF detection."""

import io
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from core.exceptions import (
    FileTooLargeError,
    InvalidPDFError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)
from extraction.pdf_extractor import extract_pdf_text

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_extract_valid_and_multipage_pdfs():
    res1 = extract_pdf_text(
        "inv_01_classic_corporate.pdf",
        (SAMPLES_DIR / "inv_01_classic_corporate.pdf").read_bytes(),
    )
    assert res1.num_pages == 1
    assert res1.extraction_method == "pdf_text"
    assert "INV-2026-001" in res1.text

    res10 = extract_pdf_text(
        "inv_10_multipage.pdf",
        (SAMPLES_DIR / "inv_10_multipage.pdf").read_bytes(),
    )
    assert res10.num_pages == 2
    assert "CAD Review" in res10.text


def test_scanned_image_only_pdf_raises_422():
    raw = (SAMPLES_DIR / "inv_11_scanned_image_only.pdf").read_bytes()
    with pytest.raises(ScannedPDFError, match="OCR is required"):
        extract_pdf_text("inv_11_scanned_image_only.pdf", raw, enable_ocr=False)


def test_non_pdf_raises_415():
    raw = (SAMPLES_DIR / "inv_12_not_a_pdf.txt").read_bytes()
    with pytest.raises(UnsupportedFileTypeError):
        extract_pdf_text("inv_12_not_a_pdf.txt", raw)


def test_corrupt_and_empty_pdf_raise_422():
    corrupt_raw = (SAMPLES_DIR / "inv_13_corrupt.pdf").read_bytes()
    with pytest.raises(InvalidPDFError):
        extract_pdf_text("inv_13_corrupt.pdf", corrupt_raw)

    with pytest.raises(InvalidPDFError, match="empty"):
        extract_pdf_text("empty.pdf", b"")


def test_oversized_upload_raises_413():
    raw = (SAMPLES_DIR / "inv_01_classic_corporate.pdf").read_bytes()
    with pytest.raises(FileTooLargeError):
        extract_pdf_text("inv_01_classic_corporate.pdf", raw, max_upload_bytes=100)


def test_password_protected_pdf_raises_422():
    src_reader = PdfReader(io.BytesIO((SAMPLES_DIR / "inv_01_classic_corporate.pdf").read_bytes()))
    writer = PdfWriter()
    for page in src_reader.pages:
        writer.add_page(page)
    writer.encrypt("secret123")
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(InvalidPDFError, match="password-protected"):
        extract_pdf_text("locked.pdf", buf.getvalue())
