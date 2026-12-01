"""Tests for PDF and TXT document loading and error handling."""

from pathlib import Path

import pytest
from fpdf import FPDF

from loaders.document_loader import DocumentLoadError, load_document_bytes, load_document_file


def _make_pdf_bytes(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 7, text)
    return bytes(pdf.output())


def test_load_txt_cleans_whitespace_and_preserves_pages():
    raw = b"Hello   world\r\n\r\n\r\nParagraph two.\fPage   two   text"
    doc = load_document_bytes("notes.txt", raw)
    assert doc.filename == "notes.txt"
    assert doc.file_type == "txt"
    assert len(doc.pages) == 2
    assert doc.pages[0].page_number == 1
    assert "Hello world\n\nParagraph two." == doc.pages[0].text
    assert doc.pages[1].page_number == 2
    assert doc.pages[1].text == "Page two text"


def test_load_pdf_preserves_page_numbers():
    pdf_bytes = _make_pdf_bytes(["First page content.", "Second page content."])
    doc = load_document_bytes("guide.pdf", pdf_bytes)
    assert doc.file_type == "pdf"
    assert len(doc.pages) == 2
    assert doc.pages[0].page_number == 1
    assert "First page content." in doc.pages[0].text
    assert doc.pages[1].page_number == 2
    assert "Second page content." in doc.pages[1].text


def test_load_empty_file_raises():
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document_bytes("empty.txt", b"")


def test_load_whitespace_only_txt_raises():
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document_bytes("blank.txt", b"   \n\t\n  ")


def test_load_unsupported_extension_raises():
    with pytest.raises(DocumentLoadError, match="Unsupported file type"):
        load_document_bytes("data.docx", b"some bytes")


def test_load_corrupted_pdf_raises():
    with pytest.raises(DocumentLoadError, match="Failed to parse PDF"):
        load_document_bytes("broken.pdf", b"%PDF-1.4 corrupted garbage")


def test_load_missing_file_raises(tmp_path: Path):
    with pytest.raises(DocumentLoadError, match="File not found"):
        load_document_file(tmp_path / "does_not_exist.txt")
