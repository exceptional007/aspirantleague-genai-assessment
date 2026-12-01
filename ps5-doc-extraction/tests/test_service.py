"""Service-layer tests using MOCK_LLM=1 and mocked timeout retries."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from core.config import Settings
from core.exceptions import LLMExtractionError
from core.logging_config import setup_logging
from extraction.llm_extractor import OllamaInvoiceLLM
from services.extraction_service import InvoiceExtractionService

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_service_extracts_sample_layouts_offline(tmp_path: Path):
    log_file = tmp_path / "logs" / "app.jsonl"
    setup_logging("INFO", log_file)
    svc = InvoiceExtractionService(Settings(mock_llm=True, log_file=str(log_file)))

    for fname in (
        "inv_01_classic_corporate.pdf",
        "inv_02_minimal_right.pdf",
        "inv_03_modern_grid.pdf",
        "inv_10_multipage.pdf",
    ):
        res = svc.process_bytes(fname, (SAMPLES_DIR / fname).read_bytes())
        assert res.invoice.invoice_number.found is True
        assert res.invoice.total.found is True
        assert len(res.invoice.line_items) >= 1
        assert res.unverified_fields == []


def test_service_detects_missing_ambiguous_and_wrong_total(tmp_path: Path):
    log_file = tmp_path / "logs" / "app.jsonl"
    setup_logging("WARNING", log_file)
    svc = InvoiceExtractionService(Settings(mock_llm=True, log_file=str(log_file)))

    r_missing = svc.process_bytes(
        "inv_07_missing_fields.pdf",
        (SAMPLES_DIR / "inv_07_missing_fields.pdf").read_bytes(),
    )
    assert "due_date" in r_missing.missing_fields
    assert "tax" in r_missing.missing_fields
    assert r_missing.invoice.due_date.value is None

    r_ambig = svc.process_bytes(
        "inv_08_ambiguous_date.pdf",
        (SAMPLES_DIR / "inv_08_ambiguous_date.pdf").read_bytes(),
    )
    assert "invoice_date" in r_ambig.ambiguous_fields

    r_wrong = svc.process_bytes(
        "inv_09_wrong_total.pdf",
        (SAMPLES_DIR / "inv_09_wrong_total.pdf").read_bytes(),
    )
    assert any(i.code == "total_mismatch" for i in r_wrong.validation_issues)
    assert log_file.exists()


def test_ollama_llm_retries_and_raises_on_timeout():
    llm = OllamaInvoiceLLM(
        base_url="http://localhost:11434",
        model="llama3.2:3b",
        timeout=0.5,
        max_retries=2,
    )
    mock_http = MagicMock()
    mock_http.post.side_effect = httpx.ReadTimeout("timed out")
    mock_http.__enter__.return_value = mock_http
    mock_http.__exit__.return_value = False

    with patch("extraction.llm_extractor.httpx.Client", return_value=mock_http):
        with pytest.raises(LLMExtractionError, match="failed after retries"):
            llm.extract_invoice_json("Invoice text")
    assert mock_http.post.call_count == 3
