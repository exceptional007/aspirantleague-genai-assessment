"""Tests for query rewriting, sufficiency check, conflict detection, and LLM retries."""

from unittest.mock import MagicMock, patch

import httpx
import pytest

from generation.llm_service import (
    LLMServiceError,
    MockLLMClient,
    OllamaLLMClient,
    RAGGenerator,
)
from models import ChatMessage, RetrievedChunk


def test_rewrite_query_with_history():
    gen = RAGGenerator(MockLLMClient())
    history = [
        ChatMessage(role="user", content="What is the home office equipment stipend?"),
        ChatMessage(role="assistant", content="New hires receive a $500 stipend."),
    ]
    rewritten = gen.rewrite_query("How soon do I submit receipts for it?", history)
    assert "stipend" in rewritten.lower() or "home" in rewritten.lower()


def test_conflict_detection_cites_both_sources():
    gen = RAGGenerator(MockLLMClient())
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            source_file="company_handbook.txt",
            page_number=1,
            text="Full-time employees receive 20 days of paid time off per year.",
            score=0.85,
            retrieval_method="hybrid",
        ),
        RetrievedChunk(
            chunk_id="c2",
            doc_id="d2",
            source_file="legacy_benefits_2023.pdf",
            page_number=1,
            text="Full-time employees receive 15 days of paid time off per year.",
            score=0.80,
            retrieval_method="hybrid",
        ),
    ]
    answer, conflict = gen.generate_grounded_answer("How many days of paid time off do employees receive?", chunks)
    assert conflict is True
    assert "company_handbook.txt" in answer
    assert "legacy_benefits_2023.pdf" in answer


def test_ollama_llm_retries_and_raises_on_timeout():
    client = OllamaLLMClient(
        base_url="http://localhost:11434",
        model="llama3.2:3b",
        timeout=0.5,
        max_retries=2,
    )
    mock_http = MagicMock()
    mock_http.post.side_effect = httpx.ReadTimeout("timed out")
    mock_http.__enter__.return_value = mock_http
    mock_http.__exit__.return_value = False

    with patch("generation.llm_service.httpx.Client", return_value=mock_http):
        with pytest.raises(LLMServiceError, match="failed after retries"):
            client.generate("sys", "usr")
    assert mock_http.post.call_count == 3  # 1 initial + 2 retries
