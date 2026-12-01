"""Shared Pydantic data models for documents, chunks, retrieval, and API responses."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Extracted text for a single page of a document."""

    page_number: int = Field(ge=1)
    text: str


class LoadedDocument(BaseModel):
    """Result of loading and cleaning a PDF or TXT file."""

    doc_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    filename: str
    file_type: Literal["pdf", "txt"]
    pages: list[PageContent]
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TextChunk(BaseModel):
    """A single chunk ready for embedding and storage."""

    chunk_id: str
    doc_id: str
    source_file: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str
    content_hash: str


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever with its relevance score."""

    chunk_id: str
    doc_id: str
    source_file: str
    page_number: int
    text: str
    score: float = Field(ge=0.0, le=1.0)
    retrieval_method: str


class Citation(BaseModel):
    """Structured citation returned with an answer."""

    source_file: str
    page_number: int
    snippet: str
    score: float


class ChatMessage(BaseModel):
    """A single turn in conversation history."""

    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)
    retrieval_mode: Literal["vector", "bm25", "hybrid"] | None = Field(default=None)


class AskResponse(BaseModel):
    """Structured response for POST /ask."""

    answer: str
    answerable: bool
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[Citation] = Field(default_factory=list)
    rewritten_query: str | None = None
    retrieval_mode: str
    conflict_detected: bool = False
    session_id: str | None = None


class DocumentSummary(BaseModel):
    """Metadata summary returned by GET /documents and POST /documents."""

    doc_id: str
    filename: str
    file_type: Literal["pdf", "txt"]
    num_pages: int
    num_chunks: int
    deduplicated_chunks: int = 0
    uploaded_at: str


class UploadResponse(BaseModel):
    """Response for POST /documents."""

    documents: list[DocumentSummary]
    total_chunks_added: int
    total_duplicates_skipped: int


class DeleteResponse(BaseModel):
    """Response for DELETE /documents/{doc_id}."""

    doc_id: str
    deleted: bool
    chunks_removed: int
