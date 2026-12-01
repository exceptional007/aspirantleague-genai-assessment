"""End-to-end RAG pipeline combining loading, chunking, storage, retrieval, and generation."""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from chunking.text_chunker import chunk_document
from config import Settings, get_settings
from embeddings.embedder import get_embedder
from generation.llm_service import RAGGenerator, get_llm_client
from loaders.document_loader import load_document_bytes, load_document_file
from models import (
    AskRequest,
    AskResponse,
    ChatMessage,
    Citation,
    DocumentSummary,
    LoadedDocument,
)
from retrieval.retriever import RetrievalMode, Retriever
from vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class NoDocumentsError(Exception):
    """Raised when a query is made before any documents are indexed."""


class RAGPipeline:
    """Coordinates document ingestion, conversational retrieval, and grounded answering."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = get_embedder(self.settings)
        self.store = ChromaVectorStore(
            persist_dir=self.settings.persist_path,
            embedder=self.embedder,
            dedup_similarity_threshold=self.settings.dedup_similarity_threshold,
        )
        self.retriever = Retriever(
            store=self.store,
            default_mode=self.settings.retrieval_mode,
            similarity_threshold=self.settings.similarity_threshold,
        )
        self.llm_client = get_llm_client(self.settings)
        self.generator = RAGGenerator(self.llm_client)
        self.sessions: dict[str, list[ChatMessage]] = {}

    def ingest_bytes(self, filename: str, raw_bytes: bytes) -> DocumentSummary:
        """Load, chunk, deduplicate, and store a single uploaded file."""
        doc = load_document_bytes(filename, raw_bytes)
        return self._index_loaded_document(doc)

    def ingest_file(self, file_path: str | Path) -> DocumentSummary:
        """Load, chunk, deduplicate, and store a file from disk."""
        doc = load_document_file(file_path)
        return self._index_loaded_document(doc)

    def _index_loaded_document(self, doc: LoadedDocument) -> DocumentSummary:
        chunks = chunk_document(
            doc,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return self.store.add_document(doc, chunks)

    def list_documents(self) -> list[DocumentSummary]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> tuple[bool, int]:
        return self.store.delete_document(doc_id)

    def ask(self, request: AskRequest) -> AskResponse:
        """Answer a question using conversational rewriting, retrieval, and sufficiency checks."""
        if not self.store.list_documents():
            raise NoDocumentsError(
                "No documents are currently indexed. Please upload at least one PDF or TXT file."
            )

        session_id = request.session_id or uuid4().hex[:10]
        history = list(request.history) if request.history else list(
            self.sessions.get(session_id, [])
        )

        active_mode: RetrievalMode = request.retrieval_mode or self.settings.retrieval_mode
        top_k = request.top_k or self.settings.top_k

        standalone_query = self.generator.rewrite_query(request.question, history)
        chunks = self.retriever.retrieve(standalone_query, top_k=top_k, mode=active_mode)
        top_score = max((c.score for c in chunks), default=0.0)

        # Gate 1: similarity threshold
        if not self.retriever.has_relevant_context(chunks):
            logger.info(
                "Unanswerable (below similarity threshold) query=%r top_score=%.4f",
                standalone_query,
                top_score,
            )
            return AskResponse(
                answer=(
                    "I cannot answer this question because the uploaded documents do not "
                    "contain sufficiently relevant information."
                ),
                answerable=False,
                confidence=round(top_score, 4),
                citations=[],
                rewritten_query=standalone_query if history else None,
                retrieval_mode=active_mode,
                conflict_detected=False,
                session_id=session_id,
            )

        # Filter to chunks that clear a minimal floor so weak noise is not cited
        relevant_chunks = [
            c for c in chunks if c.score >= max(0.15, self.settings.similarity_threshold * 0.5)
        ] or chunks[:1]

        # Gate 2: LLM sufficiency check
        sufficient, reason = self.generator.check_context_sufficiency(
            standalone_query, relevant_chunks
        )
        if not sufficient:
            logger.info(
                "Unanswerable (LLM sufficiency=false) query=%r reason=%r",
                standalone_query,
                reason,
            )
            return AskResponse(
                answer=(
                    "I cannot answer this question reliably from the uploaded documents. "
                    f"Reason: {reason}"
                ),
                answerable=False,
                confidence=round(top_score * 0.5, 4),
                citations=[],
                rewritten_query=standalone_query if history else None,
                retrieval_mode=active_mode,
                conflict_detected=False,
                session_id=session_id,
            )

        answer_text, conflict_detected = self.generator.generate_grounded_answer(
            standalone_query, relevant_chunks
        )

        citations = [
            Citation(
                source_file=c.source_file,
                page_number=c.page_number,
                snippet=(c.text[:220] + "...") if len(c.text) > 220 else c.text,
                score=c.score,
            )
            for c in relevant_chunks
        ]

        # Update session memory
        updated_history = history + [
            ChatMessage(role="user", content=request.question),
            ChatMessage(role="assistant", content=answer_text),
        ]
        self.sessions[session_id] = updated_history[-10:]

        return AskResponse(
            answer=answer_text,
            answerable=True,
            confidence=round(top_score, 4),
            citations=citations,
            rewritten_query=standalone_query if history else None,
            retrieval_mode=active_mode,
            conflict_detected=conflict_detected,
            session_id=session_id,
        )
