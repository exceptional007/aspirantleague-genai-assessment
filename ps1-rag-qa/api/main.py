"""FastAPI application exposing document management and Q&A endpoints."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse

from api.pipeline import NoDocumentsError, RAGPipeline
from config import get_settings
from embeddings.embedder import EmbeddingError
from generation.llm_service import LLMServiceError
from loaders.document_loader import DocumentLoadError
from models import (
    AskRequest,
    AskResponse,
    DeleteResponse,
    DocumentSummary,
    UploadResponse,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
_pipeline_lock = threading.Lock()


def get_pipeline(request: Request) -> RAGPipeline:
    """Return the active RAGPipeline from app state, creating it lazily and thread-safely."""
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        with _pipeline_lock:
            pipeline = getattr(request.app.state, "pipeline", None)
            if pipeline is None:
                pipeline = RAGPipeline(get_settings())
                request.app.state.pipeline = pipeline
    return pipeline


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="PS1 Document Retrieval & Q&A (RAG)",
        version="1.0.0",
        description="Modular RAG system with hybrid retrieval, citations, memory, and refusal.",
    )
    app.state.pipeline = pipeline

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>RAG Q&A API</h1><p>UI file not found.</p>")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/documents", response_model=UploadResponse, status_code=201)
    async def upload_documents(
        files: list[UploadFile] = File(...),
        rag: RAGPipeline = Depends(get_pipeline),
    ) -> UploadResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        summaries: list[DocumentSummary] = []
        total_added = 0
        total_dups = 0

        for upload in files:
            filename = upload.filename or "unnamed"
            raw_bytes = await upload.read()
            try:
                summary = rag.ingest_bytes(filename, raw_bytes)
            except DocumentLoadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except EmbeddingError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

            summaries.append(summary)
            total_added += summary.num_chunks
            total_dups += summary.deduplicated_chunks

        return UploadResponse(
            documents=summaries,
            total_chunks_added=total_added,
            total_duplicates_skipped=total_dups,
        )

    @app.get("/documents", response_model=list[DocumentSummary])
    def list_documents(rag: RAGPipeline = Depends(get_pipeline)) -> list[DocumentSummary]:
        return rag.list_documents()

    @app.delete("/documents/{doc_id}", response_model=DeleteResponse)
    def delete_document(
        doc_id: str,
        rag: RAGPipeline = Depends(get_pipeline),
    ) -> DeleteResponse:
        deleted, removed = rag.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return DeleteResponse(doc_id=doc_id, deleted=True, chunks_removed=removed)

    @app.post("/ask", response_model=AskResponse)
    def ask_question(
        payload: AskRequest,
        rag: RAGPipeline = Depends(get_pipeline),
    ) -> AskResponse:
        try:
            return rag.ask(payload)
        except NoDocumentsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (LLMServiceError, EmbeddingError) as exc:
            logger.error("Backend model failure: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
