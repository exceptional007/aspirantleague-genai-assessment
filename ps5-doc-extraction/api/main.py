"""FastAPI app exposing POST /extract and GET /health with OpenAPI documentation."""

from __future__ import annotations

import threading

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile

from core.config import get_settings
from core.exceptions import (
    FileTooLargeError,
    InvalidPDFError,
    LLMExtractionError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)
from core.logging_config import setup_logging
from schemas.invoice import ExtractionResponse
from services.extraction_service import InvoiceExtractionService


_service_lock = threading.Lock()


def get_service(request: Request) -> InvoiceExtractionService:
    """Return active InvoiceExtractionService from app state, creating lazily and thread-safely."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        with _service_lock:
            service = getattr(request.app.state, "service", None)
            if service is None:
                settings = get_settings()
                setup_logging(settings.log_level, settings.log_path)
                service = InvoiceExtractionService(settings=settings)
                request.app.state.service = service
    return service


def create_app(service: InvoiceExtractionService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="PS5 Invoice Document Extraction API",
        version="1.0.0",
        description=(
            "Extracts structured invoice fields from PDF uploads with field-level provenance, "
            "anti-hallucination verification, and arithmetic/date business validation."
        ),
    )
    app.state.service = service

    @app.get(
        "/health",
        summary="Health check",
        description="Returns service health status.",
    )
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/extract",
        response_model=ExtractionResponse,
        summary="Extract structured invoice fields from a PDF",
        description=(
            "Uploads a PDF invoice, extracts text with pdfplumber, runs structured LLM extraction, "
            "verifies values against source text, and validates totals, dates, and currency."
        ),
        responses={
            413: {"description": "Uploaded file exceeds MAX_UPLOAD_BYTES limit."},
            415: {"description": "Unsupported media type (non-PDF file)."},
            422: {"description": "Empty, corrupt, password-protected, or scanned/image-only PDF."},
            502: {"description": "LLM extraction backend failed or returned invalid JSON."},
        },
    )
    async def extract_invoice(
        file: UploadFile = File(..., description="PDF invoice file to extract (max 5 MB by default)."),
        svc: InvoiceExtractionService = Depends(get_service),
    ) -> ExtractionResponse:
        filename = file.filename or "unnamed.pdf"
        raw_bytes = await file.read()
        try:
            return svc.process_bytes(filename=filename, raw_bytes=raw_bytes)
        except FileTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except (InvalidPDFError, ScannedPDFError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LLMExtractionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
