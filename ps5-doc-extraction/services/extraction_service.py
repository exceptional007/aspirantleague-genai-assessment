"""Service layer coordinating PDF extraction, LLM parsing, and business validation."""

from __future__ import annotations

import logging

from pydantic import ValidationError

from core.config import Settings, get_settings
from core.exceptions import ExtractionBaseError, LLMExtractionError
from extraction.llm_extractor import BaseInvoiceLLM, get_invoice_llm
from extraction.pdf_extractor import extract_pdf_text
from schemas.invoice import ExtractionResponse, InvoiceData
from validation.invoice_validator import validate_invoice

logger = logging.getLogger(__name__)


class InvoiceExtractionService:
    """End-to-end invoice extraction pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: BaseInvoiceLLM | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm_client or get_invoice_llm(self.settings)

    def process_bytes(self, filename: str, raw_bytes: bytes) -> ExtractionResponse:
        """Extract and validate structured invoice data from uploaded PDF bytes."""
        try:
            pdf_result = extract_pdf_text(
                filename=filename,
                raw_bytes=raw_bytes,
                max_upload_bytes=self.settings.max_upload_bytes,
                min_text_chars=self.settings.min_text_chars_for_pdf,
                enable_ocr=self.settings.enable_ocr,
            )
            raw_json = self.llm.extract_invoice_json(pdf_result.text)
        except ExtractionBaseError as exc:
            logger.error(
                "Document processing failed",
                extra={"extra_data": {"filename": filename, "error_type": type(exc).__name__, "detail": str(exc)}},
            )
            raise

        try:
            invoice = InvoiceData.model_validate(raw_json)
        except ValidationError as exc:
            logger.error(
                "LLM output failed Pydantic schema validation",
                extra={"extra_data": {"filename": filename, "errors": exc.errors()}},
            )
            raise LLMExtractionError(f"Extracted JSON failed schema validation: {exc}") from exc

        (
            validated_invoice,
            missing_fields,
            ambiguous_fields,
            unverified_fields,
            issues,
            overall_confidence,
        ) = validate_invoice(invoice, pdf_result.text)

        if missing_fields or issues:
            logger.warning(
                "Incomplete or flagged invoice extraction",
                extra={
                    "extra_data": {
                        "filename": filename,
                        "missing_fields": missing_fields,
                        "ambiguous_fields": ambiguous_fields,
                        "unverified_fields": unverified_fields,
                        "issue_codes": [i.code for i in issues],
                        "overall_confidence": overall_confidence,
                    }
                },
            )

        return ExtractionResponse(
            filename=filename,
            num_pages=pdf_result.num_pages,
            extraction_method=pdf_result.extraction_method,  # type: ignore[arg-type]
            invoice=validated_invoice,
            missing_fields=missing_fields,
            ambiguous_fields=ambiguous_fields,
            unverified_fields=unverified_fields,
            validation_issues=issues,
            overall_confidence=overall_confidence,
        )
