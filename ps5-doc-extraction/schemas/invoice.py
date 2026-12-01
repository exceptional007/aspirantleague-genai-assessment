"""Pydantic v2 models for structured invoice extraction with field-level provenance."""

from __future__ import annotations

from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ExtractedField(BaseModel, Generic[T]):
    """Wrapper around every extracted field distinguishing found vs. missing."""

    value: T | None = Field(default=None, description="Extracted value, or null if not found.")
    found: bool = Field(default=False, description="True when the field was present in the document.")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence score in [0, 1].")
    source_text: str | None = Field(
        default=None,
        description="Verbatim snippet from the document supporting this value.",
    )
    verified: bool = Field(
        default=False,
        description="True when anti-hallucination check confirmed the value in document text.",
    )


class LineItem(BaseModel):
    """A single invoice line item with per-field provenance."""

    description: ExtractedField[str] = Field(default_factory=ExtractedField)
    quantity: ExtractedField[float] = Field(default_factory=ExtractedField)
    unit_price: ExtractedField[float] = Field(default_factory=ExtractedField)
    amount: ExtractedField[float] = Field(default_factory=ExtractedField)


class InvoiceData(BaseModel):
    """Structured invoice fields."""

    invoice_number: ExtractedField[str] = Field(default_factory=ExtractedField)
    invoice_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    due_date: ExtractedField[str] = Field(default_factory=ExtractedField)
    vendor_name: ExtractedField[str] = Field(default_factory=ExtractedField)
    buyer_name: ExtractedField[str] = Field(default_factory=ExtractedField)
    currency: ExtractedField[str] = Field(default_factory=ExtractedField)
    subtotal: ExtractedField[float] = Field(default_factory=ExtractedField)
    tax: ExtractedField[float] = Field(default_factory=ExtractedField)
    total: ExtractedField[float] = Field(default_factory=ExtractedField)
    line_items: list[LineItem] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    """A failed business rule, date ambiguity, or anti-hallucination check."""

    field: str
    code: str
    message: str
    severity: Literal["warning", "error"] = "warning"


class ExtractionResponse(BaseModel):
    """Top-level response returned by POST /extract."""

    filename: str
    num_pages: int = Field(ge=1)
    extraction_method: Literal["pdf_text", "ocr"]
    invoice: InvoiceData
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    unverified_fields: list[str] = Field(default_factory=list)
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0.0, le=1.0)
