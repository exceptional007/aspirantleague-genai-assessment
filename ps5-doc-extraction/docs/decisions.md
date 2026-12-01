# Design Decisions

This document explains the architectural and modeling choices in `ps5-doc-extraction`.

---

## 1. Document Type and Schema Choice

- **Chosen document type:** **Invoices**.
- **Why chosen:** Invoices have well-understood, standardized fields (`invoice_number`, `invoice_date`, `due_date`, `vendor_name`, `buyer_name`, `currency`, `subtotal`, `tax`, `total`, `line_items`) across diverse layouts (single-column, two-column, right-aligned, multi-page) and natural arithmetic invariants (`subtotal + tax == total`, `sum(line_items) == subtotal`), making validation objective and explainable.
- **Schema design (`ExtractedField[T]`):** Every scalar field and line-item attribute is wrapped as `{value, found, confidence, source_text, verified}`.
- **Alternative considered:** Flat JSON (`{"invoice_number": "INV-1", "tax": null}`).
- **Why wrapped fields were chosen:** Flat JSON blurs "not present in the document" with "extraction failed" and provides no provenance for auditing.

## 2. Handling Missing and Ambiguous Information

- **Missing fields:** The LLM prompt explicitly forbids guessing or computing missing values (`"use null and found=false if not present"`). `validation/invoice_validator.py` collects all `found=False` fields into `missing_fields[]` with `value: null` and `confidence: 0.0`.
- **Ambiguous dates:** Numeric dates such as `01/02/2026` (where both first and second numbers are `<= 12` and unequal) cannot be disambiguated between `MM/DD/YYYY` and `DD/MM/YYYY` without locale context. Rather than guessing, the validator adds the field to `ambiguous_fields[]`, caps its confidence at `0.5`, and emits an `ambiguous_date` warning.

## 3. Preventing Invented Values (Anti-Hallucination)

- **Two-layer defense:**
  1. *Prompt & decoding:* `temperature=0.0`, JSON mode, and explicit instructions to return `source_text` verbatim.
  2. *Deterministic source verification:* `validate_invoice()` normalizes whitespace and numeric formatting (e.g., `1200.00` vs `1,200.00`, currency symbols `$` -> `USD`) and verifies that every `found=True` value actually appears in the extracted PDF text. Any unverified value has `verified=False`, its confidence capped at `0.25`, and is added to `unverified_fields[]` and `validation_issues[]`.

## 4. Validation Approach (Pydantic + Business Rules)

- **Schema validation:** Pydantic v2 (`InvoiceData.model_validate`) enforces types and structure.
- **Business validation:**
  - Arithmetic: `subtotal + tax == total` (`±0.02`), `sum(line_items.amount) == subtotal`, and `quantity * unit_price == amount`.
  - Temporal: Dates must parse, and `due_date >= invoice_date`.
  - Currency: Checks against recognized ISO codes (`USD`, `EUR`, `GBP`, `INR`, `CAD`, `AUD`, `JPY`, `CHF`).
- Each failed check appends a `ValidationIssue` (`warning` or `error`) and reduces `overall_confidence`.

## 5. Handling Different Layouts

- **Approach:** `pdfplumber` extracts text with `layout=True` (preserving spatial columns and table alignment), and the LLM extracts fields semantically rather than relying on fixed X/Y coordinates.
- **Alternative considered:** Template-based coordinate/regex rules per vendor.
- **Why chosen:** Coordinate rules break whenever a vendor changes template; layout-preserving text + JSON-mode LLM generalizes across classic, right-aligned, two-column, and multi-page invoices.

## 6. OCR vs. Text Extraction

- **Normal text extraction (`pdfplumber`):** Used for digitally generated PDFs where text objects are embedded. It is fast, exact, and preserves characters without OCR noise.
- **When OCR is needed:** Scanned or image-only PDFs contain raster images with near-zero embedded text (`< 30` non-whitespace characters). By default (`ENABLE_OCR=0`), the API returns HTTP `422` stating OCR is required; when `ENABLE_OCR=1` and `pytesseract` + Tesseract are installed, `pdf_extractor.py` renders each page to an image and runs OCR.

## 7. How Accuracy Is Measured

- `python -m eval.run` runs all generated samples in `data/samples/` against `data/ground_truth/*.json` and measures:
  - **Per-field normalized exact match** across all 9 scalar fields + line-item count match.
  - **Accuracy by layout** (`classic`, `right_aligned`, `modern_two_col`, `multipage`).
  - **Missing-field and validation-issue detection** (`due_date`/`tax` missing, `ambiguous_date`, `total_mismatch`).
  - **Invalid/scanned input handling** (HTTP `422` scanned, `415` non-PDF, `422` corrupt PDF).

## 8. Extending to Multiple Document Types Later

- To support receipts, purchase orders, or contracts alongside invoices, replace the single `InvoiceData` + `EXTRACTION_SYSTEM_PROMPT` with a **Document Type Registry**:
  ```python
  DOCUMENT_REGISTRY = {
      "invoice": DocumentSpec(schema=InvoiceData, prompt=INVOICE_PROMPT, validator=validate_invoice),
      "receipt": DocumentSpec(schema=ReceiptData, prompt=RECEIPT_PROMPT, validator=validate_receipt),
  }
  ```
- `POST /extract?doc_type=invoice` (or a lightweight classifier step) can then look up the schema, prompt, and validator dynamically without changing the PDF loader, API wrapper, or logging infrastructure.
