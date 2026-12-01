# Architecture

This document describes the modular architecture of `ps5-doc-extraction`.

## System Flow

```mermaid
flowchart LR
    Client["API Client / Swagger UI"] -->|POST /extract| API["FastAPI (api/main.py)"]
    API --> Service["Extraction Service (services/)"]

    subgraph PDF Validation & Text Extraction
        Service --> CheckSize{"<= 5 MB & .pdf & %PDF?"}
        CheckSize -->|No| Err413_415["HTTP 413 / 415"]
        CheckSize -->|Yes| ParsePDF["pypdf + pdfplumber (extraction/)"]
        ParsePDF -->|Corrupt / Encrypted| Err422["HTTP 422 InvalidPDFError"]
        ParsePDF -->|Text < 30 chars| Scanned{"ENABLE_OCR=1?"}
        Scanned -->|No| Err422Scan["HTTP 422 ScannedPDFError"]
        Scanned -->|Yes| OCR["pytesseract OCR Hook"]
    end

    subgraph Structured Extraction & Validation
        ParsePDF -->|Extracted Text| LLM["Invoice LLM: Ollama / Gemini / Groq / Mock (extraction/)"]
        OCR --> LLM
        LLM -->|Raw JSON| Pydantic["Pydantic v2 InvoiceData (schemas/)"]
        Pydantic --> Validator["Anti-Hallucination & Business Rules (validation/)"]
        Validator --> Response["ExtractionResponse (missing, ambiguous, unverified, issues)"]
    end

    Service -->|Warnings & Errors| Logs["JSON Logs (logs/app.jsonl)"]
```

## Module Responsibilities

| Package | Responsibility |
| --- | --- |
| `core/` | Pydantic settings (`core/config.py`), JSON file/console logging (`core/logging_config.py`), and domain exceptions (`core/exceptions.py`). |
| `schemas/` | Pydantic v2 models (`ExtractedField[T]`, `LineItem`, `InvoiceData`, `ValidationIssue`, `ExtractionResponse`). |
| `extraction/` | PDF validation & text extraction via `pdfplumber` + `pypdf` (`pdf_extractor.py`), and `BaseInvoiceLLM` implementations (`llm_extractor.py`). |
| `validation/` | Anti-hallucination source-text verification, missing/ambiguous field detection, date parsing/ordering, currency check, and arithmetic validation (`invoice_validator.py`). |
| `services/` | End-to-end orchestration and structured logging of incomplete or failed extractions (`extraction_service.py`). |
| `api/` | FastAPI endpoints (`POST /extract`, `GET /health`) with OpenAPI documentation and HTTP error mapping (`main.py`). |
| `scripts/` | Synthetic invoice PDF + ground-truth generator (`make_samples.py`). |
| `eval/` | Ground-truth evaluation script (`run.py`) writing metrics to `docs/evaluation.md`. |
