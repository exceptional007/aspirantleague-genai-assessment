# PS5: Document Understanding and Structured Extraction (`ps5-doc-extraction`)

A FastAPI service that extracts structured invoice data from PDFs using `pdfplumber` + LLM JSON mode (`Ollama`, `Gemini`, `Groq`, or offline `MOCK_LLM=1`), verifies extracted values against source text to prevent hallucinations, and validates totals, dates, and currencies.

## Project Structure

```text
ps5-doc-extraction/
├── api/            # FastAPI endpoints (POST /extract, GET /health) + OpenAPI docs
├── core/           # Settings (.env), JSON logging (logs/app.jsonl), custom exceptions
├── data/
│   ├── samples/    # 13 generated sample files (classic, right-aligned, 2-col, multipage, scanned, corrupt, txt)
│   └── ground_truth/
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   └── evaluation.md
├── eval/           # Ground-truth evaluation script (python -m eval.run)
├── extraction/     # PDF text extraction (pdfplumber + pypdf + OCR hook) & LLM extractors
├── schemas/        # Pydantic v2 InvoiceData & ExtractedField[T] schemas
├── scripts/        # Sample invoice generator (make_samples.py using reportlab + pillow)
├── services/       # InvoiceExtractionService orchestration
├── tests/          # Pytest unit and FastAPI tests
├── validation/     # Anti-hallucination & business rule validator
├── .env.example
└── requirements.txt
```

## Prerequisites

- **Python 3.11+**
- **One LLM backend** (or `MOCK_LLM=1` for offline tests):
  - Local [Ollama](https://ollama.com/) (`llama3.2:3b`), **or**
  - Google Gemini (`GEMINI_API_KEY` or `GOOGLE_API_KEY`), **or**
  - Groq (`GROQ_API_KEY`)
- *(Optional, OCR only)*: `pytesseract` + host Tesseract OCR binary when `ENABLE_OCR=1`.

## Setup

1. Create and activate a Python 3.11+ virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Configure environment variables (`core/config.py` loads `.env` and process environment variables):
   ```powershell
   copy .env.example .env
   ```
   - **Local Ollama (default in `core/config.py` and `.env.example`):** Install [Ollama](https://ollama.com/) and pull `llama3.2:3b`:
     ```powershell
     ollama pull llama3.2:3b
     ```
     Uses `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.2:3b`.
   - **Google Gemini:** Set `LLM_PROVIDER=gemini` (`GEMINI_MODEL=gemini-2.0-flash`). Reads `GEMINI_API_KEY` or falls back to `GOOGLE_API_KEY` from the system/process environment.
     - If your Gemini key is stored in Windows system environment variables, open a **new terminal** or **restart Antigravity** so the process inherits it, and leave `GEMINI_API_KEY` commented/unset in `.env` (never commit `.env`).
   - **Groq:** Set `LLM_PROVIDER=groq` (`GROQ_MODEL=llama-3.1-8b-instant` default) and `GROQ_API_KEY=<your_groq_key>`. Note: `GROQ_API_KEY` has no fallback variable name.
   - **Offline mock mode:** Set `MOCK_LLM=1` (overrides `LLM_PROVIDER` to `mock`), or set `LLM_PROVIDER=mock`.

### Missing-Key Errors, Mock Mode & Fallback Behavior

- **No silent fallback to mock:** When `MOCK_LLM=0`, the service does **not** fall back to `MockInvoiceLLM` if an API key is missing or a request fails.
- **Missing Gemini key:** `LLM_PROVIDER=gemini` without `GEMINI_API_KEY` or `GOOGLE_API_KEY` raises `LLMExtractionError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")` -> `POST /extract` returns HTTP `502`.
- **Missing or invalid Groq key:**
  - `LLM_PROVIDER=groq` with empty `GROQ_API_KEY` raises `LLMExtractionError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")` -> HTTP `502`.
  - An invalid or placeholder `GROQ_API_KEY` receives HTTP `401` from Groq and `POST /extract` returns HTTP `502` after retries.

## Running the API

Start the FastAPI server and open Swagger UI at `http://127.0.0.1:8000/docs`:

```powershell
uvicorn api.main:app --reload --port 8000
```

### Endpoints

- `GET /health` — Health check (`{"status": "ok"}`).
- `POST /extract` — Upload a PDF (`multipart/form-data` `file` field, max 5 MB default) and receive `ExtractionResponse`.
  - `200`: Extracted and validated JSON with `missing_fields`, `ambiguous_fields`, `unverified_fields`, `validation_issues`, and `overall_confidence`.
  - `413`: File exceeds `MAX_UPLOAD_BYTES`.
  - `415`: Non-PDF upload.
  - `422`: Empty, corrupt, password-protected, or scanned/image-only PDF (when `ENABLE_OCR=0`).
  - `502`: LLM extraction backend failed (e.g., missing/invalid API key, network/HTTP error, or invalid JSON/schema validation failure).

### Example Request (`POST /extract`)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/extract" `
  -F "file=@data/samples/inv_01_classic_corporate.pdf"
```

## Generating Samples, Running Tests & Evaluation

```powershell
# Regenerate 13 sample files + ground-truth JSON
python -m scripts.make_samples

# Run pytest suite
pytest -v

# Run evaluation and update docs/evaluation.md
python -m eval.run
```

## Documentation

- [Architecture](docs/architecture.md)
- [Design Decisions](docs/decisions.md)
- [Evaluation Report](docs/evaluation.md)
- [Mandatory Reasoning Challenge](../reasoning-challenge/reasoning.md)
- **Demo Video:** https://drive.google.com/file/d/1swQM389oIfvJLixzYmRVtqJbpwVQeb-P/view?usp=drivesdk&authuser=akshhatsri7843%40gmail.com *(link provided by author; permissions/contents not verified)* — see [DEMO_SCRIPT.md](../DEMO_SCRIPT.md)

## Limitations and Improvements

- **OCR requires system Tesseract:** `ENABLE_OCR=1` uses `pytesseract`, which requires `pytesseract` and the Tesseract binary installed on the host.
- **Single document type currently:** Only invoices are implemented; extending to receipts or purchase orders can be done via a document-type schema/prompt registry (see `docs/decisions.md`).
- **Mock extractor is regex-based:** `MOCK_LLM=1` validates the pipeline and rules offline, whereas unseen real-world invoice layouts require a real LLM (`MOCK_LLM=0`).

## AI Tool Disclosure

- **Development assistant:** Google Antigravity (an AI coding assistant) generated the first version of code, tests, and docs.
- **Runtime model calls:** At runtime, the service calls the configured LLM provider (`ollama`, `gemini`, `groq`, or `mock`); Gemini's runtime role is structured invoice extraction when `LLM_PROVIDER=gemini` is selected.
