# Generative AI Intern Assessment

This repository contains two end-to-end Generative AI engineering projects and a written system-reasoning analysis.

## Chosen Problems

1. **`ps1-rag-qa/` — Document Retrieval and Q&A (RAG):** Multi-file PDF/TXT ingestion, paragraph-aware chunking with hash + similarity deduplication, persistent ChromaDB + BM25 hybrid retrieval, conversational query rewriting, conflict detection, citation-grounded answers, and structured unanswerable refusal.
2. **`ps5-doc-extraction/` — Document Understanding and Structured Extraction:** FastAPI invoice extraction service using `pdfplumber` + JSON-mode LLM extraction, Pydantic v2 field-level provenance (`{value, found, confidence, source_text, verified}`), anti-hallucination verification, arithmetic/date/currency validation, and scanned/invalid PDF handling.
3. **`reasoning-challenge/` — LLM Reliability & Debugging Analysis:** Technical write-up (`reasoning.md`) diagnosing five common LLM failure modes and proposing a hardened production pipeline.

## Repository Layout

```text
.
├── .gitignore
├── DEMO_SCRIPT.md
├── README.md
├── ps1-rag-qa/
│   ├── api/
│   ├── chunking/
│   ├── data/sample_docs/
│   ├── docs/               # architecture.md, decisions.md, evaluation.md
│   ├── embeddings/
│   ├── eval/               # queries.json, run.py
│   ├── generation/
│   ├── loaders/
│   ├── retrieval/
│   ├── tests/
│   ├── vectorstore/
│   ├── .env.example
│   ├── README.md
│   └── requirements.txt
├── ps5-doc-extraction/
│   ├── api/
│   ├── core/
│   ├── data/               # samples/ (13 files) + ground_truth/
│   ├── docs/               # architecture.md, decisions.md, evaluation.md
│   ├── eval/               # run.py
│   ├── extraction/
│   ├── schemas/
│   ├── scripts/            # make_samples.py
│   ├── services/
│   ├── tests/
│   ├── validation/
│   ├── .env.example
│   ├── README.md
│   └── requirements.txt
└── reasoning-challenge/
    └── reasoning.md
```

## Prerequisites

- **Python 3.11+**
- **One LLM backend** (or `MOCK_LLM=1` for offline tests):
  - Local [Ollama](https://ollama.com/) (`llama3.2:3b`, plus `nomic-embed-text` for PS1), **or**
  - Google Gemini API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`), **or**
  - Groq API key (`GROQ_API_KEY`)
- *(Optional, PS5 OCR only)*: `pytesseract` Python package + host Tesseract OCR binary when `ENABLE_OCR=1`.

## Quick Start

Both projects load configuration from environment variables and a local `.env` file (`pydantic-settings`). Supported providers in code:

- **Local Ollama (code default):** `LLM_PROVIDER=ollama` (`OLLAMA_MODEL=llama3.2:3b`, `OLLAMA_BASE_URL=http://localhost:11434`), and for PS1 embeddings `EMBEDDING_PROVIDER=ollama` (`OLLAMA_EMBED_MODEL=nomic-embed-text`).
- **Google Gemini REST API:** `LLM_PROVIDER=gemini` (`GEMINI_MODEL=gemini-2.0-flash`), and for PS1 embeddings `EMBEDDING_PROVIDER=gemini` (`GEMINI_EMBED_MODEL=gemini-embedding-001`). Reads `GEMINI_API_KEY` or falls back to `GOOGLE_API_KEY` from the process environment.
- **Groq OpenAI-compatible API:** `LLM_PROVIDER=groq` (`GROQ_MODEL=llama-3.1-8b-instant` default, `GROQ_API_KEY=<your_groq_key>`).
- **PS1 local HuggingFace embeddings:** `EMBEDDING_PROVIDER=sentence_transformers` (`SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2`).
- **Offline mock mode:** `MOCK_LLM=1` (or `LLM_PROVIDER=mock`, and `EMBEDDING_PROVIDER=mock` in PS1) for deterministic offline tests without network calls.

> **System environment variables:** If your `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is stored in Windows system/user environment variables, open a new terminal or restart Antigravity/your IDE so the process inherits it. Leave `GEMINI_API_KEY` unset/commented in `.env` so it does not shadow your system variable with a placeholder.

### 1. `ps1-rag-qa`

```powershell
cd ps1-rag-qa
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

# Run API + Web UI at http://127.0.0.1:8000
uvicorn api.main:app --reload --port 8000
```

### 2. `ps5-doc-extraction`

```powershell
cd ps5-doc-extraction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

# Run API + Swagger UI at http://127.0.0.1:8000/docs
uvicorn api.main:app --reload --port 8000
```

## Running Tests and Evaluations

```powershell
# PS1 unit/integration tests (mocked) & evaluation
cd ps1-rag-qa
pytest -v
python -m eval.run

# PS5 unit/integration tests (mocked) & evaluation
cd ..\ps5-doc-extraction
pytest -v
python -m eval.run
```

## Documentation & Deliverable Links

- **PS1 (`ps1-rag-qa`):** [README](ps1-rag-qa/README.md) · [Architecture](ps1-rag-qa/docs/architecture.md) · [Decisions](ps1-rag-qa/docs/decisions.md) · [Evaluation](ps1-rag-qa/docs/evaluation.md)
- **PS5 (`ps5-doc-extraction`):** [README](ps5-doc-extraction/README.md) · [Architecture](ps5-doc-extraction/docs/architecture.md) · [Decisions](ps5-doc-extraction/docs/decisions.md) · [Evaluation](ps5-doc-extraction/docs/evaluation.md)
- **Mandatory Reasoning Challenge:** [reasoning.md](reasoning-challenge/reasoning.md)
- **Demo Recording Guide:** [DEMO_SCRIPT.md](DEMO_SCRIPT.md)
- **Demo Videos:**
  - **PS1 Demo Video:** https://drive.google.com/file/d/1_QyrVp-lAWzQyWr7nlDsCBEB41t_JvNp/view?usp=drivesdk&authuser=akshhatsri7843%40gmail.com *(link provided by author; permissions/contents not verified)*
  - **PS5 Demo Video:** https://drive.google.com/file/d/1swQM389oIfvJLixzYmRVtqJbpwVQeb-P/view?usp=drivesdk&authuser=akshhatsri7843%40gmail.com *(link provided by author; permissions/contents not verified)*

## Limitations

- **Evaluation status:** Recorded metrics in `ps1-rag-qa/docs/evaluation.md` (`LLM=groq:openai/gpt-oss-20b`, `Embeddings=sentence_transformers (all-MiniLM-L6-v2)`) and `ps5-doc-extraction/docs/evaluation.md` (`groq:openai/gpt-oss-20b`) reflect live **Groq** evaluation runs. Live **Gemini** evaluations (`LLM_PROVIDER=gemini`) have **not yet been run** and must be executed locally with your system `GEMINI_API_KEY`/`GOOGLE_API_KEY` if you want Gemini-measured metrics. `pytest -v` uses deterministic offline mocks (`MOCK_LLM=1`).
- `ps1-rag-qa` does not OCR scanned PDFs, and `ps5-doc-extraction` requires `ENABLE_OCR=1` plus a host Tesseract installation (`pytesseract` is not in `requirements.txt` and must be installed separately if OCR is enabled).
- Architecture diagrams are provided as Mermaid markdown in `docs/architecture.md` (PNG exports not generated).

## AI Tool Disclosure

- **Development assistant:** Google Antigravity (AI coding assistant) was used to generate the first version of code, tests, sample data, and documentation.
- **Runtime model calls:** At runtime, the applications call the configured LLM/embedding provider (`ollama`, `gemini`, `groq`, or `mock`) via HTTP APIs; Gemini's runtime role is strictly inference/embeddings when `LLM_PROVIDER=gemini` or `EMBEDDING_PROVIDER=gemini` is selected.
