# PS1: Document Retrieval and Q&A (`ps1-rag-qa`)

A modular Retrieval-Augmented Generation (RAG) system built with Python 3.11+, FastAPI, ChromaDB, and BM25. It supports uploading multiple PDF and TXT documents, paragraph-aware chunking with deduplication, hybrid retrieval (Vector + BM25 RRF), conversational query rewriting, citation-grounded answers, conflict detection, and structured unanswerable refusal.

## Project Structure

```text
ps1-rag-qa/
├── api/            # FastAPI endpoints (POST /documents, POST /ask, GET /documents, DELETE /documents/{id}) + web UI
├── chunking/       # Paragraph-aware recursive splitter + normalized SHA-256 hashing
├── data/
│   └── sample_docs/# 5 fictional NovaLeaf Software & LeafSync docs (TXT + PDF)
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   └── evaluation.md
├── embeddings/     # MockEmbedder, OllamaEmbedder, GeminiEmbedder, SentenceTransformerEmbedder
├── eval/           # queries.json + python -m eval.run
├── generation/     # Query rewriting, sufficiency check, conflict-aware grounded QA (Mock, Ollama, Gemini, Groq)
├── loaders/        # PDF (pypdf) & TXT extraction with whitespace cleanup and page numbers
├── retrieval/      # Vector, BM25, and Hybrid (RRF) retrieval + similarity threshold gate
├── tests/          # Pytest unit and FastAPI integration tests
├── vectorstore/    # Persistent ChromaDB wrapper + hash/similarity deduplication
├── config.py
├── models.py
├── .env.example
└── requirements.txt
```

## Prerequisites

- **Python 3.11+**
- **One LLM + embedding backend** (or `MOCK_LLM=1` for offline tests):
  - Local [Ollama](https://ollama.com/) (`llama3.2:3b` + `nomic-embed-text`), **or**
  - Google Gemini (`GEMINI_API_KEY` or `GOOGLE_API_KEY`), **or**
  - Groq (`GROQ_API_KEY`) + `sentence_transformers` (`all-MiniLM-L6-v2`) or Ollama/Gemini embeddings.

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
3. Configure environment variables (`config.py` loads `.env` and process environment variables):
   ```powershell
   copy .env.example .env
   ```
   - **Local Ollama (default in `config.py` and `.env.example`):** Install [Ollama](https://ollama.com/) and pull a chat model + embedding model:
     ```powershell
     ollama pull llama3.2:3b
     ollama pull nomic-embed-text
     ```
     Uses `LLM_PROVIDER=ollama` (`OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.2:3b`) and `EMBEDDING_PROVIDER=ollama` (`OLLAMA_EMBED_MODEL=nomic-embed-text`).
   - **Google Gemini:** Set `LLM_PROVIDER=gemini` (`GEMINI_MODEL=gemini-2.0-flash`) and `EMBEDDING_PROVIDER=gemini` (`GEMINI_EMBED_MODEL=gemini-embedding-001`) or `EMBEDDING_PROVIDER=sentence_transformers` (`SENTENCE_TRANSFORMER_MODEL=all-MiniLM-L6-v2`).
     - Reads `GEMINI_API_KEY` or falls back to `GOOGLE_API_KEY` from the system/process environment.
     - If your Gemini key is stored in Windows system environment variables, open a **new terminal** or **restart Antigravity** so the process inherits it, and leave `GEMINI_API_KEY` commented/unset in `.env` (never commit `.env`).
   - **Groq:** Set `LLM_PROVIDER=groq` (`GROQ_MODEL=llama-3.1-8b-instant` default) and `GROQ_API_KEY=<your_groq_key>`. Note: `GROQ_API_KEY` has no fallback variable name.
   - **Offline mock mode:** Set `MOCK_LLM=1` (overrides both `LLM_PROVIDER` and `EMBEDDING_PROVIDER` to `mock`), or set `LLM_PROVIDER=mock` / `EMBEDDING_PROVIDER=mock`.

### Missing-Key Errors, Mock Mode & Fallback Behavior

- **No silent fallback to mock:** When `MOCK_LLM=0`, the pipeline does **not** fall back to `MockLLMClient` or `MockEmbedder` if a provider fails or a key is missing.
- **Missing Gemini key:**
  - `LLM_PROVIDER=gemini` without `GEMINI_API_KEY` or `GOOGLE_API_KEY` raises `LLMServiceError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")` -> `POST /ask` returns HTTP `502`.
  - `EMBEDDING_PROVIDER=gemini` without `GEMINI_API_KEY` or `GOOGLE_API_KEY` raises `EmbeddingError("GEMINI_API_KEY (or GOOGLE_API_KEY) is required when EMBEDDING_PROVIDER=gemini.")` -> `POST /documents` and `POST /ask` return HTTP `502`.
- **Missing or invalid Groq key:**
  - `LLM_PROVIDER=groq` with empty `GROQ_API_KEY` raises `LLMServiceError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")` -> HTTP `502`.
  - An invalid or placeholder `GROQ_API_KEY` receives HTTP `401` from Groq and returns HTTP `502` after retries.
- **No indexed documents:** `POST /ask` before uploading documents raises `NoDocumentsError` -> HTTP `400`.

## Running the App

Start the FastAPI server and open the minimal web UI at `http://127.0.0.1:8000`:

```powershell
uvicorn api.main:app --reload --port 8000
```

### API Endpoints

- `GET /` — Minimal HTML/JS UI for uploading documents, selecting retrieval mode, and asking questions.
- `POST /documents` — Upload one or more `.pdf` or `.txt` files.
- `GET /documents` — List indexed documents and chunk/deduplication counts.
- `DELETE /documents/{doc_id}` — Remove a document and its chunks from ChromaDB.
- `POST /ask` — Ask a question (`question`, optional `session_id`, `history`, `top_k`, `retrieval_mode`).

### Example Request (`POST /ask`)

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ask" `
  -H "Content-Type: application/json" `
  -d '{"question": "What is the home office equipment stipend?", "retrieval_mode": "hybrid"}'
```

## Running Tests & Evaluation

Run the offline pytest suite (uses `MOCK_LLM=1`):

```powershell
pytest -v
```

Run the evaluation script across `vector`, `bm25`, and `hybrid` modes (updates `docs/evaluation.md`):

```powershell
# With a real local/free model configured in .env:
python -m eval.run

# Or offline with mock mode (tests pipeline code paths only):
$env:MOCK_LLM="1"; python -m eval.run
```

## Documentation

- [Architecture](docs/architecture.md)
- [Design Decisions](docs/decisions.md)
- [Evaluation Report](docs/evaluation.md)
- [Mandatory Reasoning Challenge](../reasoning-challenge/reasoning.md)
- **Demo Video:** https://drive.google.com/file/d/1_QyrVp-lAWzQyWr7nlDsCBEB41t_JvNp/view?usp=drivesdk&authuser=akshhatsri7843%40gmail.com *(link provided by author; permissions/contents not verified)* — see [DEMO_SCRIPT.md](../DEMO_SCRIPT.md)

## Limitations and Improvements

- **Scanned PDFs:** `pypdf` extracts embedded text only; scanned image-only PDFs are rejected rather than OCR'd. Adding Tesseract or a vision OCR fallback would handle scanned documents.
- **No cross-encoder reranking:** Hybrid search uses Reciprocal Rank Fusion (`k=60`). Adding a local cross-encoder reranker (e.g., `BAAI/bge-reranker-base`) would improve top-k precision on subtle queries.
- **In-memory session history:** Conversation sessions are stored in memory in `RAGPipeline.sessions` and reset on server restart; persisting sessions in SQLite would survive restarts.
- **Single-node BM25 index:** `BM25Okapi` is built from stored chunks per query, which works well for small-to-medium document sets but should be cached or moved to a search engine for large corpora.

## AI Tool Disclosure

- **Development assistant:** Google Antigravity (an AI coding assistant) generated the first version of code, tests, and docs.
- **Runtime model calls:** At runtime, the app calls the configured LLM and embedding providers (`ollama`, `gemini`, `groq`, `sentence_transformers`, or `mock`); Gemini's runtime role is inference/embeddings when `LLM_PROVIDER=gemini` or `EMBEDDING_PROVIDER=gemini` is selected.
