# Architecture

This document describes the modular architecture of `ps1-rag-qa`.

## System Flow

```mermaid
flowchart LR
    UI["Web UI / API Client"] -->|POST /documents| API["FastAPI (api/main.py)"]
    UI -->|POST /ask| API

    subgraph Ingestion Pipeline
        API --> Loader["Document Loader (loaders/)"]
        Loader -->|Pages + Clean Text| Chunker["Recursive Chunker (chunking/)"]
        Chunker -->|Text Chunks + Hashes| Dedup["Hash & Similarity Deduper"]
        Dedup --> Embedder["Embedder (embeddings/)"]
        Embedder --> Store["ChromaDB Persistent Store (vectorstore/)"]
    end

    subgraph Query & Generation Pipeline
        API --> Rewriter["Query Rewriter (generation/)"]
        Rewriter -->|Standalone Query| Retriever["Retriever: Vector / BM25 / Hybrid (retrieval/)"]
        Store --> Retriever
        Retriever -->|Top-k Chunks| Gate1{"Similarity >= Threshold?"}
        Gate1 -->|No| Refusal["Structured Refusal (answerable: false)"]
        Gate1 -->|Yes| Gate2{"LLM Context Sufficient?"}
        Gate2 -->|No| Refusal
        Gate2 -->|Yes| AnswerGen["Grounded & Conflict-Aware Answerer"]
        AnswerGen --> Response["AskResponse + Citations[]"]
    end
```

## Module Responsibilities

| Package | Responsibility |
| --- | --- |
| `loaders/` | Extracts and cleans text from `.pdf` (`pypdf`) and `.txt` files while preserving 1-indexed page numbers and rejecting empty or corrupted inputs. |
| `chunking/` | Splits page text recursively on paragraph, line, and sentence boundaries (~650 chars, 100-char overlap) with normalized SHA-256 content hashes. |
| `embeddings/` | Provides `MockEmbedder` (offline deterministic), `OllamaEmbedder` (`nomic-embed-text`), `GeminiEmbedder` (`gemini-embedding-001`), and `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`). |
| `vectorstore/` | Wraps persistent ChromaDB (`hnsw:space=cosine`), deduplicates exact/near-identical chunks at ingestion, and tracks uploaded documents in `documents.json`. |
| `retrieval/` | Implements `vector`, `bm25` (`rank-bm25`), and `hybrid` (Reciprocal Rank Fusion) retrieval modes plus similarity threshold gating. |
| `generation/` | Rewrites follow-up questions using conversation history, runs LLM sufficiency checks, and generates citation-grounded, conflict-aware answers via `OllamaLLMClient`, `GeminiLLMClient`, `GroqLLMClient`, or `MockLLMClient`. |
| `api/` | Exposes FastAPI endpoints (`POST /documents`, `GET /documents`, `DELETE /documents/{id}`, `POST /ask`, `GET /`) and serves the minimal HTML UI. |
| `eval/` | Runs `eval/queries.json` across all three retrieval modes and writes real metrics to `docs/evaluation.md`. |
