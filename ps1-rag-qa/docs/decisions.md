# Design Decisions

This document explains the key engineering decisions in `ps1-rag-qa`, alternatives considered, and retrieval trade-offs.

---

## Decision 1: Paragraph-Aware Recursive Chunking (~650 chars, 100-char overlap)

- **Chosen approach:** Recursive splitting along `["\n\n", "\n", ". ", " ", ""]` with `chunk_size=650` and `chunk_overlap=100`, keeping `source_file` and `page_number` in every chunk's metadata.
- **Alternatives considered:**
  1. *Fixed-length character splitting*: Simple, but frequently cuts mid-sentence or mid-paragraph, breaking context and hurting embedding quality.
  2. *Full-page or full-document chunks*: Preserves all context, but dilutes embedding similarity when a page covers multiple topics and increases prompt token usage.
- **Why chosen:** 500–800 characters (~100–150 words) is small enough to stay focused on one policy or FAQ item, while recursive separators keep paragraphs and sentences intact. The 100-character overlap prevents facts at chunk boundaries from being split apart.

## Decision 2: Embedding Model & Offline Mock Support

- **Chosen approach:** Local `nomic-embed-text` via Ollama (or `all-MiniLM-L6-v2` via `sentence-transformers`) as the free/local default, paired with a deterministic `MockEmbedder` (`MOCK_LLM=1`) using hashed word + character trigram vectors.
- **Alternatives considered:**
  1. *Paid cloud embedding APIs (e.g., OpenAI `text-embedding-3-small`)*: High quality, but violates the zero-cost / local-first rule and requires an API key.
  2. *Random vectors in mock mode*: Easy to write, but makes offline unit tests unable to verify semantic ranking or similarity thresholds.
- **Why chosen:** Local Ollama / SentenceTransformers run for free on a developer machine without sending confidential documents to third parties, and the deterministic `MockEmbedder` lets pytest verify real cosine-similarity ordering and threshold gating completely offline.

## Decision 3: Persistent ChromaDB over In-Memory FAISS

- **Chosen approach:** `chromadb.PersistentClient` with cosine distance (`hnsw:space=cosine`) plus a lightweight `documents.json` registry.
- **Alternatives considered:**
  1. *FAISS (`IndexFlatIP`)*: Very fast for pure vector search, but lacks built-in metadata filtering and per-document deletion without rebuilding the index.
  2. *In-memory dictionary*: Zero setup, but loses all indexed documents when the server restarts.
- **Why chosen:** ChromaDB persists to disk out of the box, stores chunk text and metadata (`doc_id`, `source_file`, `page_number`, `content_hash`) together, and makes `DELETE /documents/{id}` straightforward via `where={"doc_id": doc_id}`.

## Decision 4: Hybrid Retrieval (Vector + BM25 via RRF) vs. Pure Vector Search

- **Chosen approach:** Implement `vector`, `bm25`, and `hybrid` (Reciprocal Rank Fusion, `k=60`) selectable per request (`retrieval_mode`) or via `.env`.
- **Alternatives considered:**
  1. *Pure vector search only*: Handles synonyms and paraphrasing well, but can miss exact identifiers such as error codes (`LS-409`) or policy numbers.
  2. *Pure BM25 keyword search only*: Strong on exact terms, but fails when a user phrases a question with synonyms not present in the document.
- **Why chosen:** Combining vector and BM25 rankings with RRF gives exact-match recall on codes/names while preserving semantic matching on natural-language questions, and lets `eval/run.py` directly compare all three modes.

---

## How Relevance Is Decided & How Hallucination Is Reduced

1. **Two-stage unanswerable detection:**
   - *Gate 1 (Similarity threshold):* If the top retrieved chunk's score is below `SIMILARITY_THRESHOLD` (default `0.35`), the pipeline refuses immediately (`answerable: false`) without calling the answer generator.
   - *Gate 2 (LLM sufficiency check):* Even if chunks clear the numeric threshold, the LLM is asked in a dedicated JSON step whether the retrieved context actually contains enough facts to answer the question. If `sufficient: false`, the system returns `answerable: false`.
2. **Strict grounding & citations:** The generation prompt instructs the LLM to answer *only* from the provided context and attach `[filename, p. N]` citations. Every `AskResponse` returns structured `citations[]` with `source_file`, `page_number`, `snippet`, and `score`.
3. **Conversational query rewriting:** Follow-up questions (e.g., *"How soon do I submit receipts for it?"*) are rewritten into standalone queries using recent conversation turns *before* retrieval so pronouns do not cause irrelevant matches.

## Causes of Wrong Retrieval

- **Pronouns / missing context in follow-ups:** Without query rewriting, short follow-ups retrieve unrelated chunks.
- **Lexical vs. semantic gaps:** Pure vector search can under-rank exact product codes (`LS-409`), while pure BM25 misses paraphrases.
- **Conflicting or outdated documents:** An archived policy (`legacy_benefits_2023.pdf`) can rank alongside the current handbook (`company_handbook.txt`).
- **Chunk boundary splits:** If a question spans two adjacent paragraphs, a chunk without overlap may miss half the answer.

## How Duplicates and Conflicts Are Handled

- **Deduplication at ingestion:** Before inserting into ChromaDB, each chunk is checked by (1) normalized SHA-256 `content_hash` and (2) cosine similarity against existing chunks (`DEDUP_SIMILARITY_THRESHOLD=0.92`). Near-identical passages (such as the security training rule appearing in two documents) are skipped so top-k retrieval slots are not wasted.
- **Conflict handling at generation:** The answer prompt explicitly instructs the LLM to check for contradicting numbers, dates, or rules across sources, state that a conflict exists, cite both sources, and set `conflict_detected: true` rather than silently picking one.

## How Retrieval Quality Could Be Improved

- **Cross-encoder reranking:** Retrieve top-15 candidates with hybrid search and rerank to top-4 using a cross-encoder (e.g., `BAAI/bge-reranker-base`).
- **Document recency / authority metadata:** Weight newer policy editions higher or warn when an archived document is cited.
- **Semantic / heading-aware chunking:** Split by markdown/PDF section headings so section titles stay attached to every child chunk.
