# Reasoning Challenge: Debugging and Hardening an LLM Application

When an LLM application answers user questions using external data, moving from a quick demo to something reliable is mostly about engineering discipline around retrieval, validation, and failure handling. Below is how I would diagnose and fix five common failure modes in such a system, drawing directly on the patterns I used in `ps1-rag-qa` (document Q&A) and `ps5-doc-extraction` (invoice extraction).

---

## 1. Possible Root Causes for Each Problem

### (a) Confident Wrong Answers (Hallucinations)
- **Weak or missing grounding rules:** The prompt lets the model rely on pre-trained memory instead of restricting it strictly to retrieved context.
- **No abstain / refusal path:** The app still forces the LLM to answer even when retrieval returned irrelevant chunks or nothing useful.
- **Silent conflict resolution:** Two retrieved documents contradict each other (for example, an old 2023 policy vs. a 2025 handbook in `ps1-rag-qa`), and the model picks one without warning the user.
- **Over-extrapolation:** The model infers missing values (such as guessing a missing `tax` or `due_date` on an invoice in `ps5-doc-extraction`) instead of returning `null`.

### (b) Retrieving Irrelevant Information
- **Vague or conversational queries:** Follow-up questions with pronouns like *"How soon do I submit receipts for it?"* fail vector/keyword search because *"it"* has no meaning without chat history.
- **Poor chunking:** Fixed-size character splits cut mid-sentence, or huge chunks mix multiple topics and dilute the embedding vector.
- **Single-mode retrieval blind spots:** Pure vector search can miss exact identifiers (like error code `LS-409` in `ps1-rag-qa`), while pure keyword search (BM25) misses synonyms.
- **No similarity threshold or reranker:** Top-k always returns `k` chunks even if none of them are actually relevant.

### (c) Unexpected Output Format
- **Free-text prompting for structured needs:** Asking for JSON in prose without JSON mode or schema enforcement often yields markdown code fences, trailing commentary, or renamed keys.
- **No schema validation:** The backend trusts `json.loads()` without checking field types or required keys via Pydantic.
- **Small or uncalibrated models:** Smaller local models sometimes drift from complex nested schemas when temperature > 0.

### (d) External APIs Fail or Time Out
- **Missing timeouts and retries:** A hung HTTP call to an LLM or embedding endpoint blocks the request thread indefinitely.
- **Transient rate limits / network blips:** Free-tier APIs (like Gemini) return `429` or `5xx` errors under burst traffic.
- **No circuit breaker or fallback:** Repeatedly calling a down provider wastes latency and causes cascading request failures.

### (e) Different Results for the Same Query
- **Non-deterministic sampling:** `temperature > 0` or `top_p < 1` introduces randomness on every call.
- **Unstable retrieval ordering:** Tie-breaking differences in vector indexes, updated document stores, or unseeded rerankers change the chunk order in the prompt, which shifts the LLM's answer.
- **Prompt or history drift:** Including slightly different session history or timestamps in the prompt alters the output.

---

## 2. How I Would Investigate and Debug Each

1. **Trace prompts and retrieved chunks end-to-end:** Log the exact rewritten query, retrieved chunk IDs, similarity scores, and the full prompt sent to the LLM for every failed test case. In `ps1-rag-qa`, `eval/run.py` records `cited_sources` and `confidence` per query so I can immediately see whether a bad answer was a retrieval failure or a generation failure.
2. **Inspect structured logs:** Use JSON logs (like `logs/app.jsonl` in `ps5-doc-extraction`) to filter warnings and errors (`ScannedPDFError`, `total_mismatch`, `unverified_value`, `LLMExtractionError`) and correlate them with filenames and latency.
3. **Replay a fixed test set:** Run a static golden dataset (`eval/queries.json` or `data/ground_truth/`) after every change to compare retrieval hit rate, refusal rate, and exact-match accuracy side-by-side.
4. **Check temperature, seed, and model parameters:** Verify `temperature=0.0` (or `0.1`) for extraction and Q&A, check whether the provider supports a fixed `seed`, and test if chunk order in the prompt is deterministic.
5. **Measure per-step API latency:** Time PDF parsing, embedding generation, vector/BM25 search, and LLM calls separately to pinpoint where timeouts occur.

---

## 3. Proposed Production-Ready Pipeline

```mermaid
flowchart LR
    U["User Input"] --> IV["1. Input Validation"]
    IV -->|Invalid / Too Large| E400["HTTP 400 / 413 / 415 / 422"]
    IV --> Cache{"2. Cache Hit?"}
    Cache -->|Yes| Out["Return Cached Response"]
    Cache -->|No| QR["3. Query Rewriting"]
    QR --> Ret["4. Hybrid Retrieval + Reranking"]
    Ret --> Gate{"5. Relevance >= Threshold?"}
    Gate -->|No| Abstain["Abstain / Clarify"]
    Gate -->|Yes| Prompt["6. Grounded Prompt + JSON Mode"]
    Prompt --> CB["LLM Call (Timeout + Retry + Circuit Breaker + Fallback)"]
    CB -->|Failed| Fallback["Safe Error / Fallback Response"]
    CB --> Schema["7. Pydantic Validation + Repair/Retry"]
    Schema --> Verify["8. Answer / Source Verification"]
    Verify -->|Unverified| Abstain
    Verify -->|Verified| Log["9. Structured Logging + Cache Store"]
    Log --> Out
```

Key stages in this pipeline:
- **Input validation:** Reject empty, oversized, or wrong-type inputs early before spending LLM tokens (implemented in `ps5-doc-extraction` with `413`, `415`, `422`).
- **Query rewriting:** Rewrite follow-up questions into standalone queries using recent conversation history (implemented in `ps1-rag-qa`).
- **Retrieval with reranking & relevance threshold:** Combine vector + BM25 (hybrid RRF), optionally rerank top candidates with a cross-encoder, and drop results below `SIMILARITY_THRESHOLD`.
- **Grounded prompt + structured output:** Use `temperature=0.0`, JSON mode, and Pydantic validation. If JSON parsing or schema validation fails, run one targeted repair/retry prompt.
- **Resilience:** Enforce explicit HTTP timeouts, bounded retries with backoff, a circuit breaker to stop hammering a failing API, and a fallback (e.g., cached response or clean `502`/`503` message).
- **Caching:** Cache normalized `(query, corpus_version)` or `(document_hash)` results to cut cost and latency on repeated queries.
- **Answer verification & abstain path:** Check that extracted values or claims are supported by source text (as in `ps5-doc-extraction`'s `validate_invoice` and `ps1-rag-qa`'s sufficiency gate), and abstain cleanly when unsupported.
- **Logging:** Emit structured JSON logs for every failure, refusal, and validation warning.

---

## 4. How to Validate Accuracy and Reliability

- **Golden test set:** Curate representative normal, edge, and unanswerable cases with expected sources and ground-truth values (like `eval/queries.json` in `ps1-rag-qa` and `data/ground_truth/` in `ps5-doc-extraction`).
- **Groundedness checks:** Verify that every citation or extracted value appears in the retrieved/source text (`unverified_fields` check in `ps5-doc-extraction`).
- **Format-validity rate:** Track the percentage of LLM responses that pass Pydantic schema validation on the first attempt vs. after repair.
- **Failure-injection tests:** Mock `httpx` timeouts, `500` errors, corrupt PDFs, and empty documents in `pytest` to confirm retries, error mapping, and circuit-breaker behavior.
- **Repeat-run consistency:** Run the same golden queries 3–5 times at `temperature=0.0` and measure how often the answer and citations match.
- **Human spot checks:** Manually review a sample of production logs (especially low-confidence answers and refusals) to catch subtle domain errors automated checks miss.

---

## 5. Problem-to-Solution Mapping

| Problem | Prompt Engineering | Application Logic | Retrieval Improvements | Model Selection | Other (Infra / Ops) |
| --- | --- | --- | --- | --- | --- |
| **(a) Confident wrong answers** | Strict "use only context / null if missing" rules; conflict instructions | Similarity + sufficiency gates; source-text verification; abstain path | Higher-precision chunks; deduplication | Stronger instruction-following model | Human review of flagged conflicts |
| **(b) Irrelevant retrieval** | Query-rewriting prompt for follow-ups | Relevance threshold filtering | Hybrid search (Vector + BM25), paragraph chunking, cross-encoder reranker | Better embedding model (`nomic-embed-text` / `bge`) | Clean document preprocessing (OCR when scanned) |
| **(c) Unexpected output format** | Explicit JSON schema + examples | JSON mode, Pydantic validation, repair/retry loop | N/A | Model with native JSON/structured output support | Schema versioning |
| **(d) External API failures / timeouts** | N/A | Timeouts, bounded retries, circuit breaker, fallback response | Pre-compute/store embeddings locally (ChromaDB) | Local fallback model (Ollama) if cloud free tier is down | Health checks, rate-limit queuing, alerting |
| **(e) Inconsistent results** | Avoid ambiguous instructions | `temperature=0.0`, deterministic chunk ordering, caching | Stable tie-breaking in hybrid RRF | Fixed model version / seed where supported | Pin dependency & index versions |

---

## 6. Behavior When Not Confident

The system should **never guess**. Depending on the situation, it should:
1. **Explicitly say it does not know:** Return a structured refusal (`answerable: false` in `ps1-rag-qa`) when similarity is below threshold or the sufficiency check fails.
2. **Show what sources were checked (or flag uncertainty):** In extraction (`ps5-doc-extraction`), return `null` with `found: false` in `missing_fields[]`, flag `01/02/2026` in `ambiguous_fields[]`, and surface `validation_issues[]` with lowered confidence.
3. **Ask a clarifying question:** If a user query is ambiguous or underspecified, ask them to clarify (e.g., *"Are you asking about the 2025 handbook or the 2023 archive?"*).
4. **Escalate to a human:** For high-stakes workflows (like invoice approval with `total_mismatch` or `unverified_fields`), route the flagged record to a human reviewer queue.

---

## 7. Trade-offs: Accuracy, Latency, Cost, and Complexity

- **Cross-encoder reranker (Accuracy vs. Latency):** Adding a reranker over top-20 hybrid candidates noticeably improves top-k precision, but adds ~200–800 ms of CPU/GPU latency per query.
- **Verification / sufficiency LLM calls (Accuracy vs. Cost & Latency):** Making an extra LLM call to check context sufficiency (`ps1-rag-qa`) or repair malformed JSON reduces hallucinations and format errors, but doubles LLM token cost and adds another round-trip. Deterministic checks (like `ps5-doc-extraction`'s substring and arithmetic checks) give high value at near-zero cost.
- **Caching (Latency & Cost vs. Freshness):** Caching answers cuts repeated API cost and latency to ~0 ms, but risks serving stale answers if underlying documents are updated or deleted unless cache keys include a corpus/document version hash.

---

## Key Decisions and Alternatives

1. **Deterministic verification + LLM check instead of LLM-only self-check:**
   - *Alternative:* Rely solely on asking the LLM "are you sure?"
   - *Choice:* Combine cheap deterministic checks (similarity thresholds, substring matching, arithmetic invariants) with an LLM sufficiency gate so failures are caught even if the LLM is overconfident.
2. **Hybrid retrieval (Vector + BM25 RRF) instead of pure vector search:**
   - *Alternative:* Pure dense vector search.
   - *Choice:* Hybrid RRF handles both semantic phrasing and exact codes (`LS-409`) with minimal added complexity.
3. **Structured Pydantic schemas with `found`/`verified` flags instead of raw text or flat JSON:**
   - *Alternative:* Plain text answers or flat JSON with `null` values.
   - *Choice:* Explicit `citations[]` and `ExtractedField[T]` wrappers make debugging, UI display, and automated evaluation straightforward.

---

**AI Tool Disclosure:** Google Antigravity (an AI coding assistant) generated the first version of this document.
