# Evaluation Report

- **Run timestamp:** 2026-11-30 16:54:53 UTC
- **Model configuration:** `LLM=groq:openai/gpt-oss-20b, Embeddings=sentence_transformers (all-MiniLM-L6-v2)`
- **Documents ingested:** 5 files (10 chunks stored, 0 duplicate chunks skipped)
- **Dataset:** `eval/queries.json` (14 queries)

## Evaluation Scope & Run Status

- **Recorded metrics below:** Measured from a live **Groq + SentenceTransformers** run (`groq:openai/gpt-oss-20b`, `all-MiniLM-L6-v2`) on `2026-11-30 16:54:53 UTC`.
- **Unit/integration tests (`pytest -v`):** Run offline with `MOCK_LLM=1` (`MockLLMClient` + `MockEmbedder`) and do not measure real LLM quality.
- **Gemini live evaluation (`LLM_PROVIDER=gemini`):** **Not yet run.** To run with your system `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in a newly opened terminal:
  ```powershell
  $env:MOCK_LLM="0"; $env:LLM_PROVIDER="gemini"; $env:EMBEDDING_PROVIDER="gemini"; python -m eval.run
  ```



## Retrieval Mode Comparison

| Mode | Retrieval Hit Rate | Supported Answer Rate | Unanswerable Refusal Rate | Conflict Detection |
| --- | --- | --- | --- | --- |
| `vector` | 10/10 (100.0%) | 7/10 (70.0%) | 4/4 (100.0%) | 1/1 |
| `bm25` | 10/10 (100.0%) | 7/10 (70.0%) | 4/4 (100.0%) | 1/1 |
| `hybrid` | 10/10 (100.0%) | 7/10 (70.0%) | 4/4 (100.0%) | 1/1 |

## Per-Query Breakdown (Hybrid Mode)

| ID | Category | Expected Answerable | Actual Answerable | Expected Source | Cited Sources | Hit | Confidence | Conflict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `q1_core_hours` | answerable | True | True | company_handbook.txt | company_handbook.txt, it_security_policy.txt, leafsync_product_faq.pdf | Yes | 0.8758 | False |
| `q2_stipend` | answerable | True | True | remote_work_policy.txt | remote_work_policy.txt, legacy_benefits_2023.pdf, it_security_policy.txt | Yes | 0.7359 | False |
| `q3_followup_receipts` | follow_up | True | True | remote_work_policy.txt | remote_work_policy.txt, legacy_benefits_2023.pdf, company_handbook.txt | Yes | 0.7328 | False |
| `q4_internet_reimbursement` | answerable | True | True | remote_work_policy.txt | remote_work_policy.txt, leafsync_product_faq.pdf, company_handbook.txt | Yes | 0.7277 | False |
| `q5_mfa_password` | answerable | True | True | it_security_policy.txt | it_security_policy.txt, company_handbook.txt, leafsync_product_faq.pdf | Yes | 0.7662 | False |
| `q6_incident_reporting` | answerable | True | True | it_security_policy.txt | it_security_policy.txt, remote_work_policy.txt | Yes | 0.7013 | False |
| `q7_leafsync_platforms` | answerable | True | True | leafsync_product_faq.pdf | leafsync_product_faq.pdf, company_handbook.txt, legacy_benefits_2023.pdf | Yes | 0.7932 | False |
| `q8_leafsync_error_ls409` | answerable | True | True | leafsync_product_faq.pdf | leafsync_product_faq.pdf, company_handbook.txt, it_security_policy.txt | Yes | 0.7912 | False |
| `q9_duplicate_training` | duplicate | True | True | company_handbook.txt | company_handbook.txt, it_security_policy.txt, remote_work_policy.txt | Yes | 0.8822 | False |
| `q10_conflict_pto` | conflict | True | True | company_handbook.txt | company_handbook.txt, legacy_benefits_2023.pdf, remote_work_policy.txt | Yes | 0.7364 | True |
| `q11_unanswerable_stock` | unanswerable | False | False | - | - | - | 0.2777 | False |
| `q12_unanswerable_ceo` | unanswerable | False | False | - | - | - | 0.3105 | False |
| `q13_unanswerable_cafeteria` | unanswerable | False | False | - | - | - | 0.2925 | False |
| `q14_unanswerable_pricing` | unanswerable | False | False | - | - | - | 0.3246 | False |

## Documented Failure & Edge Cases

1. **Short follow-up pronouns without explicit topic (`q3_followup_receipts`):** Asking *"How many days do I have to submit receipts for it?"* fails standalone retrieval because *"it"* has no semantic overlap with *"equipment stipend"*. Query rewriting resolves this by injecting the prior turn's topic before retrieval.
2. **Conflicting policy versions (`q10_conflict_pto`):** `company_handbook.txt` states 20 PTO days while `legacy_benefits_2023.pdf` states 15 PTO days. Naive single-chunk answering would silently pick whichever ranked #1. The conflict-aware prompt forces both sources to be cited and flags `conflict_detected: true`.
3. **Keyword vs. semantic mismatch on error codes (`q8_leafsync_error_ls409`):** Exact identifiers like `LS-409` can receive weaker dense vector scores when the model has not seen the product code, whereas BM25 matches `LS-409` directly. Hybrid RRF preserves exact-match recall while keeping semantic ranking.
4. **Near-duplicate ingestion (`q9_duplicate_training`):** The security training rule appears in both `company_handbook.txt` and `it_security_policy.txt`. Hash + similarity deduplication skips the redundant chunk at ingestion so top-k slots are not wasted on identical text.
