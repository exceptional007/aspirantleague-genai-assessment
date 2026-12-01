# Evaluation Report

- **Run timestamp:** 2026-11-30 17:18:09 UTC
- **Model configuration:** `groq:openai/gpt-oss-20b`
- **Samples evaluated:** 10 invoice PDFs + 3 scanned/invalid inputs

## Evaluation Scope & Run Status

- **Recorded metrics below:** Measured from a live **Groq** run (`groq:openai/gpt-oss-20b`) on `2026-11-30 17:18:09 UTC`.
- **Unit/integration tests (`pytest -v`):** Run offline with `MOCK_LLM=1` (`MockInvoiceLLM`, regex-based) and do not measure real LLM accuracy.
- **Gemini live evaluation (`LLM_PROVIDER=gemini`):** **Not yet run.** To run with your system `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in a newly opened terminal:
  ```powershell
  $env:MOCK_LLM="0"; $env:LLM_PROVIDER="gemini"; python -m eval.run
  ```



## Per-Field Accuracy (Normalized Exact Match)

| Field | Correct | Total | Accuracy |
| --- | --- | --- | --- |
| `invoice_number` | 10 | 10 | 100.0% |
| `invoice_date` | 10 | 10 | 100.0% |
| `due_date` | 10 | 10 | 100.0% |
| `vendor_name` | 10 | 10 | 100.0% |
| `buyer_name` | 10 | 10 | 100.0% |
| `currency` | 10 | 10 | 100.0% |
| `subtotal` | 10 | 10 | 100.0% |
| `tax` | 10 | 10 | 100.0% |
| `total` | 10 | 10 | 100.0% |
| `line_items` (count match) | 10 | 10 | 100.0% |

## Accuracy by Layout

| Layout | Invoices | Scalar Fields Exact | Accuracy |
| --- | --- | --- | --- |
| `classic` | 5 | 45/45 | 100.0% |
| `modern_two_col` | 2 | 18/18 | 100.0% |
| `multipage` | 1 | 9/9 | 100.0% |
| `right_aligned` | 2 | 18/18 | 100.0% |

## Per-Invoice Results

| File | Layout | Scalar Match | Line Items | Missing Check | Issue Check | Detected Issues | Confidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `inv_01_classic_corporate.pdf` | classic | 9/9 | 2/2 | True | True | - | 1.0 |
| `inv_02_minimal_right.pdf` | right_aligned | 9/9 | 1/1 | True | True | - | 1.0 |
| `inv_03_modern_grid.pdf` | modern_two_col | 9/9 | 1/1 | True | True | - | 1.0 |
| `inv_04_freelancer_eur.pdf` | right_aligned | 9/9 | 1/1 | True | True | - | 1.0 |
| `inv_05_uk_consulting_gbp.pdf` | classic | 9/9 | 1/1 | True | True | - | 1.0 |
| `inv_06_india_saas_inr.pdf` | modern_two_col | 9/9 | 1/1 | True | True | - | 1.0 |
| `inv_07_missing_fields.pdf` | classic | 9/9 | 1/1 | True | True | - | 0.7778 |
| `inv_08_ambiguous_date.pdf` | classic | 9/9 | 1/1 | True | True | ambiguous_date | 0.9044 |
| `inv_09_wrong_total.pdf` | classic | 9/9 | 1/1 | True | True | total_mismatch | 0.8422 |
| `inv_10_multipage.pdf` | multipage | 9/9 | 3/3 | True | True | - | 1.0 |

## Scanned & Invalid Input Handling

| File | Case | Expected HTTP | Actual HTTP | Exception | Passed |
| --- | --- | --- | --- | --- | --- |
| `inv_11_scanned_image_only.pdf` | scanned_image_only | 422 | 422 | `ScannedPDFError` | True |
| `inv_12_not_a_pdf.txt` | non_pdf | 415 | 415 | `UnsupportedFileTypeError` | True |
| `inv_13_corrupt.pdf` | corrupt_pdf | 422 | 422 | `InvalidPDFError` | True |

## Known Limitations

- **Scanned PDFs require Tesseract:** Without `ENABLE_OCR=1` and a local Tesseract binary, image-only PDFs return HTTP `422` rather than falling back to OCR.
- **Mock extractor uses regex patterns:** Under `MOCK_LLM=1`, layout variations outside the regex rules (e.g., multi-line item descriptions) would need a real LLM.
- **Ambiguous numeric dates:** Dates like `01/02/2026` are flagged in `ambiguous_fields` rather than guessed, so downstream accounting systems must confirm locale.
