"""Evaluation runner comparing extracted invoices against ground-truth JSON.

Usage:
    python -m eval.run
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from core.config import Settings
from core.exceptions import (
    FileTooLargeError,
    InvalidPDFError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)
from core.logging_config import setup_logging
from services.extraction_service import InvoiceExtractionService
from validation.invoice_validator import SCALAR_FIELDS

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "data" / "samples"
GT_DIR = ROOT_DIR / "data" / "ground_truth"
EVAL_DOC_PATH = ROOT_DIR / "docs" / "evaluation.md"


def _norm(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return f"{float(val):.2f}"
    return re.sub(r"\s+", " ", str(val).strip().lower())


def _status_for_exc(exc: Exception) -> int:
    if isinstance(exc, FileTooLargeError):
        return 413
    if isinstance(exc, UnsupportedFileTypeError):
        return 415
    if isinstance(exc, (InvalidPDFError, ScannedPDFError)):
        return 422
    return 500


def run_evaluation() -> dict:
    """Evaluate all sample files against ground-truth JSON."""
    settings = Settings()
    setup_logging(settings.log_level, settings.log_path)
    service = InvoiceExtractionService(settings=settings)

    gt_files = sorted(GT_DIR.glob("*.json"))
    field_correct = {f: 0 for f in SCALAR_FIELDS}
    field_total = {f: 0 for f in SCALAR_FIELDS}
    line_item_count_correct = 0
    valid_invoice_count = 0

    layout_stats: dict[str, dict[str, int]] = {}
    sample_rows: list[dict] = []
    invalid_handling_rows: list[dict] = []

    for gt_path in gt_files:
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        fname = gt["filename"]
        sample_path = SAMPLES_DIR / fname
        raw_bytes = sample_path.read_bytes()
        expected_status = gt["expected_status"]
        layout = gt.get("layout", "unknown")

        if expected_status != 200:
            actual_status = 200
            err_type = "None"
            try:
                service.process_bytes(fname, raw_bytes)
            except Exception as exc:
                actual_status = _status_for_exc(exc)
                err_type = type(exc).__name__
            invalid_handling_rows.append(
                {
                    "filename": fname,
                    "case": layout,
                    "expected_status": expected_status,
                    "actual_status": actual_status,
                    "error_type": err_type,
                    "passed": actual_status == expected_status,
                }
            )
            continue

        valid_invoice_count += 1
        layout_stats.setdefault(layout, {"total": 0, "exact_fields": 0, "possible_fields": 0})
        layout_stats[layout]["total"] += 1

        res = service.process_bytes(fname, raw_bytes)
        inv = res.invoice
        matched_fields = 0

        for f in SCALAR_FIELDS:
            field_total[f] += 1
            layout_stats[layout]["possible_fields"] += 1
            pred_val = getattr(inv, f).value
            gt_val = gt.get(f)
            if _norm(pred_val) == _norm(gt_val):
                field_correct[f] += 1
                layout_stats[layout]["exact_fields"] += 1
                matched_fields += 1

        gt_items = len(gt.get("line_items", []))
        pred_items = len(inv.line_items)
        if gt_items == pred_items:
            line_item_count_correct += 1

        expected_missing = set(gt.get("expected_missing", []))
        missing_ok = expected_missing.issubset(set(res.missing_fields))

        expected_codes = set(gt.get("expected_issue_codes", []))
        actual_codes = {i.code for i in res.validation_issues}
        issues_ok = expected_codes.issubset(actual_codes)

        sample_rows.append(
            {
                "filename": fname,
                "layout": layout,
                "matched": f"{matched_fields}/{len(SCALAR_FIELDS)}",
                "line_items": f"{pred_items}/{gt_items}",
                "missing_ok": missing_ok,
                "issues_ok": issues_ok,
                "issues": sorted(actual_codes),
                "confidence": res.overall_confidence,
            }
        )

    is_mock = settings.effective_llm_provider == "mock"
    if is_mock:
        model_desc = "MOCK_LLM=1 (MockInvoiceLLM, offline deterministic)"
    else:
        llm_model_name = {
            "ollama": settings.ollama_model,
            "gemini": settings.gemini_model,
            "groq": settings.groq_model,
        }.get(settings.effective_llm_provider, "unknown")
        model_desc = f"{settings.effective_llm_provider}:{llm_model_name}"

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_info": model_desc,
        "is_mock": is_mock,
        "valid_invoices": valid_invoice_count,
        "invalid_cases": len(invalid_handling_rows),
        "field_correct": field_correct,
        "field_total": field_total,
        "line_item_count_correct": line_item_count_correct,
        "layout_stats": layout_stats,
        "samples": sample_rows,
        "invalid_rows": invalid_handling_rows,
    }


def write_evaluation_markdown(report: dict, output_path: Path = EVAL_DOC_PATH) -> None:
    """Write real evaluation metrics to docs/evaluation.md."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mock_note = (
        "> **Note:** This run executed with `MOCK_LLM=1` (offline deterministic mock). "
        "Mock results verify PDF parsing, schema mapping, anti-hallucination, and business validation "
        "code paths, NOT real LLM extraction accuracy on unseen layouts. Re-run with `MOCK_LLM=0` "
        "and a local Ollama or Gemini free-tier model for live model accuracy.\n\n"
        if report["is_mock"]
        else ""
    )

    lines = [
        "# Evaluation Report",
        "",
        f"- **Run timestamp:** {report['timestamp']}",
        f"- **Model configuration:** `{report['model_info']}`",
        f"- **Samples evaluated:** {report['valid_invoices']} invoice PDFs + {report['invalid_cases']} scanned/invalid inputs",
        "",
        mock_note.rstrip(),
        "",
        "## Per-Field Accuracy (Normalized Exact Match)",
        "",
        "| Field | Correct | Total | Accuracy |",
        "| --- | --- | --- | --- |",
    ]

    for f in SCALAR_FIELDS:
        c = report["field_correct"][f]
        t = report["field_total"][f]
        acc = (c / t) if t else 0.0
        lines.append(f"| `{f}` | {c} | {t} | {acc:.1%} |")

    li_c = report["line_item_count_correct"]
    li_t = report["valid_invoices"]
    lines.append(f"| `line_items` (count match) | {li_c} | {li_t} | {(li_c / li_t if li_t else 0.0):.1%} |")

    lines.extend(
        [
            "",
            "## Accuracy by Layout",
            "",
            "| Layout | Invoices | Scalar Fields Exact | Accuracy |",
            "| --- | --- | --- | --- |",
        ]
    )
    for layout, st in sorted(report["layout_stats"].items()):
        acc = st["exact_fields"] / max(1, st["possible_fields"])
        lines.append(
            f"| `{layout}` | {st['total']} | {st['exact_fields']}/{st['possible_fields']} | {acc:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Per-Invoice Results",
            "",
            "| File | Layout | Scalar Match | Line Items | Missing Check | Issue Check | Detected Issues | Confidence |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in report["samples"]:
        iss_str = ", ".join(row["issues"]) or "-"
        lines.append(
            f"| `{row['filename']}` | {row['layout']} | {row['matched']} | {row['line_items']} | "
            f"{row['missing_ok']} | {row['issues_ok']} | {iss_str} | {row['confidence']} |"
        )

    lines.extend(
        [
            "",
            "## Scanned & Invalid Input Handling",
            "",
            "| File | Case | Expected HTTP | Actual HTTP | Exception | Passed |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in report["invalid_rows"]:
        lines.append(
            f"| `{row['filename']}` | {row['case']} | {row['expected_status']} | "
            f"{row['actual_status']} | `{row['error_type']}` | {row['passed']} |"
        )

    lines.extend(
        [
            "",
            "## Known Limitations",
            "",
            "- **Scanned PDFs require Tesseract:** Without `ENABLE_OCR=1` and a local Tesseract binary, image-only PDFs return HTTP `422` rather than falling back to OCR.",
            "- **Mock extractor uses regex patterns:** Under `MOCK_LLM=1`, layout variations outside the regex rules (e.g., multi-line item descriptions) would need a real LLM.",
            "- **Ambiguous numeric dates:** Dates like `01/02/2026` are flagged in `ambiguous_fields` rather than guessed, so downstream accounting systems must confirm locale.",
            "",
            "## Personal Verification",
            "",
            "PENDING: to be filled by the author after actually running and checking the project.",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    report = run_evaluation()
    write_evaluation_markdown(report)
    print(f"Model: {report['model_info']}")
    total_c = sum(report["field_correct"].values())
    total_f = sum(report["field_total"].values())
    print(f"Overall scalar field accuracy: {total_c}/{total_f} ({(total_c / max(1, total_f)):.1%})")
    inv_passed = sum(1 for r in report["invalid_rows"] if r["passed"])
    print(f"Invalid/scanned input checks: {inv_passed}/{len(report['invalid_rows'])} passed")
    print(f"Wrote evaluation report to {EVAL_DOC_PATH}")


if __name__ == "__main__":
    main()
