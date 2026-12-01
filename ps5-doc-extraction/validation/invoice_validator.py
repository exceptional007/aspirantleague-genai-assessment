"""Anti-hallucination verification and business rule validation for InvoiceData."""

from __future__ import annotations

import re
from datetime import date, datetime

from schemas.invoice import ExtractedField, InvoiceData, ValidationIssue

SCALAR_FIELDS = (
    "invoice_number",
    "invoice_date",
    "due_date",
    "vendor_name",
    "buyer_name",
    "currency",
    "subtotal",
    "tax",
    "total",
)

SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP", "INR", "CAD", "AUD", "JPY", "CHF"}
CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%B %d, %Y",
    "%b %d, %Y",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _value_in_text(field_name: str, value: object, source_doc_text: str) -> bool:
    """Check whether an extracted value appears in the source document text."""
    if value is None:
        return False

    norm_doc = _normalize_ws(source_doc_text)

    if field_name == "currency":
        curr = str(value).strip().upper()
        if curr.lower() in norm_doc:
            return True
        sym = CURRENCY_SYMBOLS.get(curr)
        return bool(sym and sym in source_doc_text)

    if isinstance(value, (int, float)):
        num = float(value)
        candidates = {
            f"{num:.2f}",
            f"{num:,.2f}",
            f"{num:g}",
        }
        if num.is_integer():
            candidates.add(str(int(num)))
            candidates.add(f"{int(num):,}")
        return any(c.lower() in norm_doc for c in candidates)

    norm_val = _normalize_ws(str(value))
    return bool(norm_val and norm_val in norm_doc)


def _is_ambiguous_numeric_date(raw_date: str) -> bool:
    """Return True for numeric dates like 01/02/2026 where month vs day is ambiguous."""
    match = re.fullmatch(r"\s*(\d{1,2})[/-](\d{1,2})[/-](\d{4})\s*", raw_date)
    if not match:
        return False
    first, second = int(match.group(1)), int(match.group(2))
    return 1 <= first <= 12 and 1 <= second <= 12 and first != second


def _parse_date(raw_date: str) -> date | None:
    cleaned = raw_date.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _verify_field(
    field_name: str,
    field: ExtractedField,
    document_text: str,
    unverified_fields: list[str],
    issues: list[ValidationIssue],
) -> None:
    if not field.found or field.value is None:
        field.verified = False
        return
    if _value_in_text(field_name, field.value, document_text):
        field.verified = True
    else:
        field.verified = False
        field.confidence = min(field.confidence, 0.25)
        unverified_fields.append(field_name)
        issues.append(
            ValidationIssue(
                field=field_name,
                code="unverified_value",
                message=f"Extracted value '{field.value}' for '{field_name}' was not found in source text.",
                severity="warning",
            )
        )


def validate_invoice(
    invoice: InvoiceData,
    document_text: str,
) -> tuple[InvoiceData, list[str], list[str], list[str], list[ValidationIssue], float]:
    """Run anti-hallucination verification and business validation on InvoiceData."""
    missing_fields: list[str] = []
    ambiguous_fields: list[str] = []
    unverified_fields: list[str] = []
    issues: list[ValidationIssue] = []

    # 1. Missing fields + anti-hallucination check for scalar fields
    for name in SCALAR_FIELDS:
        field: ExtractedField = getattr(invoice, name)
        if not field.found or field.value is None:
            field.found = False
            field.value = None
            field.confidence = 0.0
            field.verified = False
            missing_fields.append(name)
        else:
            _verify_field(name, field, document_text, unverified_fields, issues)

    if not invoice.line_items:
        missing_fields.append("line_items")
    else:
        for idx, item in enumerate(invoice.line_items):
            for sub_name in ("description", "quantity", "unit_price", "amount"):
                sub_field: ExtractedField = getattr(item, sub_name)
                _verify_field(
                    f"line_items[{idx}].{sub_name}",
                    sub_field,
                    document_text,
                    unverified_fields,
                    issues,
                )

    # 2. Date parsing & ambiguity
    parsed_inv_date: date | None = None
    parsed_due_date: date | None = None

    if invoice.invoice_date.found and invoice.invoice_date.value:
        raw_inv = invoice.invoice_date.value
        if _is_ambiguous_numeric_date(raw_inv):
            ambiguous_fields.append("invoice_date")
            invoice.invoice_date.confidence = min(invoice.invoice_date.confidence, 0.5)
            issues.append(
                ValidationIssue(
                    field="invoice_date",
                    code="ambiguous_date",
                    message=f"Invoice date '{raw_inv}' is ambiguous (MM/DD vs DD/MM).",
                    severity="warning",
                )
            )
        parsed_inv_date = _parse_date(raw_inv)
        if parsed_inv_date is None:
            invoice.invoice_date.confidence = min(invoice.invoice_date.confidence, 0.3)
            issues.append(
                ValidationIssue(
                    field="invoice_date",
                    code="invalid_date",
                    message=f"Could not parse invoice_date '{raw_inv}'.",
                    severity="error",
                )
            )

    if invoice.due_date.found and invoice.due_date.value:
        raw_due = invoice.due_date.value
        if _is_ambiguous_numeric_date(raw_due):
            ambiguous_fields.append("due_date")
            invoice.due_date.confidence = min(invoice.due_date.confidence, 0.5)
            issues.append(
                ValidationIssue(
                    field="due_date",
                    code="ambiguous_date",
                    message=f"Due date '{raw_due}' is ambiguous (MM/DD vs DD/MM).",
                    severity="warning",
                )
            )
        parsed_due_date = _parse_date(raw_due)
        if parsed_due_date is None:
            invoice.due_date.confidence = min(invoice.due_date.confidence, 0.3)
            issues.append(
                ValidationIssue(
                    field="due_date",
                    code="invalid_date",
                    message=f"Could not parse due_date '{raw_due}'.",
                    severity="error",
                )
            )

    if parsed_inv_date and parsed_due_date and parsed_due_date < parsed_inv_date:
        invoice.due_date.confidence = min(invoice.due_date.confidence, 0.3)
        issues.append(
            ValidationIssue(
                field="due_date",
                code="due_before_invoice_date",
                message=(
                    f"Due date ({parsed_due_date.isoformat()}) is earlier than "
                    f"invoice date ({parsed_inv_date.isoformat()})."
                ),
                severity="error",
            )
        )

    # 3. Currency recognition
    if invoice.currency.found and invoice.currency.value:
        curr = invoice.currency.value.strip().upper()
        invoice.currency.value = curr
        if curr not in SUPPORTED_CURRENCIES:
            invoice.currency.confidence = min(invoice.currency.confidence, 0.4)
            issues.append(
                ValidationIssue(
                    field="currency",
                    code="unrecognized_currency",
                    message=f"Unrecognized currency code '{curr}'.",
                    severity="warning",
                )
            )

    # 4. Arithmetic checks
    sub = invoice.subtotal.value if invoice.subtotal.found else None
    tax = invoice.tax.value if invoice.tax.found else None
    tot = invoice.total.value if invoice.total.found else None

    if sub is not None and tax is not None and tot is not None:
        expected_total = round(sub + tax, 2)
        if abs(expected_total - tot) > 0.02:
            invoice.total.confidence = min(invoice.total.confidence, 0.3)
            issues.append(
                ValidationIssue(
                    field="total",
                    code="total_mismatch",
                    message=(
                        f"Subtotal ({sub:.2f}) + Tax ({tax:.2f}) = {expected_total:.2f}, "
                        f"which does not match Total ({tot:.2f})."
                    ),
                    severity="error",
                )
            )

    if invoice.line_items:
        item_amounts: list[float] = []
        for idx, item in enumerate(invoice.line_items):
            q = item.quantity.value if item.quantity.found else None
            up = item.unit_price.value if item.unit_price.found else None
            amt = item.amount.value if item.amount.found else None
            if q is not None and up is not None and amt is not None:
                expected_amt = round(q * up, 2)
                if abs(expected_amt - amt) > 0.02:
                    item.amount.confidence = min(item.amount.confidence, 0.3)
                    issues.append(
                        ValidationIssue(
                            field=f"line_items[{idx}].amount",
                            code="line_item_math_mismatch",
                            message=(
                                f"Line item {idx + 1}: {q} * {up:.2f} = {expected_amt:.2f}, "
                                f"does not match amount {amt:.2f}."
                            ),
                            severity="error",
                        )
                    )
            if amt is not None:
                item_amounts.append(amt)

        if sub is not None and len(item_amounts) == len(invoice.line_items):
            items_sum = round(sum(item_amounts), 2)
            if abs(items_sum - sub) > 0.02:
                invoice.subtotal.confidence = min(invoice.subtotal.confidence, 0.35)
                issues.append(
                    ValidationIssue(
                        field="subtotal",
                        code="line_items_sum_mismatch",
                        message=(
                            f"Sum of line items ({items_sum:.2f}) does not match "
                            f"Subtotal ({sub:.2f})."
                        ),
                        severity="error",
                    )
                )

    # 5. Compute overall confidence
    scalar_confs = [getattr(invoice, name).confidence for name in SCALAR_FIELDS]
    base_conf = sum(scalar_confs) / len(scalar_confs)
    penalty = sum(0.08 if iss.severity == "error" else 0.04 for iss in issues)
    overall_confidence = round(max(0.0, min(1.0, base_conf - penalty)), 4)

    return (
        invoice,
        missing_fields,
        ambiguous_fields,
        unverified_fields,
        issues,
        overall_confidence,
    )
