"""Tests for business validation, date ambiguity, and anti-hallucination verification."""

from schemas.invoice import ExtractedField, InvoiceData, LineItem
from validation.invoice_validator import validate_invoice


def _f(val, src=None, conf=0.95):
    return ExtractedField(value=val, found=val is not None, confidence=conf if val is not None else 0.0, source_text=src)


def test_valid_invoice_passes_all_checks():
    text = (
        "Invoice Number: INV-100\nInvoice Date: 2026-03-01\nDue Date: 2026-03-31\n"
        "Vendor: Acme Corp\nBill To: Beta LLC\nCurrency: USD\n"
        "Consulting 2 500.00 1000.00\nSubtotal: 1000.00\nTax: 100.00\nTotal: 1100.00"
    )
    inv = InvoiceData(
        invoice_number=_f("INV-100"),
        invoice_date=_f("2026-03-01"),
        due_date=_f("2026-03-31"),
        vendor_name=_f("Acme Corp"),
        buyer_name=_f("Beta LLC"),
        currency=_f("USD"),
        subtotal=_f(1000.0),
        tax=_f(100.0),
        total=_f(1100.0),
        line_items=[
            LineItem(
                description=_f("Consulting"),
                quantity=_f(2.0),
                unit_price=_f(500.0),
                amount=_f(1000.0),
            )
        ],
    )
    _, missing, ambiguous, unverified, issues, conf = validate_invoice(inv, text)
    assert missing == []
    assert ambiguous == []
    assert unverified == []
    assert issues == []
    assert conf > 0.9


def test_anti_hallucination_flags_invented_value():
    text = "Invoice Number: INV-100\nVendor: Acme Corp\nTotal: 500.00"
    inv = InvoiceData(
        invoice_number=_f("INV-100"),
        vendor_name=_f("Invented Fake Vendor"),
        total=_f(500.0),
    )
    _, missing, _, unverified, issues, _ = validate_invoice(inv, text)
    assert "vendor_name" in unverified
    assert inv.vendor_name.verified is False
    assert any(i.code == "unverified_value" for i in issues)
    assert "due_date" in missing


def test_ambiguous_date_and_due_before_invoice_date():
    text = (
        "Invoice Number: INV-200\nInvoice Date: 01/02/2026\nDue Date: 2025-12-01\n"
        "Vendor: Acme\nBill To: Beta\nCurrency: EUR\nSubtotal: 100.00\nTax: 10.00\nTotal: 150.00"
    )
    inv = InvoiceData(
        invoice_number=_f("INV-200"),
        invoice_date=_f("01/02/2026"),
        due_date=_f("2025-12-01"),
        vendor_name=_f("Acme"),
        buyer_name=_f("Beta"),
        currency=_f("EUR"),
        subtotal=_f(100.0),
        tax=_f(10.0),
        total=_f(150.0),
    )
    _, _, ambiguous, _, issues, _ = validate_invoice(inv, text)
    assert "invoice_date" in ambiguous
    codes = {i.code for i in issues}
    assert "ambiguous_date" in codes
    assert "due_before_invoice_date" in codes
    assert "total_mismatch" in codes
