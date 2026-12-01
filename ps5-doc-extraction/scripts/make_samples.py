"""Generate 13 sample invoices (reportlab + pillow) and ground-truth JSON for evaluation.

Usage:
    python -m scripts.make_samples
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "data" / "samples"
GT_DIR = ROOT_DIR / "data" / "ground_truth"


def _draw_classic_layout(path: Path, data: dict) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    y = 750
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "INVOICE")
    c.setFont("Helvetica", 10)
    y -= 24
    c.drawString(50, y, f"Invoice Number: {data['invoice_number']}")
    y -= 16
    c.drawString(50, y, f"Invoice Date: {data['invoice_date']}")
    if data.get("due_date"):
        y -= 16
        c.drawString(50, y, f"Due Date: {data['due_date']}")
    y -= 22
    c.drawString(50, y, f"Vendor: {data['vendor_name']}")
    y -= 16
    c.drawString(50, y, f"Bill To: {data['buyer_name']}")
    y -= 16
    c.drawString(50, y, f"Currency: {data['currency']}")

    y -= 28
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, y, "Description                 Qty    Unit Price    Amount")
    c.setFont("Helvetica", 10)
    for item in data["line_items"]:
        y -= 18
        c.drawString(
            50,
            y,
            f"{item['description']:<26} {item['quantity']:<6g} {item['unit_price']:>10.2f} {item['amount']:>10.2f}",
        )

    y -= 28
    if data.get("subtotal") is not None:
        c.drawString(320, y, f"Subtotal: {data['subtotal']:.2f}")
        y -= 16
    if data.get("tax") is not None:
        c.drawString(320, y, f"Tax: {data['tax']:.2f}")
        y -= 16
    c.setFont("Helvetica-Bold", 11)
    c.drawString(320, y, f"Total: {data['total']:.2f}")
    c.save()


def _draw_right_aligned_layout(path: Path, data: dict) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    c.setFont("Helvetica-Bold", 15)
    c.drawRightString(560, 750, f"Inv #{data['invoice_number']}")
    c.setFont("Helvetica", 10)
    c.drawRightString(560, 730, f"Issued: {data['invoice_date']}")
    if data.get("due_date"):
        c.drawRightString(560, 714, f"Payment Due: {data['due_date']}")

    c.drawString(50, 750, f"From: {data['vendor_name']}")
    c.drawString(50, 732, f"Client: {data['buyer_name']}")
    c.drawString(50, 714, f"Currency: {data['currency']}")

    y = 665
    for item in data["line_items"]:
        c.drawString(
            50,
            y,
            f"{item['description']:<28} {item['quantity']:<5g} {item['unit_price']:>9.2f} {item['amount']:>9.2f}",
        )
        y -= 18

    y -= 20
    c.drawRightString(560, y, f"Subtotal: {data['subtotal']:.2f}")
    y -= 16
    c.drawRightString(560, y, f"Tax: {data['tax']:.2f}")
    y -= 18
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(560, y, f"Grand Total: {data['total']:.2f}")
    c.save()


def _draw_modern_two_col_layout(path: Path, data: dict) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 755, f"INVOICE {data['invoice_number']}")
    c.setFont("Helvetica", 10)
    c.drawString(50, 735, f"Invoice No: {data['invoice_number']}")
    c.drawString(50, 718, f"Date: {data['invoice_date']}")
    if data.get("due_date"):
        c.drawString(50, 701, f"Due Date: {data['due_date']}")

    c.drawString(320, 735, f"Supplier: {data['vendor_name']}")
    c.drawString(320, 718, f"Customer: {data['buyer_name']}")
    c.drawString(320, 701, f"Currency: {data['currency']}")

    y = 650
    for item in data["line_items"]:
        c.drawString(
            50,
            y,
            f"{item['description']:<26} {item['quantity']:<5g} {item['unit_price']:>9.2f} {item['amount']:>9.2f}",
        )
        y -= 18

    y -= 20
    c.drawString(50, y, f"Subtotal: {data['subtotal']:.2f}")
    y -= 16
    c.drawString(50, y, f"Tax: {data['tax']:.2f}")
    y -= 18
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, f"Amount Due: {data['total']:.2f}")
    c.save()


def _draw_multipage_invoice(path: Path, data: dict) -> None:
    c = canvas.Canvas(str(path), pagesize=LETTER)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, 750, "INVOICE (Page 1 of 2)")
    c.setFont("Helvetica", 10)
    c.drawString(50, 725, f"Invoice Number: {data['invoice_number']}")
    c.drawString(50, 708, f"Invoice Date: {data['invoice_date']}")
    c.drawString(50, 691, f"Due Date: {data['due_date']}")
    c.drawString(50, 674, f"Vendor: {data['vendor_name']}")
    c.drawString(50, 657, f"Bill To: {data['buyer_name']}")
    c.drawString(50, 640, f"Currency: {data['currency']}")

    y = 600
    for item in data["line_items"][:2]:
        c.drawString(
            50,
            y,
            f"{item['description']:<26} {item['quantity']:<5g} {item['unit_price']:>9.2f} {item['amount']:>9.2f}",
        )
        y -= 18
    c.showPage()

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 750, "INVOICE (Page 2 of 2)")
    c.setFont("Helvetica", 10)
    y = 710
    for item in data["line_items"][2:]:
        c.drawString(
            50,
            y,
            f"{item['description']:<26} {item['quantity']:<5g} {item['unit_price']:>9.2f} {item['amount']:>9.2f}",
        )
        y -= 18

    y -= 25
    c.drawString(320, y, f"Subtotal: {data['subtotal']:.2f}")
    y -= 16
    c.drawString(320, y, f"Tax: {data['tax']:.2f}")
    y -= 18
    c.setFont("Helvetica-Bold", 11)
    c.drawString(320, y, f"Total: {data['total']:.2f}")
    c.save()


def _draw_scanned_image_only_pdf(path: Path) -> None:
    img = Image.new("RGB", (600, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 30), "SCANNED INVOICE #SCAN-900", fill="black")
    draw.text((30, 60), "Vendor: PaperTrail Logistics", fill="black")
    draw.text((30, 90), "Total: $450.00", fill="black")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    c = canvas.Canvas(str(path), pagesize=LETTER)
    c.drawImage(ImageReader(buf), 50, 420, width=480, height=240)
    c.save()


def generate_all() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    valid_specs = [
        {
            "filename": "inv_01_classic_corporate.pdf",
            "layout": "classic",
            "expected_status": 200,
            "invoice_number": "INV-2026-001",
            "invoice_date": "2026-03-01",
            "due_date": "2026-03-31",
            "vendor_name": "Apex Cloud Systems",
            "buyer_name": "Northwind Traders",
            "currency": "USD",
            "subtotal": 1200.00,
            "tax": 120.00,
            "total": 1320.00,
            "line_items": [
                {"description": "Cloud Hosting Tier", "quantity": 2, "unit_price": 400.00, "amount": 800.00},
                {"description": "Support Retainer", "quantity": 1, "unit_price": 400.00, "amount": 400.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_02_minimal_right.pdf",
            "layout": "right_aligned",
            "expected_status": 200,
            "invoice_number": "INV-2026-002",
            "invoice_date": "2026-04-10",
            "due_date": "2026-05-10",
            "vendor_name": "BrightPixel Studio",
            "buyer_name": "Harbor Retail",
            "currency": "USD",
            "subtotal": 2500.00,
            "tax": 200.00,
            "total": 2700.00,
            "line_items": [
                {"description": "UI Design Sprint", "quantity": 10, "unit_price": 250.00, "amount": 2500.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_03_modern_grid.pdf",
            "layout": "modern_two_col",
            "expected_status": 200,
            "invoice_number": "INV-2026-003",
            "invoice_date": "2026-05-15",
            "due_date": "2026-06-15",
            "vendor_name": "DataForge Analytics",
            "buyer_name": "Summit Logistics",
            "currency": "USD",
            "subtotal": 900.00,
            "tax": 90.00,
            "total": 990.00,
            "line_items": [
                {"description": "ETL Pipeline Setup", "quantity": 3, "unit_price": 300.00, "amount": 900.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_04_freelancer_eur.pdf",
            "layout": "right_aligned",
            "expected_status": 200,
            "invoice_number": "FR-2026-014",
            "invoice_date": "2026-06-01",
            "due_date": "2026-06-21",
            "vendor_name": "Elena Rostova Consulting",
            "buyer_name": "Berlin Mobility GmbH",
            "currency": "EUR",
            "subtotal": 1600.00,
            "tax": 304.00,
            "total": 1904.00,
            "line_items": [
                {"description": "Backend Architecture", "quantity": 8, "unit_price": 200.00, "amount": 1600.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_05_uk_consulting_gbp.pdf",
            "layout": "classic",
            "expected_status": 200,
            "invoice_number": "UK-2026-055",
            "invoice_date": "2026-07-01",
            "due_date": "2026-07-31",
            "vendor_name": "Thames Advisory Ltd",
            "buyer_name": "Cotswold Energy",
            "currency": "GBP",
            "subtotal": 3000.00,
            "tax": 600.00,
            "total": 3600.00,
            "line_items": [
                {"description": "Security Audit", "quantity": 2, "unit_price": 1500.00, "amount": 3000.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_06_india_saas_inr.pdf",
            "layout": "modern_two_col",
            "expected_status": 200,
            "invoice_number": "IN-2026-088",
            "invoice_date": "2026-08-05",
            "due_date": "2026-09-04",
            "vendor_name": "Kaveri SaaS Pvt Ltd",
            "buyer_name": "Deccan FinTech",
            "currency": "INR",
            "subtotal": 10000.00,
            "tax": 1800.00,
            "total": 11800.00,
            "line_items": [
                {"description": "Annual API Subscription", "quantity": 1, "unit_price": 10000.00, "amount": 10000.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_07_missing_fields.pdf",
            "layout": "classic",
            "expected_status": 200,
            "invoice_number": "INV-2026-007",
            "invoice_date": "2026-08-12",
            "due_date": None,
            "vendor_name": "SimpleTools Inc",
            "buyer_name": "Oakridge Schools",
            "currency": "USD",
            "subtotal": 500.00,
            "tax": None,
            "total": 500.00,
            "line_items": [
                {"description": "Annual License", "quantity": 5, "unit_price": 100.00, "amount": 500.00},
            ],
            "expected_missing": ["due_date", "tax"],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
        {
            "filename": "inv_08_ambiguous_date.pdf",
            "layout": "classic",
            "expected_status": 200,
            "invoice_number": "INV-2026-008",
            "invoice_date": "01/02/2026",
            "due_date": "2026-03-01",
            "vendor_name": "GlobalLink Corp",
            "buyer_name": "Pacific Imports",
            "currency": "USD",
            "subtotal": 750.00,
            "tax": 75.00,
            "total": 825.00,
            "line_items": [
                {"description": "Freight Coordination", "quantity": 3, "unit_price": 250.00, "amount": 750.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": ["invoice_date"],
            "expected_issue_codes": ["ambiguous_date"],
        },
        {
            "filename": "inv_09_wrong_total.pdf",
            "layout": "classic",
            "expected_status": 200,
            "invoice_number": "INV-2026-009",
            "invoice_date": "2026-09-01",
            "due_date": "2026-09-30",
            "vendor_name": "ErrorProne Billing",
            "buyer_name": "Maple Manufacturing",
            "currency": "USD",
            "subtotal": 1000.00,
            "tax": 100.00,
            "total": 1250.00,
            "line_items": [
                {"description": "Machining Parts", "quantity": 4, "unit_price": 250.00, "amount": 1000.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": ["total_mismatch"],
        },
        {
            "filename": "inv_10_multipage.pdf",
            "layout": "multipage",
            "expected_status": 200,
            "invoice_number": "INV-2026-010",
            "invoice_date": "2026-10-01",
            "due_date": "2026-10-31",
            "vendor_name": "Horizon Engineering",
            "buyer_name": "Atlas Aerospace",
            "currency": "USD",
            "subtotal": 2000.00,
            "tax": 200.00,
            "total": 2200.00,
            "line_items": [
                {"description": "Structural Analysis", "quantity": 2, "unit_price": 400.00, "amount": 800.00},
                {"description": "Thermal Simulation", "quantity": 1, "unit_price": 500.00, "amount": 500.00},
                {"description": "CAD Review", "quantity": 2, "unit_price": 350.00, "amount": 700.00},
            ],
            "expected_missing": [],
            "expected_ambiguous": [],
            "expected_issue_codes": [],
        },
    ]

    for spec in valid_specs:
        pdf_path = SAMPLES_DIR / spec["filename"]
        layout = spec["layout"]
        if layout == "classic":
            _draw_classic_layout(pdf_path, spec)
        elif layout == "right_aligned":
            _draw_right_aligned_layout(pdf_path, spec)
        elif layout == "modern_two_col":
            _draw_modern_two_col_layout(pdf_path, spec)
        elif layout == "multipage":
            _draw_multipage_invoice(pdf_path, spec)

        gt_path = GT_DIR / f"{pdf_path.stem}.json"
        gt_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # 11. Scanned / image-only PDF
    scanned_path = SAMPLES_DIR / "inv_11_scanned_image_only.pdf"
    _draw_scanned_image_only_pdf(scanned_path)
    (GT_DIR / "inv_11_scanned_image_only.json").write_text(
        json.dumps(
            {
                "filename": "inv_11_scanned_image_only.pdf",
                "layout": "scanned_image_only",
                "expected_status": 422,
                "expected_error_type": "ScannedPDFError",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 12. Non-PDF file
    non_pdf_path = SAMPLES_DIR / "inv_12_not_a_pdf.txt"
    non_pdf_path.write_text("This is a plain text file, not a PDF invoice.", encoding="utf-8")
    (GT_DIR / "inv_12_not_a_pdf.json").write_text(
        json.dumps(
            {
                "filename": "inv_12_not_a_pdf.txt",
                "layout": "non_pdf",
                "expected_status": 415,
                "expected_error_type": "UnsupportedFileTypeError",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 13. Corrupt PDF file
    corrupt_path = SAMPLES_DIR / "inv_13_corrupt.pdf"
    corrupt_path.write_bytes(b"%PDF-1.4\n%%corrupted-binary-payload-without-xref")
    (GT_DIR / "inv_13_corrupt.json").write_text(
        json.dumps(
            {
                "filename": "inv_13_corrupt.pdf",
                "layout": "corrupt_pdf",
                "expected_status": 422,
                "expected_error_type": "InvalidPDFError",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Generated {len(valid_specs) + 3} sample files and ground-truth JSONs.")


if __name__ == "__main__":
    generate_all()
