"""FastAPI endpoint tests for /health and /extract."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings
from services.extraction_service import InvoiceExtractionService

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(mock_llm=True, log_file=str(tmp_path / "app.jsonl"))
    app = create_app(service=InvoiceExtractionService(settings=settings))
    return TestClient(app)


def test_health(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_extract_valid_invoice_returns_200(client: TestClient):
    raw = (SAMPLES_DIR / "inv_01_classic_corporate.pdf").read_bytes()
    res = client.post("/extract", files={"file": ("inv_01.pdf", raw, "application/pdf")})
    assert res.status_code == 200
    data = res.json()
    assert data["invoice"]["invoice_number"]["value"] == "INV-2026-001"
    assert data["invoice"]["total"]["value"] == 1320.0


def test_extract_invalid_inputs_return_expected_status_codes(client: TestClient):
    # 415 non-PDF
    r415 = client.post(
        "/extract",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert r415.status_code == 415

    # 422 scanned PDF
    scanned = (SAMPLES_DIR / "inv_11_scanned_image_only.pdf").read_bytes()
    r422_scan = client.post(
        "/extract",
        files={"file": ("scan.pdf", scanned, "application/pdf")},
    )
    assert r422_scan.status_code == 422

    # 422 corrupt PDF
    corrupt = (SAMPLES_DIR / "inv_13_corrupt.pdf").read_bytes()
    r422_corrupt = client.post(
        "/extract",
        files={"file": ("corrupt.pdf", corrupt, "application/pdf")},
    )
    assert r422_corrupt.status_code == 422
