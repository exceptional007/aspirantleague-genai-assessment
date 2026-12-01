"""End-to-end FastAPI endpoint tests using MOCK_LLM=1."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.pipeline import RAGPipeline
from config import Settings


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        mock_llm=True,
        chroma_persist_dir=str(tmp_path / "chroma"),
        similarity_threshold=0.35,
    )
    pipeline = RAGPipeline(settings)
    app = create_app(pipeline=pipeline)
    return TestClient(app)


def test_health_and_ui(client: TestClient):
    assert client.get("/health").status_code == 200
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Document Retrieval" in ui.text


def test_ask_with_no_documents_returns_400(client: TestClient):
    res = client.post("/ask", json={"question": "What is the PTO policy?"})
    assert res.status_code == 400
    assert "No documents" in res.json()["detail"]


def test_upload_bad_and_empty_files_return_400(client: TestClient):
    res_empty = client.post(
        "/documents",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    assert res_empty.status_code == 400

    res_ext = client.post(
        "/documents",
        files=[("files", ("bad.exe", b"binary", "application/octet-stream"))],
    )
    assert res_ext.status_code == 400


def test_full_rag_lifecycle_upload_ask_followup_unanswerable_delete(client: TestClient):
    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
    files_to_upload = [
        ("files", ("company_handbook.txt", (sample_dir / "company_handbook.txt").read_bytes(), "text/plain")),
        ("files", ("remote_work_policy.txt", (sample_dir / "remote_work_policy.txt").read_bytes(), "text/plain")),
        ("files", ("legacy_benefits_2023.pdf", (sample_dir / "legacy_benefits_2023.pdf").read_bytes(), "application/pdf")),
    ]
    up_res = client.post("/documents", files=files_to_upload)
    assert up_res.status_code == 201
    up_data = up_res.json()
    assert len(up_data["documents"]) == 3

    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()) == 3

    # 1. Answerable question
    ask1 = client.post(
        "/ask",
        json={"question": "What is the home office equipment stipend?", "retrieval_mode": "hybrid"},
    )
    assert ask1.status_code == 200
    d1 = ask1.json()
    assert d1["answerable"] is True
    assert "$500" in d1["answer"]
    assert len(d1["citations"]) >= 1
    assert d1["citations"][0]["source_file"] == "remote_work_policy.txt"

    # 2. Follow-up question using session_id
    ask2 = client.post(
        "/ask",
        json={"question": "How soon must receipts be submitted?", "session_id": d1["session_id"]},
    )
    assert ask2.status_code == 200
    d2 = ask2.json()
    assert d2["rewritten_query"] is not None
    assert d2["answerable"] is True

    # 3. Conflicting information question (20 days vs 15 days PTO)
    ask_conflict = client.post(
        "/ask",
        json={"question": "How many days of paid time off do full-time employees receive?"},
    )
    assert ask_conflict.status_code == 200
    dc = ask_conflict.json()
    assert dc["answerable"] is True
    assert dc["conflict_detected"] is True

    # 4. Unanswerable question
    ask_unans = client.post(
        "/ask",
        json={"question": "What is the CEO's favorite pizza topping?"},
    )
    assert ask_unans.status_code == 200
    du = ask_unans.json()
    assert du["answerable"] is False
    assert du["citations"] == []

    # 5. Delete document + 404 on missing
    doc_id = up_data["documents"][0]["doc_id"]
    del_res = client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert client.delete("/documents/nonexistent").status_code == 404
