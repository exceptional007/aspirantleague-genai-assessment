"""Tests for vector, BM25, and hybrid retrieval modes."""

from pathlib import Path

from chunking.text_chunker import chunk_document
from embeddings.embedder import MockEmbedder
from models import LoadedDocument, PageContent
from retrieval.retriever import Retriever
from vectorstore.chroma_store import ChromaVectorStore


def _build_populated_store(tmp_path: Path) -> ChromaVectorStore:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", embedder=MockEmbedder())
    docs = [
        LoadedDocument(
            doc_id="d1",
            filename="remote.txt",
            file_type="txt",
            pages=[
                PageContent(
                    page_number=1,
                    text="Remote employees receive a $500 home office equipment stipend.",
                )
            ],
        ),
        LoadedDocument(
            doc_id="d2",
            filename="product.pdf",
            file_type="pdf",
            pages=[
                PageContent(
                    page_number=2,
                    text="Error code LS-409 indicates a file version conflict during offline sync.",
                )
            ],
        ),
    ]
    for d in docs:
        store.add_document(d, chunk_document(d))
    return store


def test_retrieval_modes_find_expected_source(tmp_path: Path):
    store = _build_populated_store(tmp_path)
    retriever = Retriever(store=store, default_mode="hybrid", similarity_threshold=0.30)

    for mode in ("vector", "bm25", "hybrid"):
        results = retriever.retrieve("What does error code LS-409 mean?", top_k=2, mode=mode)
        assert len(results) >= 1
        assert results[0].source_file == "product.pdf"
        assert results[0].page_number == 2


def test_unrelated_query_fails_similarity_threshold(tmp_path: Path):
    store = _build_populated_store(tmp_path)
    retriever = Retriever(store=store, default_mode="hybrid", similarity_threshold=0.35)
    results = retriever.retrieve("Who won the 1998 World Cup?", top_k=2)
    assert not retriever.has_relevant_context(results)


def test_delete_document_removes_chunks(tmp_path: Path):
    store = _build_populated_store(tmp_path)
    deleted, count = store.delete_document("d1")
    assert deleted is True
    assert count == 1
    assert len(store.list_documents()) == 1
