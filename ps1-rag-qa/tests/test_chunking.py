"""Tests for recursive chunking and hash + similarity deduplication."""

from pathlib import Path

import pytest

from chunking.text_chunker import chunk_document, compute_content_hash, recursive_split
from embeddings.embedder import MockEmbedder
from models import LoadedDocument, PageContent
from vectorstore.chroma_store import ChromaVectorStore


def test_recursive_split_respects_size_and_overlap():
    text = ("Paragraph one has several sentences about NovaLeaf policies. " * 6) + "\n\n" + (
        "Paragraph two discusses remote work stipends and equipment. " * 6
    )
    chunks = recursive_split(text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2
    for ch in chunks:
        assert len(ch) <= 360  # chunk_size + overlap bound


def test_recursive_split_invalid_overlap_raises():
    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_split("hello world", chunk_size=100, chunk_overlap=100)


def test_chunk_document_preserves_metadata():
    doc = LoadedDocument(
        doc_id="doc123",
        filename="handbook.txt",
        file_type="txt",
        pages=[
            PageContent(page_number=1, text="First page policy details."),
            PageContent(page_number=2, text="Second page policy details."),
        ],
    )
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 2
    assert chunks[0].source_file == "handbook.txt"
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert chunks[0].content_hash == compute_content_hash("First page policy details.")


def test_store_deduplicates_exact_and_near_identical_chunks(tmp_path: Path):
    store = ChromaVectorStore(
        persist_dir=tmp_path / "chroma",
        embedder=MockEmbedder(),
        dedup_similarity_threshold=0.90,
    )
    doc1 = LoadedDocument(
        doc_id="d1",
        filename="doc1.txt",
        file_type="txt",
        pages=[
            PageContent(
                page_number=1,
                text="All employees must complete annual security awareness training within 30 days.",
            )
        ],
    )
    doc2 = LoadedDocument(
        doc_id="d2",
        filename="doc2.txt",
        file_type="txt",
        pages=[
            PageContent(
                page_number=1,
                text="All employees must complete annual security awareness training within 30 days!",
            )
        ],
    )

    s1 = store.add_document(doc1, chunk_document(doc1))
    s2 = store.add_document(doc2, chunk_document(doc2))
    assert s1.num_chunks == 1
    assert s2.num_chunks == 0
    assert s2.deduplicated_chunks == 1
