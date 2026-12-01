"""ChromaDB persistent vector store with chunk deduplication and document management."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from embeddings.embedder import BaseEmbedder
from models import DocumentSummary, LoadedDocument, RetrievedChunk, TextChunk

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Persistent ChromaDB wrapper for storing chunks, embeddings, and doc metadata."""

    COLLECTION_NAME = "rag_documents"

    def __init__(
        self,
        persist_dir: str | Path,
        embedder: BaseEmbedder,
        dedup_similarity_threshold: float = 0.92,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.dedup_similarity_threshold = dedup_similarity_threshold

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._registry_path = self.persist_dir / "documents.json"
        if not self._registry_path.exists():
            self._save_registry({})

    def _load_registry(self) -> dict[str, dict]:
        try:
            return json.loads(self._registry_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_registry(self, registry: dict[str, dict]) -> None:
        self._registry_path.write_text(
            json.dumps(registry, indent=2), encoding="utf-8"
        )

    def _existing_hashes(self) -> set[str]:
        data = self._collection.get(include=["metadatas"])
        hashes: set[str] = set()
        for meta in data.get("metadatas") or []:
            if meta and "content_hash" in meta:
                hashes.add(str(meta["content_hash"]))
        return hashes

    @staticmethod
    def _extract_numbers(text: str) -> list[str]:
        return re.findall(r"\d+(?:\.\d+)?", text)

    def _is_near_duplicate(self, embedding: list[float], candidate_text: str) -> bool:
        """Check if a semantically near-identical chunk already exists in ChromaDB.

        If the candidate has different numbers/dates than the closest stored chunk,
        treat it as a potential conflicting fact rather than a duplicate.
        """
        if self._collection.count() == 0:
            return False
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["distances", "documents"],
        )
        distances = (results.get("distances") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        if not distances:
            return False
        similarity = 1.0 - float(distances[0])
        if similarity < self.dedup_similarity_threshold:
            return False
        if docs and self._extract_numbers(candidate_text) != self._extract_numbers(docs[0]):
            return False
        return True

    def add_document(
        self, document: LoadedDocument, chunks: list[TextChunk]
    ) -> DocumentSummary:
        """Embed and store chunks for a document, skipping exact and near-duplicates."""
        existing_hashes = self._existing_hashes()
        kept_chunks: list[TextChunk] = []
        kept_embeddings: list[list[float]] = []
        dedup_count = 0

        if chunks:
            candidate_embeddings = self.embedder.embed_texts([c.text for c in chunks])
            for chunk, emb in zip(chunks, candidate_embeddings):
                if chunk.content_hash in existing_hashes:
                    dedup_count += 1
                    logger.info(
                        "Skipped exact duplicate chunk chunk_id=%s source=%s",
                        chunk.chunk_id,
                        chunk.source_file,
                    )
                    continue
                if self._is_near_duplicate(emb, chunk.text):
                    dedup_count += 1
                    logger.info(
                        "Skipped near-duplicate chunk chunk_id=%s source=%s",
                        chunk.chunk_id,
                        chunk.source_file,
                    )
                    continue

                # Check against already-accepted chunks in the same batch
                batch_dup = False
                for prev_chunk, prev_emb in zip(kept_chunks, kept_embeddings):
                    dot = sum(a * b for a, b in zip(emb, prev_emb))
                    if dot >= self.dedup_similarity_threshold:
                        if self._extract_numbers(chunk.text) == self._extract_numbers(prev_chunk.text):
                            batch_dup = True
                            break
                if batch_dup:
                    dedup_count += 1
                    continue

                existing_hashes.add(chunk.content_hash)
                kept_chunks.append(chunk)
                kept_embeddings.append(emb)

        if kept_chunks:
            self._collection.add(
                ids=[c.chunk_id for c in kept_chunks],
                embeddings=kept_embeddings,
                documents=[c.text for c in kept_chunks],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "source_file": c.source_file,
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                        "content_hash": c.content_hash,
                    }
                    for c in kept_chunks
                ],
            )

        summary = DocumentSummary(
            doc_id=document.doc_id,
            filename=document.filename,
            file_type=document.file_type,
            num_pages=len(document.pages),
            num_chunks=len(kept_chunks),
            deduplicated_chunks=dedup_count,
            uploaded_at=document.uploaded_at.isoformat(),
        )
        registry = self._load_registry()
        registry[document.doc_id] = summary.model_dump()
        self._save_registry(registry)

        logger.info(
            "Stored document doc_id=%s filename=%s added=%d deduplicated=%d",
            document.doc_id,
            document.filename,
            len(kept_chunks),
            dedup_count,
        )
        return summary

    def query_vector(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Return top-k chunks by cosine similarity."""
        total = self._collection.count()
        if total == 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(meta["doc_id"]),
                    source_file=str(meta["source_file"]),
                    page_number=int(meta["page_number"]),
                    text=text,
                    score=round(score, 4),
                    retrieval_method="vector",
                )
            )
        return retrieved

    def get_all_chunks(self) -> list[RetrievedChunk]:
        """Return all stored chunks (used by BM25 keyword retriever)."""
        if self._collection.count() == 0:
            return []
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        chunks: list[RetrievedChunk] = []
        for chunk_id, text, meta in zip(ids, docs, metas):
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(meta["doc_id"]),
                    source_file=str(meta["source_file"]),
                    page_number=int(meta["page_number"]),
                    text=text,
                    score=0.0,
                    retrieval_method="store",
                )
            )
        return chunks

    def list_documents(self) -> list[DocumentSummary]:
        """Return all registered documents."""
        registry = self._load_registry()
        return [DocumentSummary(**item) for item in registry.values()]

    def delete_document(self, doc_id: str) -> tuple[bool, int]:
        """Delete a document and all of its chunks from ChromaDB and the registry."""
        registry = self._load_registry()
        if doc_id not in registry:
            return False, 0

        existing = self._collection.get(where={"doc_id": doc_id})
        chunk_ids = existing.get("ids") or []
        if chunk_ids:
            self._collection.delete(ids=chunk_ids)

        del registry[doc_id]
        self._save_registry(registry)
        logger.info("Deleted document doc_id=%s chunks_removed=%d", doc_id, len(chunk_ids))
        return True, len(chunk_ids)

    def clear_all(self) -> None:
        """Delete all documents and chunks (useful for tests and evaluation)."""
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._save_registry({})
