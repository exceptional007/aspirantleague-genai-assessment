"""Multi-mode retriever supporting vector search, BM25 keyword search, and hybrid RRF."""

from __future__ import annotations

import logging
import re
from typing import Literal

from rank_bm25 import BM25Plus

from models import RetrievedChunk
from vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)

RetrievalMode = Literal["vector", "bm25", "hybrid"]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    """Retrieves top-k chunks using vector, BM25, or hybrid (RRF) search."""

    def __init__(
        self,
        store: ChromaVectorStore,
        default_mode: RetrievalMode = "hybrid",
        similarity_threshold: float = 0.35,
    ) -> None:
        self.store = store
        self.default_mode = default_mode
        self.similarity_threshold = similarity_threshold

    def _retrieve_bm25(self, query: str, top_k: int) -> list[RetrievedChunk]:
        all_chunks = self.store.get_all_chunks()
        if not all_chunks:
            return []

        tokenized_corpus = [_tokenize(c.text) for c in all_chunks]
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        bm25 = BM25Plus(tokenized_corpus)
        raw_scores = bm25.get_scores(query_tokens)

        scored: list[tuple[RetrievedChunk, float]] = []
        for chunk, raw in zip(all_chunks, raw_scores):
            raw_f = max(0.0, float(raw))
            # Smoothly map unbounded BM25 score to [0, 1)
            norm_score = raw_f / (raw_f + 2.0) if raw_f > 0.0 else 0.0
            scored.append((chunk, norm_score))

        scored.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievedChunk] = []
        for chunk, score in scored[:top_k]:
            results.append(
                chunk.model_copy(
                    update={"score": round(score, 4), "retrieval_method": "bm25"}
                )
            )
        return results

    def _retrieve_hybrid(self, query: str, top_k: int) -> list[RetrievedChunk]:
        candidate_k = max(top_k * 2, 8)
        vec_results = self.store.query_vector(query, top_k=candidate_k)
        bm25_results = self._retrieve_bm25(query, top_k=candidate_k)

        if not vec_results and not bm25_results:
            return []

        rrf_k = 60
        rrf_scores: dict[str, float] = {}
        vec_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, chunk in enumerate(vec_results, start=1):
            chunk_map[chunk.chunk_id] = chunk
            vec_scores[chunk.chunk_id] = chunk.score
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

        for rank, chunk in enumerate(bm25_results, start=1):
            chunk_map[chunk.chunk_id] = chunk
            bm25_scores[chunk.chunk_id] = chunk.score
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )

        ranked_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )
        merged: list[RetrievedChunk] = []
        for cid in ranked_ids[:top_k]:
            v_score = vec_scores.get(cid, 0.0)
            b_score = bm25_scores.get(cid, 0.0)
            blended = round(0.6 * v_score + 0.4 * b_score, 4)
            merged.append(
                chunk_map[cid].model_copy(
                    update={"score": blended, "retrieval_method": "hybrid"}
                )
            )
        return merged

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using the selected retrieval mode."""
        active_mode = mode or self.default_mode
        if active_mode == "vector":
            results = self.store.query_vector(query, top_k=top_k)
        elif active_mode == "bm25":
            results = self._retrieve_bm25(query, top_k=top_k)
        elif active_mode == "hybrid":
            results = self._retrieve_hybrid(query, top_k=top_k)
        else:
            raise ValueError(f"Unsupported retrieval mode: {active_mode}")

        logger.info(
            "Retrieved chunks mode=%s count=%d top_score=%.4f",
            active_mode,
            len(results),
            results[0].score if results else 0.0,
        )
        return results

    def has_relevant_context(self, chunks: list[RetrievedChunk]) -> bool:
        """Check whether at least one chunk clears the similarity threshold."""
        if not chunks:
            return False
        return max(c.score for c in chunks) >= self.similarity_threshold
