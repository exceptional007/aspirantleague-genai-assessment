"""Embedding provider implementations with offline mock and local Ollama support."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from abc import ABC, abstractmethod

import httpx

from config import Settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when an embedding provider fails."""


class BaseEmbedder(ABC):
    """Abstract base class for text embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into float vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]


class MockEmbedder(BaseEmbedder):
    """Deterministic offline embedder using hashed word + trigram features.

    Produces L2-normalized vectors so cosine similarity reflects lexical overlap
    for offline unit tests without any external model or network call.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        # Word unigrams (higher weight) + character 3-grams
        features: list[tuple[str, float]] = [(f"w:{tok}", 2.0) for tok in tokens]
        joined = " ".join(tokens)
        for i in range(max(0, len(joined) - 2)):
            features.append((f"c:{joined[i : i + 3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OllamaEmbedder(BaseEmbedder):
    """Local Ollama embedding provider via HTTP API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def _embed_single(self, client: httpx.Client, text: str) -> list[float]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
                resp.raise_for_status()
                data = resp.json()
                embedding = data.get("embedding")
                if not isinstance(embedding, list) or not embedding:
                    raise EmbeddingError(f"Invalid Ollama embedding response: {data}")
                return [float(x) for x in embedding]
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Ollama embedding attempt %d/%d failed: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
        raise EmbeddingError(f"Ollama embedding failed after retries: {last_exc}") from last_exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=self.timeout) as client:
            return [self._embed_single(client, text) for text in texts]


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini free-tier REST embedding provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise EmbeddingError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required when EMBEDDING_PROVIDER=gemini."
            )
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:batchEmbedContents"
        )
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text}]},
                }
                for text in batch
            ]
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                embeddings = resp.json().get("embeddings") or []
                if len(embeddings) != len(batch):
                    raise EmbeddingError(
                        f"Expected {len(batch)} Gemini embeddings, got {len(embeddings)}."
                    )
                return [[float(x) for x in item["values"]] for item in embeddings]
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Gemini batch embedding attempt %d/%d failed: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
        raise EmbeddingError(f"Gemini embedding failed after retries: {last_exc}") from last_exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        batch_size = 50
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), batch_size):
                all_vectors.extend(self._embed_batch(client, texts[start : start + batch_size]))
        return all_vectors


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local HuggingFace SentenceTransformer embedder (optional dependency)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. "
                "Install it or set EMBEDDING_PROVIDER=ollama or MOCK_LLM=1."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]


def get_embedder(settings: Settings) -> BaseEmbedder:
    """Factory returning the configured embedder."""
    provider = settings.effective_embedding_provider
    logger.info("Initializing embedder provider=%s", provider)
    if provider == "mock":
        return MockEmbedder()
    if provider == "ollama":
        return OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "gemini":
        return GeminiEmbedder(
            api_key=settings.resolved_gemini_api_key,
            model=settings.gemini_embed_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(settings.sentence_transformer_model)
    raise EmbeddingError(f"Unknown embedding provider: {provider}")
