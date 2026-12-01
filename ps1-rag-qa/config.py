"""Application configuration and structured logging setup."""

from __future__ import annotations

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Offline mock toggle
    mock_llm: bool = Field(default=False)

    # LLM settings
    llm_provider: Literal["ollama", "gemini", "groq", "mock"] = Field(default="ollama")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2:3b")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.0-flash")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.1-8b-instant")

    # Embedding settings
    embedding_provider: Literal["ollama", "gemini", "sentence_transformers", "mock"] = Field(
        default="ollama"
    )
    ollama_embed_model: str = Field(default="nomic-embed-text")
    gemini_embed_model: str = Field(default="gemini-embedding-001")
    sentence_transformer_model: str = Field(default="all-MiniLM-L6-v2")

    # Storage & RAG parameters
    chroma_persist_dir: str = Field(default="data/chroma_db")
    chunk_size: int = Field(default=650, ge=200, le=2000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    top_k: int = Field(default=4, ge=1, le=20)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    dedup_similarity_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = Field(default="hybrid")

    # Network timeouts & retries
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    @property
    def resolved_gemini_api_key(self) -> str:
        """Return GEMINI_API_KEY or fallback GOOGLE_API_KEY from environment."""
        return self.gemini_api_key or os.environ.get("GOOGLE_API_KEY", "")

    @property
    def effective_llm_provider(self) -> str:
        """Return 'mock' when MOCK_LLM is enabled, otherwise configured provider."""
        return "mock" if self.mock_llm else self.llm_provider

    @property
    def effective_embedding_provider(self) -> str:
        """Return 'mock' when MOCK_LLM is enabled, otherwise configured provider."""
        return "mock" if self.mock_llm else self.embedding_provider

    @property
    def persist_path(self) -> Path:
        """Resolved Path for ChromaDB persistence."""
        return Path(self.chroma_persist_dir)


class StructuredFormatter(logging.Formatter):
    """Simple structured key-value log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S")
        base = (
            f"ts={timestamp} level={record.levelname} "
            f"logger={record.name} msg={record.getMessage()!r}"
        )
        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            base += f" exc={exc_text!r}"
        return base


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with structured formatting."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(StructuredFormatter())


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    setup_logging(settings.log_level)
    return settings
