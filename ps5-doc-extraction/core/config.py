"""Application settings loaded from environment variables and `.env`."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for ps5-doc-extraction."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    log_file: str = Field(default="logs/app.jsonl")

    # Offline mock toggle
    mock_llm: bool = Field(default=False)

    # LLM configuration
    llm_provider: Literal["ollama", "gemini", "groq", "mock"] = Field(default="ollama")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.2:3b")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.0-flash")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.1-8b-instant")

    # Upload & PDF thresholds
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)
    min_text_chars_for_pdf: int = Field(default=30, ge=1)
    enable_ocr: bool = Field(default=False)

    # Timeouts & retries
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    @property
    def resolved_gemini_api_key(self) -> str:
        """Return GEMINI_API_KEY or fallback GOOGLE_API_KEY from environment."""
        return self.gemini_api_key or os.environ.get("GOOGLE_API_KEY", "")

    @property
    def effective_llm_provider(self) -> str:
        """Return 'mock' when MOCK_LLM=1, otherwise configured provider."""
        return "mock" if self.mock_llm else self.llm_provider

    @property
    def log_path(self) -> Path:
        return Path(self.log_file)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
