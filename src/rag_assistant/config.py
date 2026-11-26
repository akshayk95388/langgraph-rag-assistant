"""Application settings, loaded from environment variables or a `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Chat model. Any OpenAI-compatible endpoint works: OpenAI, Azure OpenAI (v1 API),
    # OpenRouter, Groq, Together, or a local server such as Ollama, vLLM or LM Studio.
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 60.0

    # Embedding model. Falls back to the chat endpoint and key when left empty.
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-small"

    # Vector store
    chroma_path: Path = Path("data/chroma")
    collection_name: str = "documents"

    # Ingestion
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    max_upload_mb: int = Field(default=20, ge=1)

    # Agent behaviour
    top_k: int = Field(default=5, ge=1, le=50)
    grade_documents: bool = True
    max_query_rewrites: int = Field(default=1, ge=0, le=3)

    # API
    api_key: SecretStr | None = None
    cors_origins: list[str] = Field(default_factory=list)
    log_level: str = "INFO"

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

    @property
    def resolved_embedding_api_key(self) -> SecretStr:
        return self.embedding_api_key or self.llm_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
