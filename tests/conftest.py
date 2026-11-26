from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_assistant.api import create_app
from rag_assistant.config import Settings
from rag_assistant.service import RAGService
from rag_assistant.vector_store import ChromaVectorStore
from tests.fakes import HashingEmbedder, ScriptedChat

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        chroma_path=tmp_path / "chroma",
        chunk_size=400,
        chunk_overlap=50,
        top_k=4,
    )


@pytest.fixture
def chat() -> ScriptedChat:
    return ScriptedChat()


@pytest.fixture
def store(settings: Settings) -> ChromaVectorStore:
    return ChromaVectorStore(settings.chroma_path, settings.collection_name)


@pytest.fixture
def service(settings: Settings, chat: ScriptedChat, store: ChromaVectorStore) -> RAGService:
    return RAGService(settings, llm=chat, embedder=HashingEmbedder(), store=store)


@pytest.fixture
def client(settings: Settings, service: RAGService) -> TestClient:
    with TestClient(create_app(settings, service)) as test_client:
        yield test_client  # type: ignore[misc]
