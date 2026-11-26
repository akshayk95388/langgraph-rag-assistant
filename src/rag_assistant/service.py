"""Application service: the one place that ties ingestion, storage and the agent together.

Both the HTTP API and the CLI call into this class, so behaviour stays identical.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from rag_assistant.agent import Citation, build_graph
from rag_assistant.config import Settings
from rag_assistant.ingestion import chunk_pages, document_id_for, load_pages
from rag_assistant.llm import ChatModel, Embedder, build_chat_model, build_embedder
from rag_assistant.vector_store import ChromaVectorStore, DocumentInfo, RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    source: str
    chunks: int
    replaced: bool


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool
    search_query: str
    trace: list[str]


class RAGService:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: ChatModel,
        embedder: Embedder,
        store: ChromaVectorStore,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self._graph: Any = build_graph(
            llm,
            self._retrieve,
            grade_documents=settings.grade_documents,
            max_rewrites=settings.max_query_rewrites,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGService:
        return cls(
            settings,
            llm=build_chat_model(settings),
            embedder=build_embedder(settings),
            store=ChromaVectorStore(settings.chroma_path, settings.collection_name),
        )

    async def ingest(self, filename: str, data: bytes) -> IngestResult:
        document_id = document_id_for(data)
        pages = load_pages(filename, data)
        chunks = chunk_pages(
            pages,
            document_id=document_id,
            source=filename,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = await self.embedder.embed([c.text for c in chunks])
        # Replace any earlier copy so a re-upload never leaves stale chunks behind.
        removed = await asyncio.to_thread(self.store.delete_document, document_id)
        await asyncio.to_thread(self.store.upsert, chunks, embeddings)
        logger.info("Ingested %s as %s (%d chunks)", filename, document_id, len(chunks))
        return IngestResult(document_id, filename, len(chunks), replaced=removed > 0)

    async def list_documents(self) -> list[DocumentInfo]:
        return await asyncio.to_thread(self.store.list_documents)

    async def delete_document(self, document_id: str) -> int:
        return await asyncio.to_thread(self.store.delete_document, document_id)

    async def ask(self, question: str, top_k: int | None = None) -> Answer:
        state = await self._graph.ainvoke(
            {
                "question": question,
                "top_k": top_k or self.settings.top_k,
                "rewrites": 0,
                "trace": [],
            }
        )
        return Answer(
            question=question,
            answer=state["answer"],
            citations=state.get("citations", []),
            grounded=state.get("grounded", False),
            search_query=state.get("search_query", question),
            trace=state.get("trace", []),
        )

    async def _retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        [embedding] = await self.embedder.embed([query])
        return await asyncio.to_thread(self.store.query, embedding, k)
