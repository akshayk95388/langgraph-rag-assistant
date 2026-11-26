"""Thin wrapper around a persistent Chroma collection.

Embeddings are computed by our own `Embedder`, so Chroma never downloads a model
and the embedding provider stays swappable.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_assistant.ingestion import Chunk

_NO_PAGE = -1  # Chroma metadata values cannot be None


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    document_id: str
    source: str
    text: str
    chunk_index: int
    page: int | None
    score: float  # cosine similarity, higher is closer


@dataclass(frozen=True)
class DocumentInfo:
    document_id: str
    source: str
    chunks: int
    ingested_at: str


class ChromaVectorStore:
    def __init__(self, path: Path, collection_name: str = "documents") -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self._collection.count())

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        ingested_at = datetime.now(UTC).isoformat(timespec="seconds")
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,  # type: ignore[arg-type]
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "document_id": c.document_id,
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    "page": c.page if c.page is not None else _NO_PAGE,
                    "ingested_at": ingested_at,
                }
                for c in chunks
            ],
        )

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],  # type: ignore[arg-type]
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        docs = (result["documents"] or [[]])[0]
        metas = (result["metadatas"] or [[]])[0]
        distances = (result["distances"] or [[]])[0]
        return [
            _to_retrieved(chunk_id, text, meta, distance)
            for chunk_id, text, meta, distance in zip(ids, docs, metas, distances, strict=True)
        ]

    def delete_document(self, document_id: str) -> int:
        existing = self._collection.get(where={"document_id": document_id}, include=[])
        removed = len(existing["ids"])
        if removed:
            self._collection.delete(where={"document_id": document_id})
        return removed

    def list_documents(self) -> list[DocumentInfo]:
        records = self._collection.get(include=["metadatas"])
        grouped: dict[str, list[Any]] = defaultdict(list)
        for meta in records["metadatas"] or []:
            grouped[str(meta["document_id"])].append(meta)
        return sorted(
            (
                DocumentInfo(
                    document_id=doc_id,
                    source=str(metas[0]["source"]),
                    chunks=len(metas),
                    ingested_at=str(metas[0]["ingested_at"]),
                )
                for doc_id, metas in grouped.items()
            ),
            key=lambda d: d.source.lower(),
        )


def _to_retrieved(chunk_id: str, text: str, meta: Any, distance: float) -> RetrievedChunk:
    page = int(meta["page"])
    return RetrievedChunk(
        id=chunk_id,
        document_id=str(meta["document_id"]),
        source=str(meta["source"]),
        text=text,
        chunk_index=int(meta["chunk_index"]),
        page=None if page == _NO_PAGE else page,
        score=round(1.0 - float(distance), 4),
    )
