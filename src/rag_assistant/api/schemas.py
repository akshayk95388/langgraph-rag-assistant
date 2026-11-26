"""Request and response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=2000, examples=["How many vacation days do I get?"]
    )
    top_k: int | None = Field(default=None, ge=1, le=50)


class CitationOut(BaseModel):
    ref: int = Field(description="The [n] marker used in the answer")
    document_id: str
    source: str
    page: int | None
    chunk_index: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    grounded: bool = Field(description="True when the answer cites at least one document")
    search_query: str = Field(description="The query actually sent to the vector store")
    trace: list[str] = Field(description="Graph nodes visited, in order")


class IngestResponse(BaseModel):
    document_id: str
    source: str
    chunks: int
    replaced: bool


class DocumentOut(BaseModel):
    document_id: str
    source: str
    chunks: int
    ingested_at: str


class DeleteResponse(BaseModel):
    document_id: str
    chunks_removed: int


class HealthResponse(BaseModel):
    status: str
    version: str
    documents: int
