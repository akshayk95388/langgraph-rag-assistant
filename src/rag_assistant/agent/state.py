"""State that flows through the LangGraph graph."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from rag_assistant.vector_store import RetrievedChunk


@dataclass(frozen=True)
class Citation:
    ref: int  # the [n] marker used in the answer
    document_id: str
    source: str
    page: int | None
    chunk_index: int
    snippet: str


class AgentState(TypedDict, total=False):
    question: str
    search_query: str
    top_k: int
    retrieved: list[RetrievedChunk]
    relevant: list[RetrievedChunk]
    rewrites: int
    draft_answer: str
    answer: str
    citations: list[Citation]
    grounded: bool
    # Each node appends its name, which gives the API a readable trace of the run.
    trace: Annotated[list[str], operator.add]
