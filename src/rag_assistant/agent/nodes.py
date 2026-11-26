"""Graph nodes. Each node is a small async function that returns a partial state update."""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from rag_assistant.agent import prompts
from rag_assistant.agent.state import AgentState, Citation
from rag_assistant.llm import ChatModel, extract_json
from rag_assistant.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

Retriever = Callable[[str, int], Awaitable[list[RetrievedChunk]]]

_CITATION = re.compile(r"\[(\d+)\]")
_SNIPPET_CHARS = 280


def source_label(chunk: RetrievedChunk) -> str:
    return f"{chunk.source}, page {chunk.page}" if chunk.page else chunk.source


@dataclass
class Nodes:
    llm: ChatModel
    retriever: Retriever
    grade_documents_enabled: bool = True
    max_rewrites: int = 1

    async def retrieve(self, state: AgentState) -> AgentState:
        query = state.get("search_query") or state["question"]
        chunks = await self.retriever(query, state.get("top_k", 5))
        return {"retrieved": chunks, "trace": ["retrieve"]}

    async def grade(self, state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])
        if not retrieved or not self.grade_documents_enabled:
            return {"relevant": retrieved, "trace": ["grade"]}

        passages = [(i, source_label(c), c.text) for i, c in enumerate(retrieved, start=1)]
        reply = await self.llm.complete(
            [
                {"role": "system", "content": prompts.GRADER_SYSTEM},
                {
                    "role": "user",
                    "content": f"Question: {state['question']}\n\n"
                    f"{prompts.format_passages(passages)}",
                },
            ]
        )
        try:
            keep = {int(n) for n in extract_json(reply).get("relevant", [])}
        except (ValueError, TypeError):
            # A grader that returns junk should not block an answer. Fail open and let
            # the answer step decide, since it is told to use only what it was given.
            logger.warning("Grader returned unparseable output, keeping all passages")
            return {"relevant": retrieved, "trace": ["grade"]}

        relevant = [c for i, c in enumerate(retrieved, start=1) if i in keep]
        return {"relevant": relevant, "trace": ["grade"]}

    def route_after_grade(self, state: AgentState) -> str:
        if state.get("relevant"):
            return "generate"
        if state.get("rewrites", 0) < self.max_rewrites:
            return "rewrite_query"
        return "no_answer"

    async def rewrite_query(self, state: AgentState) -> AgentState:
        reply = await self.llm.complete(
            [
                {"role": "system", "content": prompts.REWRITE_SYSTEM},
                {"role": "user", "content": state["question"]},
            ]
        )
        query = reply.strip().strip('"').strip() or state["question"]
        return {
            "search_query": query,
            "rewrites": state.get("rewrites", 0) + 1,
            "trace": ["rewrite_query"],
        }

    async def generate(self, state: AgentState) -> AgentState:
        relevant = state["relevant"]
        passages = [(i, source_label(c), c.text) for i, c in enumerate(relevant, start=1)]
        reply = await self.llm.complete(
            [
                {"role": "system", "content": prompts.ANSWER_SYSTEM},
                {
                    "role": "user",
                    "content": f"Context:\n{prompts.format_passages(passages)}\n\n"
                    f"Question: {state['question']}",
                },
            ]
        )
        return {"draft_answer": reply.strip(), "trace": ["generate"]}

    async def cite(self, state: AgentState) -> AgentState:
        """Map [n] markers to sources and drop any marker that points nowhere."""
        relevant = state["relevant"]
        draft = state.get("draft_answer", "")

        def keep_valid(match: re.Match[str]) -> str:
            n = int(match.group(1))
            return match.group(0) if 1 <= n <= len(relevant) else ""

        answer = re.sub(r"[ \t]+([.,;:])", r"\1", _CITATION.sub(keep_valid, draft)).strip()

        used: list[int] = []
        for match in _CITATION.finditer(answer):
            n = int(match.group(1))
            if n not in used:
                used.append(n)

        citations = [_citation(n, relevant[n - 1]) for n in used]
        return {
            "answer": answer or prompts.NO_ANSWER,
            "citations": citations,
            "grounded": bool(citations),
            "trace": ["cite"],
        }

    async def no_answer(self, state: AgentState) -> AgentState:
        return {
            "answer": prompts.NO_ANSWER,
            "citations": [],
            "grounded": False,
            "trace": ["no_answer"],
        }


def _citation(ref: int, chunk: RetrievedChunk) -> Citation:
    snippet = " ".join(chunk.text.split())
    if len(snippet) > _SNIPPET_CHARS:
        snippet = snippet[:_SNIPPET_CHARS].rsplit(" ", 1)[0] + "..."
    return Citation(
        ref=ref,
        document_id=chunk.document_id,
        source=chunk.source,
        page=chunk.page,
        chunk_index=chunk.chunk_index,
        snippet=snippet,
    )
