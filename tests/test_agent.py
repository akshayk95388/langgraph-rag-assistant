"""Behaviour of the LangGraph agent, run end to end against real Chroma and fake models."""

import json

from rag_assistant.agent.prompts import NO_ANSWER
from rag_assistant.service import RAGService
from tests.conftest import SAMPLE_DOCS
from tests.fakes import ScriptedChat


async def _ingest_samples(service: RAGService) -> None:
    for path in sorted(SAMPLE_DOCS.glob("*")):
        await service.ingest(path.name, path.read_bytes())


async def test_answers_with_citations_from_the_right_document(
    service: RAGService, chat: ScriptedChat
) -> None:
    await _ingest_samples(service)

    result = await service.ask("How many paid vacation days do full-time employees get?")

    assert result.grounded is True
    assert result.trace == ["retrieve", "grade", "generate", "cite"]
    assert result.citations[0].ref == 1
    assert result.citations[0].source == "employee-handbook.md"
    assert chat.calls == ["grade", "answer"]


async def test_invalid_citation_markers_are_removed(
    service: RAGService, chat: ScriptedChat
) -> None:
    await _ingest_samples(service)
    chat.handlers["answer"] = lambda _s, _u: "Twenty days [1], see also [9]."

    result = await service.ask("How many vacation days?")

    assert result.answer == "Twenty days [1], see also."
    assert [c.ref for c in result.citations] == [1]


async def test_rewrites_query_once_then_gives_up(service: RAGService, chat: ScriptedChat) -> None:
    await _ingest_samples(service)
    chat.handlers["grade"] = lambda _s, _u: json.dumps({"relevant": []})
    chat.handlers["rewrite"] = lambda _s, _u: "office pet policy dogs"

    result = await service.ask("Can I bring my dog to the office?")

    assert result.answer == NO_ANSWER
    assert result.grounded is False
    assert result.citations == []
    assert result.search_query == "office pet policy dogs"
    assert result.trace == ["retrieve", "grade", "rewrite_query", "retrieve", "grade", "no_answer"]


async def test_grader_garbage_fails_open(service: RAGService, chat: ScriptedChat) -> None:
    await _ingest_samples(service)
    chat.handlers["grade"] = lambda _s, _u: "Sure! Passages 1 and 2 look useful."

    result = await service.ask("What is the hotel limit in major cities?")

    assert result.grounded is True
    assert "generate" in result.trace


async def test_empty_knowledge_base_returns_no_answer(
    service: RAGService, chat: ScriptedChat
) -> None:
    result = await service.ask("Anything at all?")

    assert result.answer == NO_ANSWER
    assert "answer" not in chat.calls


async def test_reingesting_a_file_replaces_its_chunks(service: RAGService) -> None:
    path = SAMPLE_DOCS / "expense-policy.md"
    first = await service.ingest(path.name, path.read_bytes())
    second = await service.ingest(path.name, path.read_bytes())

    assert first.replaced is False
    assert second.replaced is True
    assert service.store.count() == first.chunks
