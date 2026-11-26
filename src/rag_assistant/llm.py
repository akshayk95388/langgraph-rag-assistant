"""Model clients.

The agent depends on two small protocols, `ChatModel` and `Embedder`, instead of a
specific vendor SDK. The default implementations talk to any OpenAI-compatible API,
and you can plug in another provider by implementing the same two methods.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from openai import AsyncOpenAI

from rag_assistant.config import Settings

Message = dict[str, str]


class ChatModel(Protocol):
    async def complete(self, messages: list[Message]) -> str:
        """Return the assistant's reply for a list of chat messages."""
        ...


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        ...


class OpenAICompatibleChat:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key or "not-set", timeout=timeout)
        self._model = model
        self._temperature = temperature

    async def complete(self, messages: list[Message]) -> str:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self._temperature,
        )
        return response.choices[0].message.content or ""


class OpenAICompatibleEmbeddings:
    def __init__(self, *, base_url: str, api_key: str, model: str, batch_size: int = 64) -> None:
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key or "not-set")
        self._model = model
        self._batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = await self._client.embeddings.create(model=self._model, input=batch)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors


def build_chat_model(settings: Settings) -> ChatModel:
    return OpenAICompatibleChat(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def build_embedder(settings: Settings) -> Embedder:
    return OpenAICompatibleEmbeddings(
        base_url=settings.resolved_embedding_base_url,
        api_key=settings.resolved_embedding_api_key.get_secret_value(),
        model=settings.embedding_model,
    )


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply.

    Models often wrap JSON in prose or Markdown fences, so we look for the outermost
    braces rather than trusting the whole reply. Raises `ValueError` when nothing parses.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    match = _JSON_BLOCK.search(cleaned)
    if not match:
        raise ValueError("no JSON object found in model output")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    return data
