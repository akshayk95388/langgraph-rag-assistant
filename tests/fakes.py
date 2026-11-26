"""Offline stand-ins for the LLM and embedding provider.

`HashingEmbedder` produces deterministic bag-of-words vectors, so similar texts really do
land near each other and retrieval behaves sensibly without any network calls.
`ScriptedChat` answers based on which prompt it receives, which keeps tests readable.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable

from rag_assistant.llm import Message

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions
        self.calls = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


Handler = Callable[[str, str], str]


class ScriptedChat:
    """Routes each call to a handler by prompt type: 'grade', 'rewrite' or 'answer'."""

    def __init__(
        self,
        *,
        grade: Handler | None = None,
        rewrite: Handler | None = None,
        answer: Handler | None = None,
    ) -> None:
        self.handlers = {
            "grade": grade or (lambda _s, _u: '{"relevant": [1]}'),
            "rewrite": rewrite or (lambda _s, u: u),
            "answer": answer or (lambda _s, _u: "Here is the answer [1]."),
        }
        self.calls: list[str] = []

    async def complete(self, messages: list[Message]) -> str:
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("You check whether"):
            kind = "grade"
        elif system.startswith("You improve search queries"):
            kind = "rewrite"
        else:
            kind = "answer"
        self.calls.append(kind)
        return self.handlers[kind](system, user)
