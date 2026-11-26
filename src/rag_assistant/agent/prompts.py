"""Prompt templates. Kept in one place so they are easy to tune per client."""

GRADER_SYSTEM = """You check whether retrieved passages help answer a user's question.
Return only a JSON object of the form {"relevant": [<passage numbers>]}.
Include a passage if it contains information that helps answer the question, even partly.
Return {"relevant": []} if none of them help."""

REWRITE_SYSTEM = """You improve search queries for a document search engine.
Rewrite the user's question as a short, specific search query using likely keywords
and synonyms from formal documents. Return only the query text, nothing else."""

ANSWER_SYSTEM = """You answer questions using only the numbered context passages provided.
Rules:
- Cite every factual sentence with the passage number in square brackets, like [1] or [2][3].
- Use only the passages. If they do not contain the answer, say you could not find it.
- Be concise and direct. Do not mention "passages" or "context" in the answer."""

NO_ANSWER = (
    "I couldn't find an answer to that in the uploaded documents. "
    "Try rephrasing the question or uploading the document that covers it."
)


def format_passages(passages: list[tuple[int, str, str]]) -> str:
    """Render (number, source label, text) tuples as a numbered context block."""
    return "\n\n".join(f"[{n}] ({label})\n{text}" for n, label, text in passages)
