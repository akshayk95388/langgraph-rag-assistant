"""ASGI entry point: `uvicorn rag_assistant.main:app`."""

from rag_assistant.api import create_app

app = create_app()
