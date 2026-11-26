"""FastAPI application factory.

Routes are defined inside `create_app` so tests can inject settings and a service with fake
models. This module avoids `from __future__ import annotations` on purpose: FastAPI needs the
real annotation objects of these nested functions to resolve their dependencies.
"""

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from rag_assistant import __version__
from rag_assistant.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    DeleteResponse,
    DocumentOut,
    HealthResponse,
    IngestResponse,
)
from rag_assistant.config import Settings, get_settings
from rag_assistant.ingestion import EmptyDocument, UnsupportedFileType
from rag_assistant.service import RAGService

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or RAGService.from_settings(settings)
        yield

    app = FastAPI(
        title="LangGraph RAG Assistant",
        version=__version__,
        description="Ask questions about your documents and get answers with cited sources.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def get_service(request: Request) -> RAGService:
        return request.app.state.service  # type: ignore[no-any-return]

    def require_api_key(key: Annotated[str | None, Security(_api_key_header)]) -> None:
        expected = settings.api_key.get_secret_value() if settings.api_key else ""
        if expected and not (key and secrets.compare_digest(key, expected)):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")

    Service = Annotated[RAGService, Depends(get_service)]
    protected = [Depends(require_api_key)]

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(svc: Service) -> HealthResponse:
        documents = await svc.list_documents()
        return HealthResponse(status="ok", version=__version__, documents=len(documents))

    @app.post(
        "/documents",
        response_model=list[IngestResponse],
        status_code=status.HTTP_201_CREATED,
        dependencies=protected,
        tags=["documents"],
    )
    async def upload_documents(
        svc: Service, files: Annotated[list[UploadFile], File(description="PDF, TXT or MD files")]
    ) -> list[IngestResponse]:
        limit = settings.max_upload_mb * 1024 * 1024
        results: list[IngestResponse] = []
        for upload in files:
            data = await upload.read()
            name = upload.filename or "upload.txt"
            if len(data) > limit:
                raise HTTPException(
                    413,
                    f"'{name}' is larger than {settings.max_upload_mb} MB",
                )
            try:
                result = await svc.ingest(name, data)
            except UnsupportedFileType as exc:
                raise HTTPException(415, str(exc)) from exc
            except EmptyDocument as exc:
                raise HTTPException(422, str(exc)) from exc
            results.append(IngestResponse(**asdict(result)))
        return results

    @app.get(
        "/documents", response_model=list[DocumentOut], dependencies=protected, tags=["documents"]
    )
    async def list_documents(svc: Service) -> list[DocumentOut]:
        return [DocumentOut(**asdict(d)) for d in await svc.list_documents()]

    @app.delete(
        "/documents/{document_id}",
        response_model=DeleteResponse,
        dependencies=protected,
        tags=["documents"],
    )
    async def delete_document(document_id: str, svc: Service) -> DeleteResponse:
        removed = await svc.delete_document(document_id)
        if not removed:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
        return DeleteResponse(document_id=document_id, chunks_removed=removed)

    @app.post("/ask", response_model=AskResponse, dependencies=protected, tags=["qa"])
    async def ask(body: AskRequest, svc: Service) -> AskResponse:
        result = await svc.ask(body.question.strip(), body.top_k)
        return AskResponse(
            answer=result.answer,
            citations=[CitationOut(**asdict(c)) for c in result.citations],
            grounded=result.grounded,
            search_query=result.search_query,
            trace=result.trace,
        )

    return app
