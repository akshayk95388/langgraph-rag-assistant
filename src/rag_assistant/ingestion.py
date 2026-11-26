"""Turn uploaded files into text chunks ready for embedding."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import PurePath

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


class UnsupportedFileType(ValueError):
    pass


class EmptyDocument(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    text: str
    page: int | None  # 1-based page number for PDFs, None for plain text


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    text: str
    chunk_index: int
    page: int | None


def document_id_for(data: bytes) -> str:
    """Stable id derived from file content, so re-uploading a file replaces it."""
    return hashlib.sha256(data).hexdigest()[:16]


def load_pages(filename: str, data: bytes) -> list[Page]:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileType(f"'{suffix or filename}' is not supported. Use one of: {allowed}")

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [
            Page(text=(page.extract_text() or "").strip(), page=number)
            for number, page in enumerate(reader.pages, start=1)
        ]
    else:
        pages = [Page(text=data.decode("utf-8", errors="replace").strip(), page=None)]

    pages = [p for p in pages if p.text]
    if not pages:
        raise EmptyDocument(f"No extractable text found in '{filename}'")
    return pages


def chunk_pages(
    pages: list[Page],
    *,
    document_id: str,
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=min(chunk_overlap, chunk_size // 2),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{document_id}:{index}",
                    document_id=document_id,
                    source=source,
                    text=piece,
                    chunk_index=index,
                    page=page.page,
                )
            )
    return chunks
