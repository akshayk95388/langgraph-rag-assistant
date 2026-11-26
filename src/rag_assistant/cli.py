"""Command line interface for bulk ingestion and quick questions.

rag-assistant ingest ./sample_docs
rag-assistant ask "How many vacation days do new employees get?"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rag_assistant.config import get_settings
from rag_assistant.ingestion import SUPPORTED_EXTENSIONS, EmptyDocument
from rag_assistant.service import RAGService


async def _ingest(service: RAGService, paths: list[Path]) -> int:
    files = [
        f
        for p in paths
        for f in (sorted(p.rglob("*")) if p.is_dir() else [p])
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        print("No supported files found.", file=sys.stderr)
        return 1
    for file in files:
        try:
            result = await service.ingest(file.name, file.read_bytes())
        except EmptyDocument as exc:
            print(f"skipped  {file.name}: {exc}")
            continue
        print(f"ingested {result.source}: {result.chunks} chunks ({result.document_id})")
    return 0


async def _ask(service: RAGService, question: str) -> int:
    result = await service.ask(question)
    print(result.answer)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            page = f", page {c.page}" if c.page else ""
            print(f"  [{c.ref}] {c.source}{page}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Ingest files or folders")
    ingest.add_argument("paths", nargs="+", type=Path)
    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    args = parser.parse_args(argv)

    service = RAGService.from_settings(get_settings())
    if args.command == "ingest":
        return asyncio.run(_ingest(service, args.paths))
    return asyncio.run(_ask(service, args.question))


if __name__ == "__main__":
    raise SystemExit(main())
