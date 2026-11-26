.PHONY: install dev test lint format typecheck run ingest docker

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check . --fix

typecheck:
	mypy src

run:
	uvicorn rag_assistant.main:app --reload

ingest:
	rag-assistant ingest sample_docs

docker:
	docker compose up --build
