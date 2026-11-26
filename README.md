# LangGraph RAG Assistant

A document Q&A service that answers questions from your own files and shows exactly where
each answer came from. Upload policies, manuals or internal guides, ask a question in plain
English, and get a short answer with numbered citations pointing back to the source file and
page.

It is built with **FastAPI**, **LangGraph** and **Chroma**, and works with any
OpenAI-compatible model provider.

## The problem

Teams keep their knowledge in PDFs and docs that nobody has time to search. A plain chatbot
on top of an LLM will happily make up an answer. This project takes a stricter approach:

- It only answers from the documents you upload.
- Every claim in the answer is tied to a numbered source, and citations that point nowhere
  are stripped before the answer is returned.
- If nothing relevant is found, it retries once with a better search query, and then says
  plainly that it could not find the answer instead of guessing.

## Features

- Upload PDF, Markdown and text files through the API or the command line
- Chunking with overlap, embeddings through your provider, storage in a local Chroma database
- A LangGraph agent with retrieval, relevance grading, query rewriting, answer generation and
  citation checking as separate, testable steps
- Answers with numbered citations, source file, page number and a short snippet
- A `trace` field in every response showing which steps the agent took
- Re-uploading the same file replaces it rather than duplicating it
- Optional API key protection, CORS settings and an upload size limit
- Docker image and Compose file, CI workflow, typed code and an offline test suite

## Architecture

```mermaid
flowchart LR
    subgraph Client
        U[User or app]
    end

    subgraph API["FastAPI service"]
        R1["POST /documents"]
        R2["POST /ask"]
        S[RAGService]
    end

    subgraph Ingestion
        L[Loaders: PDF, MD, TXT] --> C[Text splitter]
    end

    subgraph Agent["LangGraph agent"]
        G[Graph]
    end

    U --> R1 --> S
    U --> R2 --> S
    S --> L
    C --> E[Embedding model]
    E --> V[(Chroma)]
    S --> G
    G <--> V
    G <--> M[Chat model]
```

The agent graph:

```mermaid
flowchart TD
    START([start]) --> retrieve
    retrieve --> grade
    grade -->|relevant passages found| generate
    grade -->|nothing relevant, retry left| rewrite_query
    grade -->|nothing relevant, no retries left| no_answer
    rewrite_query --> retrieve
    generate --> cite
    cite --> END([end])
    no_answer --> END
```

| Step | What it does |
| --- | --- |
| `retrieve` | Embeds the question (or the rewritten query) and pulls the top matches from Chroma |
| `grade` | Asks the model which passages actually help. If the model returns something unparseable, all passages are kept so a flaky grader never blocks an answer |
| `rewrite_query` | Turns a vague question into a sharper search query and searches again |
| `generate` | Writes the answer from the relevant passages only, with `[n]` markers |
| `cite` | Maps each marker to its source, removes markers that point to nothing and marks the answer as grounded or not |
| `no_answer` | Returns a clear "not found" message |

## Project structure

```
src/rag_assistant/
├── agent/
│   ├── graph.py        # LangGraph wiring and routing
│   ├── nodes.py        # one async function per step
│   ├── prompts.py      # all prompt text in one place
│   └── state.py        # typed graph state
├── api/
│   ├── app.py          # FastAPI app factory and routes
│   └── schemas.py      # request and response models
├── cli.py              # rag-assistant ingest / ask
├── config.py           # settings from environment variables
├── ingestion.py        # file loading and chunking
├── llm.py              # chat and embedding clients behind small protocols
├── service.py          # ties everything together
└── vector_store.py     # Chroma wrapper
sample_docs/            # policies of a fictional company, Harborview Supply Co., to try it with
tests/                  # offline tests with fake models
```

## Getting started

### Requirements

- Python 3.11 or newer
- An API key for an OpenAI-compatible provider, or a local model server such as Ollama

### Run locally

```bash
git clone https://github.com/akshayk95388/langgraph-rag-assistant.git
cd langgraph-rag-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# open .env and set LLM_API_KEY (and LLM_MODEL if you want a different model)

rag-assistant ingest sample_docs
uvicorn rag_assistant.main:app --reload
```

The interactive API docs are then at http://localhost:8000/docs.

### Run with Docker

```bash
cp .env.example .env   # then set LLM_API_KEY
docker compose up --build
```

The Chroma data lives in a named volume, so it survives restarts.

### Using a different model provider

The service only needs an OpenAI-compatible endpoint, so switching providers is a matter of
changing three variables. For example, with a local Ollama server:

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=llama3.1
EMBEDDING_MODEL=nomic-embed-text
```

To use a provider without an OpenAI-compatible API, implement the two small protocols in
`llm.py` (`ChatModel.complete` and `Embedder.embed`) and pass your classes to `RAGService`.

## API examples

Upload documents:

```bash
curl -X POST http://localhost:8000/documents \
  -F "files=@sample_docs/employee-handbook.md" \
  -F "files=@sample_docs/expense-policy.md"
```

```json
[
  {"document_id": "684169c387bdbf64", "source": "employee-handbook.md", "chunks": 2, "replaced": false},
  {"document_id": "c58312cac6120f52", "source": "expense-policy.md", "chunks": 1, "replaced": false}
]
```

Ask a question:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days can I carry over?"}'
```

```json
{
  "answer": "You can carry over up to 5 unused vacation days into the next year, and they expire on March 31 [1].",
  "citations": [
    {
      "ref": 1,
      "document_id": "684169c387bdbf64",
      "source": "employee-handbook.md",
      "page": null,
      "chunk_index": 0,
      "snippet": "# Harborview Supply Co. Employee Handbook ## Working hours Our core hours are 10:00 to 16:00 local time..."
    }
  ],
  "grounded": true,
  "search_query": "How many vacation days can I carry over?",
  "trace": ["retrieve", "grade", "generate", "cite"]
}
```

The answer text depends on the model you use. Document ids are derived from file content, so
they only change when a file changes.

Other endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness check with the number of indexed documents |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{document_id}` | Remove a document and all its chunks |

If `API_KEY` is set, send it as an `X-API-Key` header on every route except `/health`.

### Command line

```bash
rag-assistant ingest ./policies ./manuals/handbook.pdf
rag-assistant ask "What is the hotel limit in major cities?"
```

## Configuration

All settings come from environment variables (or `.env`). The most useful ones:

| Variable | Default | Notes |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `LLM_API_KEY` | empty | Required for hosted providers |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model name |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Uses the chat endpoint unless `EMBEDDING_BASE_URL` is set |
| `CHROMA_PATH` | `data/chroma` | Where the vector database is stored |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters per chunk and overlap |
| `TOP_K` | `5` | Passages retrieved per search |
| `GRADE_DOCUMENTS` | `true` | Turn off to save one model call per question |
| `MAX_QUERY_REWRITES` | `1` | Retries with a rewritten query before giving up |
| `API_KEY` | empty | Enables `X-API-Key` authentication |

See `.env.example` for the full list.

## Tests

```bash
pytest
```

The tests run fully offline. A hashing embedder and a scripted chat model stand in for the
real providers, while Chroma, the text splitter and the LangGraph graph run for real. The
suite covers ingestion, the vector store, every route through the graph (answer, rewrite and
give up, grader failure, empty index, invalid citations) and the HTTP API including
authentication.

Linting and type checks:

```bash
ruff check . && ruff format --check .
mypy src
```

## Extending it for a real project

This repository is a solid base rather than a finished product. Typical next steps for a
production deployment:

- **More sources:** Word and HTML loaders, Google Drive, SharePoint, Notion or Confluence
  sync, and OCR for scanned PDFs.
- **Better retrieval:** hybrid search (BM25 plus vectors), a reranker, metadata filters per
  department or document type, and parent-child chunking for long manuals.
- **Conversation memory:** a LangGraph checkpointer so follow-up questions keep context.
- **Streaming:** stream tokens and intermediate steps to the UI over server-sent events.
- **Access control:** per-user or per-team document permissions enforced at retrieval time.
- **Scale:** swap Chroma for pgvector, Qdrant or a managed vector database, and move
  ingestion to a background worker queue.
- **Quality tracking:** an evaluation set of real questions, answer scoring, and tracing
  with LangSmith or OpenTelemetry.

## License

MIT. See [LICENSE](LICENSE).
