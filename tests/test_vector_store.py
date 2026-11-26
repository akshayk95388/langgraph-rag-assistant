from rag_assistant.ingestion import Chunk
from rag_assistant.vector_store import ChromaVectorStore


def _chunk(doc: str, index: int, text: str, page: int | None = None) -> Chunk:
    return Chunk(
        id=f"{doc}:{index}",
        document_id=doc,
        source=f"{doc}.pdf",
        text=text,
        chunk_index=index,
        page=page,
    )


def test_query_returns_closest_chunk_first(store: ChromaVectorStore) -> None:
    store.upsert(
        [_chunk("a", 0, "alpha", page=3), _chunk("b", 0, "beta")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    results = store.query([0.9, 0.1, 0.0], k=2)

    assert [r.id for r in results] == ["a:0", "b:0"]
    assert results[0].page == 3
    assert results[1].page is None
    assert results[0].score > results[1].score


def test_query_on_empty_store_returns_nothing(store: ChromaVectorStore) -> None:
    assert store.query([1.0, 0.0], k=3) == []


def test_list_and_delete_documents(store: ChromaVectorStore) -> None:
    store.upsert(
        [_chunk("a", 0, "one"), _chunk("a", 1, "two"), _chunk("b", 0, "three")],
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
    )
    docs = {d.document_id: d.chunks for d in store.list_documents()}
    assert docs == {"a": 2, "b": 1}

    assert store.delete_document("a") == 2
    assert store.delete_document("a") == 0
    assert [d.document_id for d in store.list_documents()] == ["b"]
