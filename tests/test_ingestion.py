import pytest

from rag_assistant.ingestion import (
    EmptyDocument,
    UnsupportedFileType,
    chunk_pages,
    document_id_for,
    load_pages,
)


def test_text_files_load_as_a_single_page() -> None:
    pages = load_pages("notes.md", b"# Title\n\nSome content.")
    assert len(pages) == 1
    assert pages[0].page is None
    assert "Some content." in pages[0].text


def test_unsupported_extension_is_rejected() -> None:
    with pytest.raises(UnsupportedFileType):
        load_pages("sheet.xlsx", b"binary")


def test_blank_file_is_rejected() -> None:
    with pytest.raises(EmptyDocument):
        load_pages("empty.txt", b"   \n  ")


def test_document_id_is_stable_for_identical_content() -> None:
    assert document_id_for(b"same") == document_id_for(b"same")
    assert document_id_for(b"same") != document_id_for(b"different")


def test_chunks_respect_size_and_keep_order() -> None:
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    pages = load_pages("long.txt", text.encode())
    chunks = chunk_pages(
        pages, document_id="doc1", source="long.txt", chunk_size=300, chunk_overlap=30
    )

    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].id == "doc1:0"
    assert chunks[0].text.startswith("Paragraph 0.")
