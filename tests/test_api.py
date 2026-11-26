from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from rag_assistant.api import create_app
from rag_assistant.config import Settings
from rag_assistant.service import RAGService
from tests.conftest import SAMPLE_DOCS


def _upload(client: TestClient, *paths: Path, headers: dict[str, str] | None = None):  # type: ignore[no-untyped-def]
    files = [("files", (p.name, p.read_bytes(), "text/plain")) for p in paths]
    return client.post("/documents", files=files, headers=headers or {})


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_list_ask_delete_flow(client: TestClient) -> None:
    upload = _upload(
        client, SAMPLE_DOCS / "employee-handbook.md", SAMPLE_DOCS / "expense-policy.md"
    )
    assert upload.status_code == 201
    created = upload.json()
    assert [d["source"] for d in created] == ["employee-handbook.md", "expense-policy.md"]

    listed = client.get("/documents").json()
    assert {d["source"] for d in listed} == {"employee-handbook.md", "expense-policy.md"}

    answer = client.post("/ask", json={"question": "What is the daily meal allowance?"})
    assert answer.status_code == 200
    body = answer.json()
    assert body["grounded"] is True
    assert body["citations"][0]["ref"] == 1
    assert body["trace"][-1] == "cite"

    doc_id = created[0]["document_id"]
    deleted = client.delete(f"/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_rejects_unsupported_file_type(client: TestClient) -> None:
    files = [("files", ("data.xlsx", b"binary", "application/octet-stream"))]
    assert client.post("/documents", files=files).status_code == 415


def test_validates_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_api_key_is_enforced_when_configured(settings: Settings, service: RAGService) -> None:
    secured = settings.model_copy(update={"api_key": SecretStr("test-key")})
    with TestClient(create_app(secured, service)) as client:
        assert client.get("/documents").status_code == 401
        assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/documents", headers={"X-API-Key": "test-key"}).status_code == 200
        assert client.get("/health").status_code == 200
