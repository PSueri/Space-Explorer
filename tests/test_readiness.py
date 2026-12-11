from datetime import UTC, datetime
from types import SimpleNamespace

import httpx2
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from backend.app.core.settings import Settings
from backend.app.integrations import local_retrieval
from backend.app.integrations.local_retrieval import LocalDocumentRetriever
from backend.app.main import create_app
from backend.app.models.retrieval import IndexManifest, RetrievalReadiness


@pytest.fixture
def indexed_retriever(tmp_path):
    settings = Settings(
        _env_file=None,
        embedding_model="test-embedding",
    )
    index_directory = tmp_path / "index"
    index_directory.mkdir()

    client = QdrantClient(path=str(index_directory / "database"))

    try:
        client.create_collection(
            collection_name="test_collection",
            vectors_config=models.VectorParams(
                size=3,
                distance=models.Distance.COSINE,
            ),
        )
        client.upsert(
            collection_name="test_collection",
            points=[
                models.PointStruct(
                    id=1,
                    vector=[1.0, 0.0, 0.0],
                )
            ],
        )
    finally:
        client.close()

    manifest = IndexManifest(
        collection_name="test_collection",
        embedding_model=settings.embedding_model,
        embedding_digest="test-digest",
        vector_dimension=3,
        created_at=datetime.now(UTC),
        document_prefix=settings.embedding_document_prefix,
        query_prefix=settings.embedding_query_prefix,
        embedding_context_size=settings.embedding_context_size,
    )
    (index_directory / "current.json").write_text(
        manifest.model_dump_json(),
        encoding="utf-8",
    )

    return LocalDocumentRetriever(
        settings,
        index_directory=index_directory,
    )


@pytest.fixture
def ollama_metadata(monkeypatch):
    state = {
        "available": True,
        "digest": "test-digest",
    }
    original_client = httpx2.Client

    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/api/tags"

        if not state["available"]:
            raise httpx2.ConnectError(
                "Simulated connection failure.",
                request=request,
            )

        return httpx2.Response(
            200,
            json={
                "models": [
                    {
                        "name": "test-embedding",
                        "digest": state["digest"],
                    }
                ]
            },
        )

    def make_client(**kwargs):
        return original_client(
            transport=httpx2.MockTransport(handler),
            **kwargs,
        )

    monkeypatch.setattr(
        local_retrieval.httpx2,
        "Client",
        make_client,
    )
    return state


def test_readiness_checks_index_without_generating_embeddings(
    indexed_retriever,
    ollama_metadata,
) -> None:
    result = indexed_retriever.check_readiness()

    assert result.status == "ready"
    assert result.indexed_chunks == 1
    assert result.reason is None


def test_readiness_reports_missing_index(tmp_path) -> None:
    retriever = LocalDocumentRetriever(
        Settings(_env_file=None),
        index_directory=tmp_path / "missing",
    )

    result = retriever.check_readiness()

    assert result.status == "not_ready"
    assert result.reason == "index_unavailable"


def test_readiness_reports_unavailable_ollama(
    indexed_retriever,
    ollama_metadata,
) -> None:
    ollama_metadata["available"] = False

    result = indexed_retriever.check_readiness()

    assert result.reason == "embedding_provider_unavailable"


def test_readiness_reports_changed_embedding_digest(
    indexed_retriever,
    ollama_metadata,
) -> None:
    ollama_metadata["digest"] = "different-digest"

    result = indexed_retriever.check_readiness()

    assert result.reason == "embedding_configuration_mismatch"


@pytest.mark.parametrize(
    ("result", "expected_status"),
    [
        (
            RetrievalReadiness(status="ready", indexed_chunks=19),
            200,
        ),
        (
            RetrievalReadiness(
                status="not_ready",
                reason="index_unavailable",
            ),
            503,
        ),
    ],
)
def test_readiness_endpoint(result, expected_status) -> None:
    application = create_app(Settings(_env_file=None))
    application.state.document_retriever = SimpleNamespace(
        check_readiness=lambda: result
    )

    with TestClient(application) as client:
        response = client.get("/readiness/retrieval")

    assert response.status_code == expected_status
    assert response.json() == result.model_dump(exclude_none=True)
    assert response.headers["cache-control"] == "no-store"
