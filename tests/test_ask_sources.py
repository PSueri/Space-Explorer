import json
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from backend.app.core.dependencies import get_rag_service
from backend.app.core.exceptions import (
    LLMTimeoutError,
    RetrievalUnavailableError,
)
from backend.app.core.settings import Settings
from backend.app.integrations.local_retrieval import LocalDocumentRetriever
from backend.app.main import create_app
from backend.app.models.chunk import DocumentChunk
from backend.app.models.generation import GenerationResult
from backend.app.models.retrieval import (
    IndexedChunk,
    IndexManifest,
    RetrievalBatch,
    SearchResult,
)
from backend.app.models.source import SourceDefinition
from backend.app.services.rag import RagService


def model_answer(
    answer="The probe landed on Example Moon.",
    evidence=None,
    status="answered",
) -> str:
    if evidence is None:
        evidence = [
            {
                "passage_number": 1,
                "quote": "The fictional probe landed on Example Moon.",
            }
        ]

    return json.dumps(
        {
            "status": status,
            "answer": answer,
            "evidence": evidence,
        }
    )


def make_result(
    chunk_id: str = "example-chunk",
    text: str = "The fictional probe landed on Example Moon.",
) -> SearchResult:
    return SearchResult(
        score=0.8,
        record=IndexedChunk(
            chunk=DocumentChunk(
                chunk_id=chunk_id,
                index=0,
                start=0,
                end=len(text),
                text=text,
            ),
            source=SourceDefinition(
                source_id="example-mission",
                title="Example mission",
                publisher="Example publisher",
                url="https://example.com/mission/",
                usage_guidelines_url="https://example.com/usage/",
            ),
            fetched_url="https://example.com/mission/",
            retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
            content_hash="example-hash",
            parser_version="2",
            chunker_version="2",
        ),
    )


class FakeRetriever:
    def __init__(self) -> None:
        self.results = [
            make_result(),
            make_result("unused-chunk", "Another retrieved passage."),
        ]
        self.error = None
        self.calls = 0

    def search(self, question: str, limit: int = 2) -> RetrievalBatch:
        self.calls += 1

        if self.error is not None:
            raise self.error

        return RetrievalBatch(
            results=self.results[:limit],
            index_manifest=IndexManifest(
                collection_name="test_collection",
                embedding_model="test-embedding",
                embedding_digest="test-digest",
                vector_dimension=3,
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
            ),
        )


class FakeLLM:
    def __init__(self) -> None:
        self.response = model_answer()
        self.done_reason = "stop"
        self.error = None
        self.calls = 0
        self.last_input = ""
        self.last_options = {}

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        history=(),
    ) -> str:
        result = await self.generate_with_details(
            system_prompt,
            user_message,
            history,
        )
        return result.answer.strip()

    async def generate_with_details(
        self,
        system_prompt: str,
        user_message: str,
        history=(),
        **options,
    ) -> GenerationResult:
        self.calls += 1
        self.last_input = user_message
        self.last_options = options

        if self.error is not None:
            raise self.error

        return GenerationResult(
            answer=self.response,
            model="fake-model",
            done_reason=self.done_reason,
            prompt_eval_count=100,
            eval_count=20,
        )


@pytest.fixture
def rag_context():
    retriever = FakeRetriever()
    llm = FakeLLM()
    settings = Settings(
        _env_file=None,
        name="Space Explorer Test",
        debug=False,
        rag_diagnostics_enabled=True,
    )
    service = RagService(llm, retriever, settings)
    application = create_app(settings)
    application.dependency_overrides[get_rag_service] = lambda: service

    with TestClient(application) as client:
        yield client, retriever, llm, settings


def test_answer_includes_retrieved_citation(rag_context) -> None:
    client, _, llm, _ = rag_context
    response = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["number"] == 1
    assert body["citations"][0]["chunk_id"] == "example-chunk"
    assert body["citations"][0]["excerpt"] == make_result().record.chunk.text
    assert make_result().record.chunk.text in llm.last_input


def test_diagnostics_keep_uncited_retrieval_and_index_metadata(rag_context) -> None:
    client, _, _, _ = rag_context
    body = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    ).json()

    assert len(body["citations"]) == 1
    trace = body["diagnostics"]
    assert len(trace["retrieval"]["results"]) == 2
    assert trace["retrieval"]["results"][1]["record"]["chunk"]["chunk_id"] == (
        "unused-chunk"
    )
    manifest = trace["retrieval"]["index_manifest"]
    assert manifest["collection_name"] == "test_collection"
    assert manifest["embedding_digest"] == "test-digest"
    assert trace["configuration"]["requested_model"] == "qwen3:0.6b"
    assert trace["generation"]["reported_model"] == "fake-model"


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("Not valid JSON.", "invalid_structured_output"),
        (
            model_answer(evidence=[]),
            "invalid_structured_output",
        ),
        (
            model_answer(
                evidence=[
                    {
                        "passage_number": 99,
                        "quote": "The fictional probe landed on Example Moon.",
                    }
                ]
            ),
            "unknown_citations",
        ),
        (
            model_answer(
                evidence=[
                    {
                        "passage_number": 1,
                        "quote": "The fictional probe landed on Mars.",
                    }
                ]
            ),
            "quote_not_in_passage",
        ),
        (
            model_answer(
                answer="",
                evidence=[],
                status="insufficient_evidence",
            ),
            "model_abstained",
        ),
    ],
)
def test_abstention_records_reason_and_original_answer(
    rag_context,
    answer: str,
    reason: str,
) -> None:
    client, _, llm, _ = rag_context
    llm.response = f"  {answer}\n"

    response = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_evidence"
    assert body["citations"] == []
    assert body["diagnostics"]["abstention_reason"] == reason
    assert body["diagnostics"]["generation"]["raw_answer"] == llm.response


def test_empty_retrieval_skips_generation(rag_context) -> None:
    client, retriever, llm, _ = rag_context
    retriever.results = []

    body = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    ).json()

    assert body["status"] == "insufficient_evidence"
    assert llm.calls == 0
    assert body["diagnostics"]["abstention_reason"] == "no_retrieval_results"
    assert body["diagnostics"]["generation"]["attempted"] is False
    assert body["diagnostics"]["generation"].get("raw_answer") is None


@pytest.mark.parametrize(
    ("done_reason", "truncated", "expected_status"),
    [
        ("length", True, "insufficient_evidence"),
        ("stop", False, "answered"),
        (None, None, "answered"),
        ("other", None, "answered"),
    ],
)
def test_generation_finish_reason_controls_truncated_output(
    rag_context,
    done_reason,
    truncated,
    expected_status,
) -> None:
    client, _, llm, _ = rag_context
    llm.done_reason = done_reason

    body = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    ).json()

    assert body["status"] == expected_status
    assert body["diagnostics"]["generation"].get("output_truncated") is truncated

    if done_reason == "length":
        assert body["diagnostics"]["abstention_reason"] == "generation_truncated"


def test_disabled_diagnostics_preserve_public_response(rag_context) -> None:
    client, _, _, settings = rag_context
    settings.rag_diagnostics_enabled = False

    body = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    ).json()

    assert set(body) == {"status", "answer", "citations"}


def test_diagnostics_do_not_change_answer_or_citations(rag_context) -> None:
    client, _, _, settings = rag_context
    request = {"question": "Where did the fictional probe land?"}

    enabled = client.post("/ask-sources", json=request).json()
    settings.rag_diagnostics_enabled = False
    disabled = client.post("/ask-sources", json=request).json()

    enabled.pop("diagnostics")
    assert enabled == disabled


def test_retrieval_failure_returns_503(rag_context) -> None:
    client, retriever, llm, _ = rag_context
    retriever.error = RetrievalUnavailableError()

    response = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    )

    assert response.status_code == 503
    assert llm.calls == 0


def test_generation_timeout_returns_504(rag_context) -> None:
    client, _, llm, _ = rag_context
    llm.error = LLMTimeoutError()

    response = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    )

    assert response.status_code == 504


def test_empty_question_is_rejected(rag_context) -> None:
    client, retriever, llm, _ = rag_context
    response = client.post("/ask-sources", json={"question": "   "})

    assert response.status_code == 422
    assert retriever.calls == 0
    assert llm.calls == 0


def test_missing_index_is_reported_without_contacting_ollama(tmp_path) -> None:
    retriever = LocalDocumentRetriever(
        Settings(_env_file=None),
        index_directory=tmp_path / "missing-index",
    )

    with pytest.raises(RetrievalUnavailableError):
        retriever.search("Example question")


def test_answer_contains_verified_quote_and_structured_request(rag_context) -> None:
    client, _, llm, settings = rag_context

    body = client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    ).json()

    assert body["status"] == "answered"
    assert body["citations"][0]["quote"] == (
        "The fictional probe landed on Example Moon."
    )
    assert llm.last_options["max_output_tokens"] == settings.rag_max_output_tokens
    assert llm.last_options["temperature"] == settings.rag_temperature
    assert set(llm.last_options["response_schema"]["required"]) == {
        "status",
        "answer",
        "evidence",
    }
