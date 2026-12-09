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
from backend.app.schemas.rag import AskSourcesResponse
from backend.app.services.evidence import build_evidence_units
from backend.app.services.rag import RagService

SOURCE_TEXT = "Example mission.\n\nThe fictional probe landed on Example Moon."


def model_selection(
    status="answered",
    evidence_id="P1-E2",
    **extra,
) -> str:
    return json.dumps(
        {
            "status": status,
            "evidence_id": evidence_id,
            **extra,
        }
    )


def make_result(
    chunk_id: str = "example-chunk",
    text: str = SOURCE_TEXT,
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
        self.response = model_selection()
        self.done_reason = "stop"
        self.error = None
        self.calls = 0
        self.last_input = ""
        self.last_options = {}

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


@pytest.fixture
def rag_context():
    retriever = FakeRetriever()
    llm = FakeLLM()
    settings = Settings(
        _env_file=None,
        name="Space Explorer Test",
        debug=False,
        rag_diagnostics_enabled=True,
        rag_max_output_tokens=64,
        rag_temperature=0.0,
    )
    service = RagService(llm, retriever, settings)
    application = create_app(settings)
    application.dependency_overrides[get_rag_service] = lambda: service

    with TestClient(application) as client:
        yield client, retriever, llm, settings


def ask(client):
    return client.post(
        "/ask-sources",
        json={"question": "Where did the fictional probe land?"},
    )


def test_answer_is_built_from_the_original_extract(rag_context) -> None:
    client, _, llm, _ = rag_context
    response = ask(client)

    assert response.status_code == 200
    body = response.json()

    assert body["status"] == "answered"
    assert body["answer_mode"] == "extractive"
    assert body["answer"] == ("The fictional probe landed on Example Moon. [1]")
    assert body["citations"][0]["quote"] == (
        "The fictional probe landed on Example Moon."
    )
    assert body["citations"][0]["chunk_id"] == "example-chunk"
    assert "Example Moon" not in llm.response


def test_diagnostics_keep_passages_units_and_index(rag_context) -> None:
    client, _, _, _ = rag_context
    body = ask(client).json()
    trace = body["diagnostics"]

    assert len(trace["retrieval"]["results"]) == 2
    assert len(trace["retrieval"]["evidence_units"]) == 3
    assert trace["retrieval"]["index_manifest"]["collection_name"] == (
        "test_collection"
    )
    assert trace["configuration"]["prompt_version"] == "rag-extractive-v1"

    unit = trace["retrieval"]["evidence_units"][1]
    assert unit["evidence_id"] == "P1-E2"
    assert SOURCE_TEXT[unit["start"] : unit["end"]] == unit["text"]


@pytest.mark.parametrize(
    ("raw_answer", "reason"),
    [
        ("Not JSON.", "invalid_structured_output"),
        (
            model_selection(evidence_id="P99-E1"),
            "unknown_evidence_id",
        ),
        (
            model_selection(evidence_id=None),
            "invalid_structured_output",
        ),
        (
            model_selection(
                status="insufficient_evidence",
                evidence_id=None,
            ),
            "model_abstained",
        ),
        (
            model_selection(answer="The probe landed on Mars."),
            "invalid_structured_output",
        ),
    ],
)
def test_invalid_selection_is_rejected(
    rag_context,
    raw_answer: str,
    reason: str,
) -> None:
    client, _, llm, _ = rag_context
    llm.response = raw_answer

    body = ask(client).json()

    assert body["status"] == "insufficient_evidence"
    assert body["citations"] == []
    assert body["diagnostics"]["abstention_reason"] == reason
    assert body["diagnostics"]["generation"]["raw_answer"] == raw_answer


@pytest.mark.parametrize(
    ("done_reason", "truncated", "expected_status"),
    [
        ("length", True, "insufficient_evidence"),
        ("stop", False, "answered"),
        (None, None, "answered"),
        ("other", None, "answered"),
    ],
)
def test_generation_finish_reason(
    rag_context,
    done_reason,
    truncated,
    expected_status,
) -> None:
    client, _, llm, _ = rag_context
    llm.done_reason = done_reason

    body = ask(client).json()

    assert body["status"] == expected_status
    assert body["diagnostics"]["generation"].get("output_truncated") is truncated

    if done_reason == "length":
        assert body["diagnostics"]["abstention_reason"] == "generation_truncated"


def test_empty_retrieval_skips_generation(rag_context) -> None:
    client, retriever, llm, _ = rag_context
    retriever.results = []

    body = ask(client).json()

    assert body["status"] == "insufficient_evidence"
    assert body["diagnostics"]["abstention_reason"] == "no_retrieval_results"
    assert llm.calls == 0


def test_blank_passages_skip_generation(rag_context) -> None:
    client, retriever, llm, _ = rag_context
    retriever.results = [make_result(text=" \n\n ")]

    body = ask(client).json()

    assert body["diagnostics"]["abstention_reason"] == "no_evidence_units"
    assert llm.calls == 0


def test_request_uses_a_closed_selection_schema(rag_context) -> None:
    client, _, llm, _ = rag_context
    ask(client)

    schema = llm.last_options["response_schema"]
    allowed = schema["properties"]["evidence_id"]["anyOf"][0]["enum"]

    assert allowed == ["P1-E1", "P1-E2", "P2-E1"]
    assert llm.last_options["max_output_tokens"] == 64


def test_disabled_diagnostics_preserve_the_answer(rag_context) -> None:
    client, _, _, settings = rag_context
    enabled = ask(client).json()

    settings.rag_diagnostics_enabled = False
    disabled = ask(client).json()

    enabled.pop("diagnostics")
    assert enabled == disabled
    assert set(disabled) == {
        "status",
        "answer",
        "citations",
        "answer_mode",
    }


def test_retrieval_failure_returns_503(rag_context) -> None:
    client, retriever, llm, _ = rag_context
    retriever.error = RetrievalUnavailableError()

    assert ask(client).status_code == 503
    assert llm.calls == 0


def test_generation_timeout_returns_504(rag_context) -> None:
    client, _, llm, _ = rag_context
    llm.error = LLMTimeoutError()

    assert ask(client).status_code == 504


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


def test_sentence_units_preserve_dates_and_offsets() -> None:
    text = (
        "The mission ended on Sept. 15, 2017. "
        "Its speed was 3.5 kilometers per second. "
        "The instruments stopped."
    )

    units = build_evidence_units(
        [make_result(text=text)],
        granularity="sentence",
    )

    assert [unit.text for unit in units] == [
        "The mission ended on Sept. 15, 2017.",
        "Its speed was 3.5 kilometers per second.",
        "The instruments stopped.",
    ]

    for unit in units:
        assert text[unit.start : unit.end] == unit.text


def test_service_uses_sentence_granularity(rag_context) -> None:
    client, retriever, llm, settings = rag_context
    settings.rag_evidence_granularity = "sentence"
    retriever.results = [
        make_result(text="The probe arrived. Its instruments were active.")
    ]
    llm.response = model_selection(evidence_id="P1-E2")

    response = ask(client)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Its instruments were active. [1]"
    assert body["citations"][0]["quote"] == "Its instruments were active."
    assert body["diagnostics"]["configuration"]["evidence_granularity"] == ("sentence")


def test_cloud_response_can_be_parsed_after_null_fields_are_omitted(
    rag_context,
) -> None:
    client, _, _, settings = rag_context
    settings.llm_provider = "openai"
    settings.llm_model = "test-cloud-model"

    response = ask(client)

    assert response.status_code == 200
    body = response.json()
    configuration = body["diagnostics"]["configuration"]

    assert "context_size" not in configuration
    assert "think" not in configuration

    parsed = AskSourcesResponse.model_validate(body)

    assert parsed.diagnostics is not None
    assert parsed.diagnostics.configuration.provider == "openai"
    assert parsed.diagnostics.configuration.context_size is None
    assert parsed.diagnostics.configuration.think is None
    assert parsed.diagnostics.configuration.temperature is None
