import asyncio
import json

import httpx2
import pytest
from pydantic import ValidationError

from backend.app.core.exceptions import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.app.core.settings import Settings
from backend.app.integrations.openai import OpenAIClient
from backend.app.models.grounding import ExtractiveSelection


def response_payload(text: str = "Example answer.") -> dict:
    return {
        "status": "completed",
        "model": "test-model",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": text},
                ],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
        },
    }


async def generate_with_transport(transport):
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="test-model",
        openai_api_key="dummy-key",
    )

    async with httpx2.AsyncClient(
        base_url="https://api.openai.com/v1/",
        transport=transport,
    ) as http_client:
        adapter = OpenAIClient(http_client, settings)

        return await adapter.generate_with_details(
            "System prompt",
            "Example question",
            response_schema=ExtractiveSelection.model_json_schema(),
            temperature=0.0,
            max_output_tokens=256,
        )


def test_openai_request_and_response() -> None:
    def handler(request):
        body = json.loads(request.content)

        assert request.url.path == "/v1/responses"
        assert request.headers["authorization"] == "Bearer dummy-key"
        assert body["input"] == [
            {"role": "developer", "content": "System prompt"},
            {"role": "user", "content": "Example question"},
        ]
        assert body["store"] is False
        assert body["reasoning"] == {"effort": "low"}
        assert body["max_output_tokens"] == 256
        assert "temperature" not in body
        assert body["text"]["format"]["strict"] is True
        assert body["text"]["format"]["schema"] == (
            ExtractiveSelection.model_json_schema()
        )

        return httpx2.Response(200, json=response_payload())

    result = asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))

    assert result.answer == "Example answer."
    assert result.done_reason == "stop"
    assert result.prompt_eval_count == 100
    assert result.eval_count == 20


@pytest.mark.parametrize("status_code", [401, 429, 503])
def test_openai_http_errors(status_code) -> None:
    def handler(request):
        return httpx2.Response(status_code, json={"error": {}})

    with pytest.raises(LLMUnavailableError):
        asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))


@pytest.mark.parametrize(
    "payload",
    [
        {},
        response_payload(" "),
        {
            "status": "completed",
            "model": "test-model",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal"}],
                }
            ],
        },
    ],
)
def test_openai_rejects_unusable_responses(payload) -> None:
    def handler(request):
        return httpx2.Response(200, json=payload)

    with pytest.raises(LLMResponseError):
        asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))


def test_openai_timeout() -> None:
    def handler(request):
        raise httpx2.ReadTimeout("Simulated timeout.", request=request)

    with pytest.raises(LLMTimeoutError):
        asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))


def test_openai_preserves_truncation_information() -> None:
    payload = {
        "status": "incomplete",
        "model": "test-model",
        "output": [],
        "incomplete_details": {"reason": "max_output_tokens"},
    }

    def handler(request):
        return httpx2.Response(200, json=payload)

    result = asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))

    assert result.done_reason == "length"
    assert result.answer == ""


def test_openai_requires_a_key() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_provider="openai",
            openai_api_key=None,
        )


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (401, "invalid_api_key"),
        (404, "model_not_found"),
        (429, "credit_balance_exhausted"),
        (429, "rate_limit_exceeded"),
    ],
)
def test_openai_errors_preserve_status_and_known_code(
    status_code,
    code,
) -> None:
    def handler(request):
        return httpx2.Response(
            status_code,
            json={
                "error": {
                    "code": code,
                    "message": "private-response-detail",
                }
            },
        )

    with pytest.raises(LLMUnavailableError) as captured:
        asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))

    message = str(captured.value)

    assert f"HTTP {status_code}" in message
    assert f"code={code}" in message
    assert "private-response-detail" not in message
    assert "dummy-key" not in message


def test_openai_errors_omit_unknown_codes() -> None:
    def handler(request):
        return httpx2.Response(
            401,
            json={
                "error": {
                    "code": "unexpected-private-detail",
                    "message": "private-response-detail",
                }
            },
        )

    with pytest.raises(LLMUnavailableError) as captured:
        asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))

    assert str(captured.value) == "OpenAI request failed (HTTP 401)."


def test_openai_handles_non_json_error_responses() -> None:
    def handler(request):
        return httpx2.Response(
            502,
            text="<html>Upstream error</html>",
        )

    with pytest.raises(LLMUnavailableError) as captured:
        asyncio.run(generate_with_transport(httpx2.MockTransport(handler)))

    assert str(captured.value) == "OpenAI request failed (HTTP 502)."
