import asyncio
from collections.abc import Sequence
from typing import Literal

import httpx2
from pydantic import BaseModel, Field

from backend.app.core.exceptions import (
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from backend.app.core.settings import Settings
from backend.app.models.conversation import ConversationTurn
from backend.app.models.generation import GenerationResult


class _Content(BaseModel):
    type: str
    text: str | None = None


class _Output(BaseModel):
    type: str
    role: str | None = None
    content: list[_Content] = Field(default_factory=list)


class _Usage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class _Incomplete(BaseModel):
    reason: str


class _Response(BaseModel):
    status: Literal["completed", "incomplete"]
    model: str
    output: list[_Output]
    usage: _Usage | None = None
    incomplete_details: _Incomplete | None = None


KNOWN_ERROR_CODES = frozenset(
    {
        "invalid_api_key",
        "model_not_found",
        "insufficient_quota",
        "credit_balance_exhausted",
        "rate_limit_exceeded",
        "slow_down",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
        "server_is_overloaded",
        "invalid_json_schema",
        "context_length_exceeded",
        "unsupported_parameter",
    }
)


def describe_http_error(response: httpx2.Response) -> str:
    code = None

    try:
        body = response.json()
    except ValueError:
        body = None

    if isinstance(body, dict):
        error = body.get("error")

        if isinstance(error, dict):
            candidate = error.get("code")

            if isinstance(candidate, str) and candidate in KNOWN_ERROR_CODES:
                code = candidate

    suffix = f", code={code}" if code is not None else ""

    return f"OpenAI request failed (HTTP {response.status_code}{suffix})."


class OpenAIClient:
    def __init__(
        self,
        http_client: httpx2.AsyncClient,
        settings: Settings,
    ) -> None:
        self._http_client = http_client
        self._settings = settings

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        history: Sequence[ConversationTurn] = (),
    ) -> str:
        result = await self.generate_with_details(
            system_prompt,
            user_message,
            history,
        )

        if result.done_reason != "stop":
            raise LLMResponseError("The model response was incomplete.")

        return result.answer.strip()

    async def generate_with_details(
        self,
        system_prompt: str,
        user_message: str,
        history: Sequence[ConversationTurn] = (),
        *,
        response_schema: dict | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> GenerationResult:
        messages = [{"role": "developer", "content": system_prompt}]

        for turn in history:
            messages.extend(
                [
                    {"role": "user", "content": turn.question},
                    {"role": "assistant", "content": turn.answer},
                ]
            )

        messages.append({"role": "user", "content": user_message})

        body = {
            "model": self._settings.llm_model,
            "input": messages,
            "store": False,
            "reasoning": {
                "effort": self._settings.openai_reasoning_effort,
            },
            "max_output_tokens": (
                self._settings.llm_max_output_tokens
                if max_output_tokens is None
                else max_output_tokens
            ),
        }

        # This adapter targets reasoning models without temperature support.
        if response_schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "extractive_selection",
                    "strict": True,
                    "schema": response_schema,
                }
            }

        key = self._settings.openai_api_key

        if key is None or not key.get_secret_value().strip():
            raise LLMUnavailableError("The OpenAI API key is missing.")

        try:
            async with asyncio.timeout(self._settings.llm_timeout_seconds):
                response = await self._http_client.post(
                    "responses",
                    headers={
                        "Authorization": f"Bearer {key.get_secret_value()}",
                    },
                    json=body,
                )
                response.raise_for_status()
                payload = _Response.model_validate(response.json())
        except (TimeoutError, httpx2.TimeoutException) as exc:
            raise LLMTimeoutError("Model request timed out.") from exc
        except httpx2.HTTPStatusError as exc:
            raise LLMUnavailableError(describe_http_error(exc.response)) from exc
        except httpx2.HTTPError as exc:
            raise LLMUnavailableError("The OpenAI API could not be reached.") from exc
        except ValueError as exc:
            raise LLMResponseError("Model provider returned invalid data.") from exc

        truncated = payload.status == "incomplete"

        if truncated and (
            payload.incomplete_details is None
            or payload.incomplete_details.reason != "max_output_tokens"
        ):
            raise LLMResponseError("The model response was incomplete.")

        parts = []

        for item in payload.output:
            if item.type != "message":
                continue

            if item.role != "assistant":
                raise LLMResponseError("The response contains an invalid role.")

            for content in item.content:
                if content.type != "output_text" or content.text is None:
                    raise LLMResponseError("The model did not return usable text.")

                parts.append(content.text)

        answer = "".join(parts)

        if not answer.strip() and not truncated:
            raise LLMResponseError("The model returned blank content.")

        return GenerationResult(
            answer=answer,
            model=payload.model,
            done_reason="length" if truncated else "stop",
            prompt_eval_count=(payload.usage.input_tokens if payload.usage else None),
            eval_count=(payload.usage.output_tokens if payload.usage else None),
        )
