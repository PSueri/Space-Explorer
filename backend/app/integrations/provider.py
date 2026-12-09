from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2

from backend.app.core.settings import Settings
from backend.app.integrations.ollama import OllamaClient
from backend.app.integrations.openai import OpenAIClient
from backend.app.services.llm import LLMClient


@asynccontextmanager
async def open_llm_client(settings: Settings) -> AsyncIterator[LLMClient]:
    base_url = (
        "https://api.openai.com/v1/"
        if settings.llm_provider == "openai"
        else str(settings.llm_base_url)
    )

    async with httpx2.AsyncClient(
        base_url=base_url,
        timeout=settings.llm_timeout_seconds,
        trust_env=False,
    ) as http_client:
        if settings.llm_provider == "openai":
            yield OpenAIClient(http_client, settings)
        else:
            yield OllamaClient(http_client, settings)
