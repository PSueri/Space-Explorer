from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request

from backend.app.core.settings import Settings
from backend.app.integrations.provider import open_llm_client
from backend.app.services.chat import ChatService
from backend.app.services.llm import LLMClient
from backend.app.services.rag import RagService


async def get_llm_client(request: Request) -> AsyncIterator[LLMClient]:
    settings: Settings = request.app.state.settings

    async with open_llm_client(settings) as client:
        yield client


def get_chat_service(
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
) -> ChatService:
    return ChatService(llm_client)


def get_rag_service(
    request: Request,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
) -> RagService:
    return RagService(
        llm_client=llm_client,
        retriever=request.app.state.document_retriever,
        settings=request.app.state.settings,
    )
