from typing import Literal

from pydantic import BaseModel


class ConfigurationResponse(BaseModel):
    llm_provider: Literal["ollama", "openai"]
    llm_model: str
