from pathlib import Path
from typing import Literal, Self

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    name: str = Field(default="Space Explorer", min_length=1)
    debug: bool = False

    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model: str = Field(default="qwen3:1.7b", min_length=1)
    llm_base_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434")
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    llm_context_size: int = Field(default=2048, ge=512, le=8192)
    llm_max_output_tokens: int = Field(default=128, ge=1, le=8192)

    embedding_model: str = Field(default="nomic-embed-text:v1.5", min_length=1)
    embedding_base_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434")
    embedding_timeout_seconds: float = Field(default=60.0, gt=0, le=300)

    embedding_document_prefix: str = "search_document: "
    embedding_query_prefix: str = "search_query: "
    embedding_context_size: int = Field(default=512, ge=128, le=8192)

    rag_diagnostics_enabled: bool = False
    rag_evidence_granularity: Literal["paragraph", "sentence"] = "paragraph"
    rag_max_output_tokens: int = Field(default=64, ge=64, le=8192)
    rag_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    rag_retrieval_limit: int = Field(default=3, ge=1, le=5)

    openai_api_key: SecretStr | None = None
    openai_reasoning_effort: Literal["low", "medium", "high"] = "low"

    @model_validator(mode="after")
    def validate_provider_configuration(self) -> Self:
        if self.llm_provider == "openai":
            if (
                self.openai_api_key is None
                or not self.openai_api_key.get_secret_value().strip()
            ):
                raise ValueError(
                    "APP_OPENAI_API_KEY is required for the OpenAI provider."
                )

        return self
