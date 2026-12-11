from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from backend.app.models.chunk import DocumentChunk
from backend.app.models.source import SourceDefinition


class IndexedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk: DocumentChunk
    source: SourceDefinition
    fetched_url: HttpUrl
    retrieved_at: datetime
    content_hash: str
    parser_version: str
    chunker_version: str


class SearchResult(BaseModel):
    score: float
    record: IndexedChunk


class IndexManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    collection_name: str
    embedding_model: str
    embedding_digest: str
    vector_dimension: int = Field(gt=0)
    created_at: datetime

    document_prefix: str = ""
    query_prefix: str = ""
    embedding_context_size: int = Field(default=512, gt=0)


class RetrievalBatch(BaseModel):
    results: list[SearchResult]
    index_manifest: IndexManifest | None = None


RetrievalReadinessReason = Literal[
    "index_unavailable",
    "embedding_provider_unavailable",
    "embedding_configuration_mismatch",
]


class RetrievalReadiness(BaseModel):
    status: Literal["ready", "not_ready"]
    reason: RetrievalReadinessReason | None = None
    indexed_chunks: int | None = Field(default=None, ge=0)
