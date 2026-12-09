from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from backend.app.models.grounding import EvidenceUnit
from backend.app.models.retrieval import IndexManifest, SearchResult

AbstentionReason = Literal[
    "no_retrieval_results",
    "model_abstained",
    "missing_citations",
    "unknown_citations",
    "invalid_structured_output",
    "quote_not_in_passage",
    "generation_truncated",
    "no_evidence_units",
    "unknown_evidence_id",
]


class RetrievalDiagnostics(BaseModel):
    duration_seconds: float
    requested_limit: int
    results: list[SearchResult]
    index_manifest: IndexManifest | None = None
    evidence_units: list[EvidenceUnit] = Field(default_factory=list)


class GenerationConfiguration(BaseModel):
    provider: str
    requested_model: str
    context_size: int | None = None
    max_output_tokens: int
    think: bool | None = None
    temperature: float | None = None
    temperature_source: Literal["provider_default", "explicit"] = "provider_default"
    response_format: Literal["text", "json_schema"] = "text"
    prompt_version: str | None = None
    evidence_granularity: Literal["paragraph", "sentence"] = "paragraph"
    reasoning_effort: str | None = None


class GenerationDiagnostics(BaseModel):
    attempted: bool
    duration_seconds: float | None = None
    raw_answer: str | None = None
    reported_model: str | None = None
    done_reason: str | None = None
    output_truncated: bool | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class RagDiagnostics(BaseModel):
    diagnostics_version: Literal["1"] = "1"
    configuration: GenerationConfiguration
    retrieval: RetrievalDiagnostics
    generation: GenerationDiagnostics
    abstention_reason: AbstentionReason | None = None
    validation_errors: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Citation:
    number: int
    chunk_id: str
    title: str
    url: str
    excerpt: str
    quote: str | None = None


@dataclass(frozen=True)
class GroundedAnswer:
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: tuple[Citation, ...]
    diagnostics: RagDiagnostics | None = None
    answer_mode: Literal["extractive"] | None = None
