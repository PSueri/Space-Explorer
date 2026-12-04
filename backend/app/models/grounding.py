from dataclasses import dataclass
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True)
class EvidenceUnit:
    evidence_id: str
    passage_number: int
    text: str
    start: int
    end: int


class ExtractiveSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    evidence_id: str | None = Field(
        max_length=32,
        pattern=r"^P[1-9]\d*-E[1-9]\d*$",
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if self.status == "answered" and self.evidence_id is None:
            raise ValueError("An answered selection requires an evidence identifier.")

        if self.status == "insufficient_evidence" and self.evidence_id is not None:
            raise ValueError("Abstention requires a null evidence identifier.")

        return self
