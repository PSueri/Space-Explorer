from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage_number: int = Field(ge=1, strict=True)
    quote: str = Field(min_length=1, max_length=500)


class ModelGroundedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(max_length=1000)
    evidence: list[ModelEvidence] = Field(max_length=2)

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if self.status == "insufficient_evidence":
            if self.answer.strip() or self.evidence:
                raise ValueError("Abstention requires an empty answer and no evidence.")
        elif not self.answer.strip() or not self.evidence:
            raise ValueError("An answer requires non-empty text and evidence.")

        numbers = [item.passage_number for item in self.evidence]

        if len(numbers) != len(set(numbers)):
            raise ValueError("Use one evidence entry per passage.")

        if any(not item.quote.strip() for item in self.evidence):
            raise ValueError("Evidence quotes must not be blank.")

        return self
