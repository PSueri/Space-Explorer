import re
from typing import Literal

from backend.app.models.grounding import EvidenceUnit, ExtractiveSelection
from backend.app.models.retrieval import SearchResult

ABBREVIATIONS = frozenset(
    {
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "jun.",
        "jul.",
        "aug.",
        "sep.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
    }
)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0

    for boundary in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
        previous_word = text[: boundary.start()].rsplit(None, 1)[-1]

        if previous_word.casefold() in ABBREVIATIONS or re.fullmatch(
            r"(?:[A-Za-z]\.)+", previous_word
        ):
            continue

        spans.append((start, boundary.start()))
        start = boundary.end()

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def build_evidence_units(
    results: list[SearchResult],
    granularity: Literal["paragraph", "sentence"] = "paragraph",
) -> list[EvidenceUnit]:
    if granularity not in {"paragraph", "sentence"}:
        raise ValueError("Unsupported evidence granularity.")

    units: list[EvidenceUnit] = []

    for passage_number, result in enumerate(results, start=1):
        chunk = result.record.chunk
        unit_number = 0

        paragraphs = re.finditer(
            r"\S.*?(?=\r?\n[ \t]*\r?\n|\Z)",
            chunk.text,
            flags=re.DOTALL,
        )

        for paragraph in paragraphs:
            paragraph_text = paragraph.group(0).rstrip()

            spans = (
                sentence_spans(paragraph_text)
                if granularity == "sentence"
                else [(0, len(paragraph_text))]
            )

            for relative_start, relative_end in spans:
                unit_number += 1
                text = paragraph_text[relative_start:relative_end]
                start = chunk.start + paragraph.start() + relative_start

                units.append(
                    EvidenceUnit(
                        evidence_id=f"P{passage_number}-E{unit_number}",
                        passage_number=passage_number,
                        text=text,
                        start=start,
                        end=start + len(text),
                    )
                )

    return units


def build_selection_schema(units: list[EvidenceUnit]) -> dict:
    if not units:
        raise ValueError("Selection requires at least one evidence unit.")

    schema = ExtractiveSelection.model_json_schema()
    schema["properties"]["evidence_id"] = {
        "title": "Evidence Id",
        "anyOf": [
            {
                "type": "string",
                "enum": [unit.evidence_id for unit in units],
            },
            {"type": "null"},
        ],
    }

    return schema
