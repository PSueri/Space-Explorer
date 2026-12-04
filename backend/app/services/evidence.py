import re

from backend.app.models.grounding import EvidenceUnit, ExtractiveSelection
from backend.app.models.retrieval import SearchResult


def build_evidence_units(
    results: list[SearchResult],
) -> list[EvidenceUnit]:
    units: list[EvidenceUnit] = []

    for passage_number, result in enumerate(results, start=1):
        chunk = result.record.chunk

        matches = re.finditer(
            r"\S.*?(?=\r?\n[ \t]*\r?\n|\Z)",
            chunk.text,
            flags=re.DOTALL,
        )

        for unit_number, match in enumerate(matches, start=1):
            text = match.group(0).rstrip()
            start = chunk.start + match.start()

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
