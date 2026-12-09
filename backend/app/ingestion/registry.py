from pathlib import Path

from pydantic import TypeAdapter

from backend.app.models.source import SourceDefinition


def load_sources(path: Path) -> list[SourceDefinition]:
    sources = TypeAdapter(list[SourceDefinition]).validate_json(
        path.read_text(encoding="utf-8")
    )

    if not sources:
        raise ValueError("The source registry is empty.")

    identifiers = [source.source_id for source in sources]

    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Source identifiers must be unique.")

    return sources
