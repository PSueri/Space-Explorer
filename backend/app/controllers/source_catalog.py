from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from backend.app.core.settings import PROJECT_ROOT
from backend.app.ingestion.registry import load_sources
from backend.app.models.source import SourceDefinition

router = APIRouter(tags=["sources"])


def get_sources_file() -> Path:
    return PROJECT_ROOT / "data" / "sources.json"


@router.get("/sources", response_model=list[SourceDefinition])
def get_source_catalog(
    response: Response,
    sources_file: Annotated[Path, Depends(get_sources_file)],
) -> list[SourceDefinition]:
    try:
        sources = load_sources(sources_file)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="The source catalog is unavailable.",
        ) from exc

    response.headers["Cache-Control"] = "no-store"
    return sources
