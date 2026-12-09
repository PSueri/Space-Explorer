from fastapi import APIRouter, Request, Response

from backend.app.core.settings import Settings
from backend.app.schemas.configuration import ConfigurationResponse

router = APIRouter(tags=["configuration"])


@router.get("/configuration", response_model=ConfigurationResponse)
async def get_configuration(
    request: Request,
    response: Response,
) -> ConfigurationResponse:
    settings: Settings = request.app.state.settings
    response.headers["Cache-Control"] = "no-store"

    return ConfigurationResponse(
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
    )
