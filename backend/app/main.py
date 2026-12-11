import mimetypes

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.app.controllers.ask_sources import router as ask_sources_router
from backend.app.controllers.chat import router as chat_router
from backend.app.controllers.configuration import router as configuration_router
from backend.app.controllers.health import router as health_router
from backend.app.controllers.readiness import router as readiness_router
from backend.app.controllers.source_catalog import router as source_catalog_router
from backend.app.controllers.web import router as web_router
from backend.app.core.settings import PROJECT_ROOT, Settings
from backend.app.integrations.local_retrieval import LocalDocumentRetriever


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = Settings()

    mimetypes.add_type("text/javascript", ".js")

    application = FastAPI(
        title=settings.name,
        debug=settings.debug,
    )
    application.state.settings = settings
    application.state.document_retriever = LocalDocumentRetriever(settings)

    application.mount(
        "/static",
        StaticFiles(directory=PROJECT_ROOT / "frontend"),
        name="static",
    )

    application.include_router(ask_sources_router)
    application.include_router(chat_router)
    application.include_router(configuration_router)
    application.include_router(health_router)
    application.include_router(readiness_router)
    application.include_router(source_catalog_router)
    application.include_router(web_router)

    return application


app = create_app()
