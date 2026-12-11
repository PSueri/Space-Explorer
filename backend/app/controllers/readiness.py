from fastapi import APIRouter, Request, Response

from backend.app.integrations.local_retrieval import LocalDocumentRetriever
from backend.app.models.retrieval import RetrievalReadiness

router = APIRouter(tags=["health"])


@router.get(
    "/readiness/retrieval",
    response_model=RetrievalReadiness,
    response_model_exclude_none=True,
    responses={503: {"model": RetrievalReadiness}},
)
def get_retrieval_readiness(
    request: Request,
    response: Response,
) -> RetrievalReadiness:
    retriever: LocalDocumentRetriever = request.app.state.document_retriever
    result = retriever.check_readiness()

    response.headers["Cache-Control"] = "no-store"
    response.status_code = 200 if result.status == "ready" else 503

    return result
