from pathlib import Path
from threading import Lock

import httpx2
from qdrant_client import QdrantClient

from backend.app.core.exceptions import RetrievalUnavailableError
from backend.app.core.index_configuration import validate_index_configuration
from backend.app.core.settings import PROJECT_ROOT, Settings
from backend.app.integrations.ollama_embeddings import OllamaEmbeddingClient
from backend.app.models.retrieval import (
    IndexManifest,
    RetrievalBatch,
    RetrievalReadiness,
    RetrievalReadinessReason,
)
from backend.app.repositories.qdrant import QdrantRepository


class LocalDocumentRetriever:
    def __init__(
        self,
        settings: Settings,
        index_directory: Path | None = None,
    ) -> None:
        self._settings = settings
        self._index_directory = (
            index_directory
            if index_directory is not None
            else PROJECT_ROOT / "data" / "vector-index"
        )
        self._lock = Lock()

    def check_readiness(self) -> RetrievalReadiness:
        reason: RetrievalReadinessReason = "index_unavailable"

        try:
            with self._lock:
                manifest_path = self._index_directory / "current.json"
                database_path = self._index_directory / "database"

                manifest = IndexManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )

                if not database_path.is_dir():
                    raise ValueError("The vector database directory is missing.")

                client = QdrantClient(path=str(database_path))

                try:
                    collection = client.get_collection(
                        collection_name=manifest.collection_name
                    )
                    vectors = collection.config.params.vectors
                    point_count = collection.points_count

                    if getattr(vectors, "size", None) != manifest.vector_dimension:
                        raise ValueError("The vector dimensions do not match.")

                    if point_count is None or point_count < 1:
                        raise ValueError("The active collection is empty.")
                finally:
                    client.close()

                reason = "embedding_provider_unavailable"

                with httpx2.Client(
                    base_url=str(self._settings.embedding_base_url),
                    timeout=5.0,
                    trust_env=False,
                ) as http_client:
                    embedder = OllamaEmbeddingClient(
                        http_client,
                        self._settings,
                    )
                    digest = embedder.model_digest()

                reason = "embedding_configuration_mismatch"

                validate_index_configuration(
                    manifest,
                    self._settings,
                    digest,
                )

                return RetrievalReadiness(
                    status="ready",
                    indexed_chunks=point_count,
                )
        except (httpx2.HTTPError, ValueError, OSError, RuntimeError):
            return RetrievalReadiness(
                status="not_ready",
                reason=reason,
            )

    def search(
        self,
        question: str,
        limit: int = 2,
    ) -> RetrievalBatch:
        try:
            with self._lock:
                return self._search(question, limit)
        except (httpx2.HTTPError, ValueError, OSError, RuntimeError) as exc:
            raise RetrievalUnavailableError(
                "The document index or embedding provider is unavailable."
            ) from exc

    def _search(
        self,
        question: str,
        limit: int,
    ) -> RetrievalBatch:
        manifest_path = self._index_directory / "current.json"
        database_path = self._index_directory / "database"

        manifest = IndexManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )

        if not database_path.is_dir():
            raise ValueError("The vector database directory is missing.")

        with httpx2.Client(
            base_url=str(self._settings.embedding_base_url),
            timeout=self._settings.embedding_timeout_seconds,
            trust_env=False,
        ) as http_client:
            embedder = OllamaEmbeddingClient(http_client, self._settings)

            validate_index_configuration(
                manifest,
                self._settings,
                embedder.model_digest(),
            )

            vector = embedder.embed_query(question)

        if len(vector) != manifest.vector_dimension:
            raise ValueError("The query vector has incompatible dimensions.")

        client = QdrantClient(path=str(database_path))

        try:
            repository = QdrantRepository(client, manifest.collection_name)
            results = repository.search(vector, limit=limit)
        finally:
            client.close()

        return RetrievalBatch(results=results, index_manifest=manifest)
