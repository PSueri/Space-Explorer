import json

import pytest
from fastapi.testclient import TestClient

from backend.app.controllers.source_catalog import get_sources_file
from backend.app.core.settings import Settings
from backend.app.main import create_app


@pytest.fixture
def catalog_context(tmp_path):
    path = tmp_path / "sources.json"
    application = create_app(Settings(_env_file=None))
    application.dependency_overrides[get_sources_file] = lambda: path

    with TestClient(application) as client:
        yield client, path


def test_catalog_returns_registered_sources(catalog_context) -> None:
    client, path = catalog_context

    sources = [
        {
            "source_id": "example-mission",
            "title": "Example Mission",
            "publisher": "Example Publisher",
            "url": "https://example.com/mission/",
            "usage_guidelines_url": "https://example.com/usage/",
        }
    ]
    path.write_text(json.dumps(sources), encoding="utf-8")

    response = client.get("/sources")

    assert response.status_code == 200
    assert response.json() == sources
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "content",
    [
        None,
        "invalid JSON",
        "[]",
        "[{}]",
    ],
)
def test_unavailable_catalog_returns_503(
    catalog_context,
    content,
) -> None:
    client, path = catalog_context

    if content is not None:
        path.write_text(content, encoding="utf-8")

    response = client.get("/sources")

    assert response.status_code == 503
    assert response.json() == {"detail": "The source catalog is unavailable."}
    assert str(path) not in response.text
