import pytest
from fastapi.testclient import TestClient

from backend.app.core.settings import Settings
from backend.app.main import create_app


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("ollama", "test-local-model"),
        ("openai", "test-cloud-model"),
    ],
)
def test_configuration_exposes_only_public_fields(
    provider: str,
    model: str,
) -> None:
    secret = "dummy-private-api-key"

    settings = Settings(
        _env_file=None,
        llm_provider=provider,
        llm_model=model,
        openai_api_key=secret,
        llm_base_url="http://private-model-host:11434",
    )

    with TestClient(create_app(settings)) as client:
        response = client.get("/configuration")

    assert response.status_code == 200
    assert response.json() == {
        "llm_provider": provider,
        "llm_model": model,
    }
    assert response.headers["cache-control"] == "no-store"
    assert secret not in response.text
    assert "private-model-host" not in response.text
