import json
from types import SimpleNamespace

import pytest

from scripts import prepare_sources as preparation


@pytest.fixture
def project_directory(tmp_path):
    data_directory = tmp_path / "data"
    data_directory.mkdir()

    sources = [
        {
            "source_id": "example-mission",
            "title": "Example Mission",
            "publisher": "Example Publisher",
            "url": "https://example.com/mission/",
            "usage_guidelines_url": "https://example.com/usage/",
        }
    ]

    (data_directory / "sources.json").write_text(
        json.dumps(sources),
        encoding="utf-8",
    )
    return tmp_path


def test_missing_corpus_does_not_start_subprocesses(
    project_directory,
    monkeypatch,
) -> None:
    def unexpected_run(*args, **kwargs):
        pytest.fail("No subprocess should start without the saved corpus.")

    monkeypatch.setattr(
        preparation.subprocess,
        "run",
        unexpected_run,
    )

    with pytest.raises(ValueError, match="--refresh"):
        preparation.prepare_sources(project_directory)


def test_failed_chunking_prevents_index_build(
    project_directory,
    monkeypatch,
) -> None:
    executed = []

    def fake_run(command, *, cwd, check):
        module = command[2]
        executed.append(module)

        return SimpleNamespace(
            returncode=7 if module == "scripts.chunk_documents" else 0
        )

    monkeypatch.setattr(
        preparation.subprocess,
        "run",
        fake_run,
    )

    result = preparation.prepare_sources(
        project_directory,
        refresh=True,
    )

    assert result == 7
    assert executed == [
        "scripts.ingest_sources",
        "scripts.chunk_documents",
    ]
