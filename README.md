# Space Explorer

A Python application for exploring space missions through conversation and source-based question answering.

The application provides two separate modes:

- **Space Chat** answers using the configured language model and recent conversation history.
- **Ask the Sources** retrieves passages from indexed mission documents and returns a source extract selected by the model.

Generation can run locally through Ollama or through the OpenAI API. Document embeddings remain local through Ollama, and vectors are stored in a persistent local Qdrant index.

## Application behavior

### Space Chat

Space Chat supports short conversations about astronomy, spacecraft, and space missions.

The browser keeps the visible conversation in memory. Up to two recent exchanges, within a 2,000-character history budget, are sent with the next question. Reloading the page clears the conversation.

Answers use model knowledge and are not grounded in the document index.

### Ask the Sources

Each source question is independent.

The backend:

1. Embeds the question using the configured embedding model.
2. Retrieves the top three document chunks by default.
3. Splits those chunks into selectable paragraph extracts.
4. Requests a structured selection from the generation model.
5. Validates the selected identifier.
6. Builds the response from the corresponding stored text and source metadata.

The model selects an extract identifier or abstains. It does not write the final source answer.

This preserves the provenance of returned text, but does not guarantee relevance: a model can select a genuine passage that does not answer the question.

The interface also displays the configured generation provider and model, and a catalog of configured mission documents.

## Architecture

The project uses a modular monolith with separate HTTP controllers, application services, provider adapters, and a vector repository.

| Component | Responsibility |
| --- | --- |
| Frontend | Conversation state, forms, feedback, source links, and extract display |
| Controllers | Request validation, service invocation, and public HTTP errors |
| Services | Chat behavior, retrieval orchestration, evidence construction, and selection validation |
| Integrations | Ollama generation, Ollama embeddings, OpenAI generation, and local retrieval |
| Repository | Qdrant collection creation, vector insertion, and similarity search |
| Ingestion | Source registry validation, HTML extraction, and traceable chunking |
| Evaluation | Automatic checks, recorded-passage experiments, and manual review |

The backend serves the frontend directly. A separate frontend build process is not required.

## Project structure

| Path | Contents |
| --- | --- |
| `backend/app/controllers/` | FastAPI routes |
| `backend/app/core/` | Settings, dependencies, exceptions, and index configuration checks |
| `backend/app/models/` | Internal source, chunk, retrieval, generation, and diagnostic models |
| `backend/app/schemas/` | Public API request and response schemas |
| `backend/app/services/` | Chat and extractive RAG logic |
| `backend/app/integrations/` | Model providers and local retrieval |
| `backend/app/repositories/` | Qdrant persistence adapter |
| `backend/app/ingestion/` | Registry loading, HTML parsing, and chunking |
| `frontend/` | HTML, CSS, and JavaScript |
| `scripts/` | Source preparation, search, evaluation, and review commands |
| `evaluations/` | Evaluation datasets and automatic response checks |
| `tests/` | Automated tests using isolated fixtures and simulated providers |
| `data/sources.json` | Tracked source registry |
| `data/corpus/` | Generated source snapshots |
| `data/chunks/` | Generated chunks |
| `data/vector-index/` | Local Qdrant database and active index manifest |
| `data/evaluation-reports/` | Generated evaluation and manual-review reports |
| `.github/workflows/` | Continuous integration |
| `.env.example` | Example local configuration |

Generated documents, chunks, indexes, reports, and the personal `.env` file are excluded from Git.

## Application preview

### Space chat

Ask general questions about space and continue the conversation with recent
message history.

![Space chat conversation](docs/images/space-chat.png)

### Source-based answers

Ask questions about the indexed mission documents and inspect the selected
extract and its source.

![Source-based answer with its citation](docs/images/ask-the-sources.png)

### Missing information

When the available documents do not provide the requested information, the
system can abstain instead of returning an unsupported answer.

![Abstention when the requested information is unavailable](docs/images/insufficient-evidence.png)

## Requirements

- Python 3.13
- Ollama for local embeddings and optional local generation
- Internet access for downloading models and source pages
- An API key and available API billing or credits for optional OpenAI generation

Application setup has been verified from a clean clone on Windows with Python 3.13.6.

The CI workflow runs dependency checks, lint, formatting checks, and automated tests on Windows and Ubuntu 24.04 with Python 3.13.6. Tests use simulated model providers; they do not validate a complete Ollama installation on either runner.

macOS commands are provided, but macOS is not covered by the current CI workflow.

## Installation

Run commands from the repository root.
Verify that `python --version` reports Python 3.13 before creating the environment.

### Windows PowerShell

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock.txt
Copy-Item .env.example .env
```

### Linux and macOS

```bash
python3.13 -m venv .venv
./.venv/bin/python -m pip install -r requirements-dev.lock.txt
cp .env.example .env
```

If `.env` already exists, edit it instead of replacing it.

The commands use the virtual environment's interpreter directly, so activating the environment is optional.

## Configure local models

Install and start [Ollama](https://docs.ollama.com/quickstart), then download:

```text
ollama pull qwen3:1.7b
ollama pull nomic-embed-text:v1.5
```

The example configuration uses:

| Purpose | Model |
| --- | --- |
| Local generation | `qwen3:1.7b` |
| Local embeddings | `nomic-embed-text:v1.5` |

The Ollama service must be reachable at the configured base URL, normally `http://localhost:11434`.

Opening the Ollama application starts the service on supported desktop installations. If the service is not already running, it can also be started with:

```text
ollama serve
```

Do not start a second server when one is already listening on that port.

The backend requests the configured models when needed; an interactive `ollama run` session is not required.

## Prepare the source index

Keep the backend stopped while preparing the local Qdrant index. Ollama must be available for embedding generation.

### First setup or intentional source refresh

Windows:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_sources --refresh
```

Linux and macOS:

```bash
./.venv/bin/python -m scripts.prepare_sources --refresh
```

This downloads the registered pages, extracts their content, creates chunks, and builds the vector index.

### Rebuild from saved documents

Windows:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_sources
```

Linux and macOS:

```bash
./.venv/bin/python -m scripts.prepare_sources
```

Without `--refresh`, the command uses the existing corpus and does not download current page content.

Each stage stops the procedure if it fails.

### Ingestion and index metadata

Source snapshots record their URL, retrieval time, content hash, and parser version.

The current parser extracts headings, paragraphs, lists, and supported two-column key-value tables. Complex tables, including merged cells, are not fully supported.

Chunks use a default size of 1,000 characters with up to 150 characters of overlap. They preserve offsets into the extracted document text.

The index manifest records the embedding model, model digest, vector dimension, document and query prefixes, and embedding context size.

Changing the embedding configuration or model digest requires rebuilding the index. Changing only the generation provider does not.

## Run the application

### PyCharm

Select the project's `.venv` interpreter.

Create a Python run configuration with:

| Field | Value |
| --- | --- |
| Name | `Development` |
| Run target | Module name |
| Module name | `uvicorn` |
| Parameters | `backend.app.main:app --reload` |
| Working directory | Project root |

A separate source-preparation configuration can use:

| Field | Value |
| --- | --- |
| Name | `Prepare source index` |
| Run target | Module name |
| Module name | `scripts.prepare_sources` |
| Parameters | Empty, or `--refresh` to download pages |
| Working directory | Project root |

Stop the backend before running source preparation.

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

### Linux and macOS

```bash
./.venv/bin/python -m uvicorn backend.app.main:app --reload
```

Open:

- Application: http://127.0.0.1:8000/
- Interactive API documentation: http://127.0.0.1:8000/docs

For a normal subsequent session, start Ollama and the backend. Model downloads and index preparation do not need to be repeated unless their inputs or configuration change.

## Optional cloud generation

The OpenAI adapter uses the Responses API and structured outputs for extract selection.

A verified configuration is:

```dotenv
APP_LLM_PROVIDER=openai
APP_LLM_MODEL=gpt-6.2-sol
APP_OPENAI_API_KEY=your-api-key
APP_OPENAI_REASONING_EFFORT=low
APP_LLM_MAX_OUTPUT_TOKENS=4096
APP_RAG_MAX_OUTPUT_TOKENS=4096
```

The adapter targets reasoning models compatible with these parameters. It does not send temperature to OpenAI. Compatibility with every OpenAI model is not assumed.

The output budget includes reasoning tokens as well as visible output.

Restart the backend after changing `.env`.

Cloud generation sends questions and supplied context to OpenAI. Embeddings and vector search remain local, so Ollama is still required for Ask the Sources.

To return to local generation:

```dotenv
APP_LLM_PROVIDER=ollama
APP_LLM_MODEL=qwen3:1.7b
APP_LLM_MAX_OUTPUT_TOKENS=128
APP_RAG_MAX_OUTPUT_TOKENS=64
```

Keep API keys in the personal `.env` file, outside source control.

## Run with Docker Compose

Docker Compose runs the backend and Ollama as separate services.

The backend image contains application code and the source registry. Personal environment files, model weights, downloaded documents, indexes, and reports are not included in the image.

Two named volumes store persistent data:

| Volume | Contents |
| --- | --- |
| `ollama-models` | Models downloaded by the Ollama container |
| `application-data` | Corpus, chunks, vector index, and generated reports |

The host's `data/sources.json` is mounted read-only as the source registry.

Container data is separate from the native application's `data/` directory and the host's Ollama model storage.

### Requirements

- Docker Engine with Docker Compose
- Available memory and disk space for the configured models
- Internet access for the initial image, model, and source downloads

A Python installation on the host is not required for this execution mode.

The container integration has been verified using CPU inference on an Ubuntu 24.04 GitHub Actions runner. Docker Desktop execution on Windows has not been verified.

### First setup

Run commands from the repository root.

Create `.env` from `.env.example` if it does not already exist. Preserve an existing personal configuration.

The verified local generation profile uses:

```dotenv
APP_LLM_PROVIDER=ollama
APP_LLM_MODEL=qwen3:1.7b
APP_LLM_MAX_OUTPUT_TOKENS=128
APP_RAG_MAX_OUTPUT_TOKENS=64
```

Compose overrides the Ollama base URLs with the internal service address, `http://ollama:11434`.

Stop any native backend using port 8000, then run:

```text
docker compose build backend
docker compose up --detach --wait --wait-timeout 120 ollama
docker compose exec -T ollama ollama pull qwen3:1.7b
docker compose exec -T ollama ollama pull nomic-embed-text:v1.5
docker compose run --rm --no-deps backend python -m scripts.prepare_sources --refresh
docker compose up --detach --wait --wait-timeout 120 backend
```

Open http://127.0.0.1:8000/.

The backend port is published on the host's loopback interface. Ollama is accessed through the internal Compose network.

### Subsequent sessions

Start the existing services:

```text
docker compose up --detach --wait --wait-timeout 120
```

Models and the prepared index remain in their named volumes. They do not need to be downloaded or rebuilt for each session.

View logs:

```text
docker compose logs --follow
```

Stop and remove the containers while preserving their named volumes:

```text
docker compose down
```

Adding `--volumes` removes the stored models and application data.

### Refresh source documents

Stop the backend before rebuilding the index:

```text
docker compose stop backend
docker compose up --detach --wait --wait-timeout 120 ollama
docker compose run --rm --no-deps backend python -m scripts.prepare_sources --refresh
docker compose up --detach --wait --wait-timeout 120 backend
```

Omit `--refresh` to rebuild from the saved corpus.

### Container verification

The automatic CI workflow builds the backend image and checks startup, frontend resources, configuration, and the source catalog without running models.

The separate `Container integration` workflow is started manually from GitHub Actions. It:

1. Starts Ollama and downloads the configured local models.
2. Downloads source pages and prepares the vector index.
3. Checks retrieval readiness.
4. Exercises chat generation and structured source selection.
5. Recreates the backend and checks that the index remains accessible with the same point count.

The integration workflow uses local Ollama models and does not call OpenAI. It depends on external image, model, and source availability.

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Web application |
| GET | `/health` | Basic application health |
| GET | `/readiness/retrieval` | Check local retrieval prerequisites without inference |
| GET | `/configuration` | Configured generation provider and model |
| GET | `/sources` | Configured source registry |
| POST | `/chat` | Conversation using model knowledge |
| POST | `/ask-sources` | Extractive question answering over the index |

`/health` does not verify model-provider or index readiness.

`/readiness/retrieval` checks the active vector collection, embedding model metadata, and index configuration compatibility. It returns HTTP 200 when these checks pass and HTTP 503 otherwise. 
It does not generate embeddings or answers, validate every stored payload, or check the generation provider and OpenAI billing.

`/sources` describes the configured documents; it does not verify that the current index contains them.

## Evaluation

Enable diagnostics in `.env`, then restart the backend:

```dotenv
APP_RAG_DIAGNOSTICS_ENABLED=true
```

With Ollama and the backend available, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag
.\.venv\Scripts\python.exe -m scripts.evaluate_rag --dataset evaluations/voyager_rag.json
.\.venv\Scripts\python.exe -m scripts.evaluate_rag --dataset evaluations/abstention_rag.json
```

On Linux and macOS, replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python`.

Reports include automatic checks and, when enabled, retrieved passages, evidence units, model selections, generation settings, token counts, and abstention reasons.

### Recorded results

The initial comparison was recorded on December 9, 2026, using parser v3,
three retrieved chunks, paragraph evidence, and prompt `rag-extractive-v1`.

All saved responses were rechecked with automatic checks version `2` and
manually reviewed for answer correctness and factual support.

| Dataset | Cases | Ollama: qwen3:1.7b | OpenAI: gpt-6.2-sol |
| --- | ---: | ---: | ---: |
| Cassini | 8 | 8/8 | 8/8 |
| Voyager | 6 | 4/6 | 6/6 |
| Abstention | 6 | 5/6 | 6/6 |
| **Total** | **20** | **17/20** | **20/20** |

Automatic checks and manual review agreed on these outcomes.

The local model selected extracts that did not answer two Voyager questions
and failed to abstain when asked for a numerical ring mass absent from the
source.

### Additional validation

A separate six-case dataset contains additional factual questions,
missing-information cases, and an instruction-override case.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag --dataset evaluations/validation_rag.json
```

Both providers were evaluated on December 11, 2026, using automatic checks
version `2`.

| Dataset | Cases | Ollama: qwen3:1.7b | OpenAI: gpt-6.2-sol |
| --- | ---: | ---: | ---: |
| Mission validation | 6 | 5/6 | 6/6 |

The local failure confused 20 passes outside Saturn's F ring with 22 passes
between the atmosphere and the innermost ring. Both passages were retrieved,
but the model selected the wrong extract. The cloud run selected the correct
extract.

All **52 responses** across the initial comparison and additional validation
were manually reviewed.

These results describe small, curated development datasets, not an independent,
unseen benchmark or a guarantee of factual correctness. Authentic source
extracts can still fail to answer a question.

See [Evaluation results](docs/evaluation-results.md) for configurations,
failure analysis, report references, and evaluation limitations.

### Fixed-passage evaluation and manual review

`scripts.evaluate_selection` replays questions using passages stored in an existing report. It calls the configured generation provider directly, without the backend, embeddings, or Qdrant.

`scripts.review_evaluation` records human judgments about answer correctness and factual support in a separate report copy.

Use their command-line help for arguments:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_selection --help
.\.venv\Scripts\python.exe -m scripts.review_evaluation --help
```

Live source pages and model tags can change. Saved reports preserve the retrieved passages used by a run, while generated corpus files and reports remain local and are not committed.

## Tests and code checks

Run before committing Python changes:

```powershell
.\.venv\Scripts\python.exe -m ruff check . --select I --fix
.\.venv\Scripts\python.exe -m ruff format .
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest
```

On Linux and macOS, use `./.venv/bin/python`.

Automated tests use simulated model providers and isolated test data. They do not require paid API calls.

GitHub Actions checks dependency compatibility, lint, formatting, and tests.

## Configuration notes

- Operating-system environment variables override values from `.env`.
- The application reads `.env` from the project root.
- Configuration changes require restarting the backend.
- `APP_RAG_DIAGNOSTICS_ENABLED` controls diagnostic data in source responses.
- `APP_RAG_RETRIEVAL_LIMIT` controls the number of retrieved chunks.
- `APP_RAG_EVIDENCE_GRANULARITY` accepts `paragraph` or experimental `sentence`.
- Paragraph evidence is the reference configuration; sentence evidence did not improve the recorded selection experiment.
- Local inference speed and memory usage depend on hardware, model, and context size.

## Current limitations

- The corpus contains two NASA mission pages.
- A valid citation proves where the extract came from, not that it answers the question.
- Small local models can select plausible but insufficient passages.
- Source questions return one selected extract and do not synthesize multiple passages.
- HTML extraction does not support every page layout or table structure.
- Evaluation checks include lexical patterns and require complementary manual review.
- Conversations are not persisted.
- The application is intended for local development and does not implement authentication or multi-user access controls.

## Sources

Registered source pages:

- [Cassini: About the Mission](https://science.nasa.gov/mission/cassini/about-the-mission/)
- [Voyager 1](https://science.nasa.gov/mission/voyager/voyager-1/)

Source metadata includes publisher, original URL, and usage-guidelines URL. Consult the applicable [NASA media usage guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/) before reusing source material.

This project is not affiliated with or endorsed by NASA.