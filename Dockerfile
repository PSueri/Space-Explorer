FROM python:3.13.6-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN groupadd --system app \
    && useradd --system --gid app --create-home app

COPY requirements.txt requirements-dev.lock.txt ./

RUN python -m pip install --no-cache-dir \
        -r requirements.txt \
        -c requirements-dev.lock.txt \
    && python -m pip check

COPY backend/ backend/
COPY frontend/ frontend/
COPY scripts/ scripts/
COPY evaluations/ evaluations/
COPY data/sources.json data/sources.json

RUN chown -R app:app /app/data

USER app

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]