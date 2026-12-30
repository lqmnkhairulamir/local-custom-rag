# syntax=docker/dockerfile:1.7
FROM node:22.22.3-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.11.2 AS uv
FROM python:3.12.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    PATH="/app/backend/.venv/bin:$PATH" \
    STORAGE_DIR=/app/data FRONTEND_DIST=/app/frontend/dist \
    OCR_CACHE_DIR=/app/cache DOCLING_CACHE_DIR=/app/cache/docling \
    HF_HOME=/app/cache/huggingface HOME=/home/app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 libsm6 libxext6 libxrender1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app \
    && mkdir -p /app/backend /app/data /app/cache /app/frontend \
    && chown -R app:app /app /home/app
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv UV_CACHE_DIR=/root/.cache/uv uv sync --frozen --no-dev --extra ocr --no-install-project
COPY --chown=app:app backend/ ./
RUN --mount=type=cache,target=/root/.cache/uv UV_CACHE_DIR=/root/.cache/uv uv sync --frozen --no-dev --extra ocr \
    && chown -R app:app /home/app
COPY --from=frontend-build --chown=app:app /build/frontend/dist /app/frontend/dist
USER app
EXPOSE 5757
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5757/api/health',timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5757", "--workers", "1", "--no-access-log"]
