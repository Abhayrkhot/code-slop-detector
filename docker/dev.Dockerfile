# Dev/test image for the box: Python 3.12 + uv. Corpus building, rules and evaluation run here.
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/cache/venv PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
