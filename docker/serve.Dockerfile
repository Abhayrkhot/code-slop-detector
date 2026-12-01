# slopdet service: CPU torch, transformers and the package. The model directory (slopdet export)
# is mounted read-only; nothing is downloaded at run time.
#   docker build -t slopdet-serve -f docker/serve.Dockerfile .
FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/
WORKDIR /app
ENV UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PATH=/app/.venv/bin:$PATH \
    HF_HOME=/tmp/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group train --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group train --no-editable
USER 1000:1000
EXPOSE 8765
ENTRYPOINT ["slopdet", "serve"]
