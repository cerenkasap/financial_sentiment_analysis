# Train in the first stage, so the image always holds a model built from the code beside it.
# It runs on the build machine; only the small API stage is built for each platform.
FROM --platform=$BUILDPLATFORM python:3.13-slim AS train
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra train
COPY data data
RUN uv run --no-sync finsent train

FROM python:3.13-slim
# The code is MIT. The model is trained on Financial PhraseBank and shared under its license.
LABEL org.opencontainers.image.licenses="MIT AND CC-BY-NC-SA-3.0"
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra api
COPY data/README.md MODEL_LICENSE.md
COPY --from=train /app/artifacts artifacts
RUN useradd --create-home app
USER app
ARG MODEL_VERSION=local
ENV MODEL_VERSION=$MODEL_VERSION
EXPOSE 8000
CMD [".venv/bin/uvicorn", "finsent.api:app", "--host", "0.0.0.0", "--port", "8000"]
