# Single parameterised Dockerfile for the four backend services.
# Usage:
#   docker build --build-arg SERVICE=orchestrator -t bluez-orchestrator .
#   docker build --build-arg SERVICE=asr          -t bluez-asr .
#   docker build --build-arg SERVICE=translation  -t bluez-translation .
#   docker build --build-arg SERVICE=tts          -t bluez-tts .
#
# The orchestrator uses beveradb/audio-separator as its base so that
# audio-separator, ffmpeg, rubberband, and torch ship pre-installed.
# All other services use python:3.11-slim.

ARG SERVICE=orchestrator

# ── orchestrator base ────────────────────────────────────────────────────────
FROM beveradb/audio-separator:latest AS base-orchestrator
# audio-separator image ships Python 3.11, ffmpeg, rubberband, torch, onnxruntime.
# Install uv on top.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# ── all other services base ──────────────────────────────────────────────────
FROM python:3.11-slim AS base-default
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rubberband-cli \
    git \
  && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# ── select base ─────────────────────────────────────────────────────────────
# Docker does not support conditional FROM, so we build both bases above and
# select via the SERVICE arg at final-stage copy time.  The actual selection
# happens in the service-specific compose / k8s build targets.
# For a single-image build the default target is used; override with
#   DOCKER_BUILDKIT=1 docker build --build-arg SERVICE=orchestrator \
#     --target final-orchestrator .

FROM base-orchestrator AS final-orchestrator
WORKDIR /app
COPY . .
ENV UV_CACHE_DIR=/root/.cache/uv
RUN uv sync --frozen --project apps/backend/services/orchestrator
ENV PYTHONPATH=/app/apps/backend:/app
EXPOSE 8000
CMD ["uv", "run", "--project", "apps/backend/services/orchestrator", \
     "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base-default AS final-asr
WORKDIR /app
COPY . .
ENV UV_CACHE_DIR=/root/.cache/uv
RUN uv sync --frozen --project apps/backend/services/asr \
  && uv sync --frozen --project apps/backend/services/asr/models/whisperxModel
ENV PYTHONPATH=/app/apps/backend:/app
EXPOSE 8000
CMD ["uv", "run", "--project", "apps/backend/services/asr", \
     "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]

FROM base-default AS final-translation
WORKDIR /app
COPY . .
ENV UV_CACHE_DIR=/root/.cache/uv
RUN uv sync --frozen --project apps/backend/services/translation \
  && uv sync --frozen --project apps/backend/services/translation/models/deepTranslationModel \
  && uv sync --frozen --project apps/backend/services/translation/models/facebook_m2m100Model
ENV PYTHONPATH=/app/apps/backend:/app
EXPOSE 8000
CMD ["uv", "run", "--project", "apps/backend/services/translation", \
     "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]

FROM base-default AS final-tts
WORKDIR /app
COPY . .
ENV UV_CACHE_DIR=/root/.cache/uv
RUN uv sync --frozen --project apps/backend/services/tts \
  && uv sync --frozen --project apps/backend/services/tts/models/chatterboxModel \
  && uv sync --frozen --project apps/backend/services/tts/models/edgeTTsModel
ENV PYTHONPATH=/app/apps/backend:/app
EXPOSE 8000
CMD ["uv", "run", "--project", "apps/backend/services/tts", \
     "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
