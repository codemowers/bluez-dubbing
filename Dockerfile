# Single Dockerfile — build any backend service via the SERVICE build arg.
# Usage:
#   docker build --build-arg SERVICE=orchestrator -t bluez-orchestrator .
#   docker build --build-arg SERVICE=asr          -t bluez-asr .
#   docker build --build-arg SERVICE=translation  -t bluez-translation .
#   docker build --build-arg SERVICE=tts          -t bluez-tts .

ARG SERVICE=orchestrator

FROM python:3.11-slim AS base

# System dependencies
# - ffmpeg          : librosa, yt-dlp, audio-separator, ffprobe
# - rubberband-cli  : pyrubberband
# - git             : uv editable installs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rubberband-cli \
    git \
  && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy repo so uv can resolve the editable common-schemas path
COPY . .

# Re-declare after FROM so it is in scope
ARG SERVICE

ENV UV_CACHE_DIR=/root/.cache/uv

# Install only the requested service's dependencies
RUN uv sync --frozen --project apps/backend/services/${SERVICE}

# Runtime env
ENV PYTHONPATH=/app/apps/backend:/app
ENV SERVICE=${SERVICE}

# Expose the service port (compose overrides this per-service)
EXPOSE 8000

CMD uv run --project apps/backend/services/${SERVICE} \
    uvicorn app.main:app --host 0.0.0.0 --port 8000
