FROM python:3.11-slim

# System dependencies
# - ffmpeg: required by librosa, yt-dlp, audio-separator
# - rubberband-cli: required by pyrubberband
# - git: uv may need it for editable installs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rubberband-cli \
    git \
  && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy the full repo
COPY . .

# Install each service's dependencies from its lockfile.
# uv sync resolves the editable common-schemas path correctly
# because the relative path ../../libs/common-schemas is intact.
ENV UV_CACHE_DIR=/root/.cache/uv
RUN uv sync --frozen --project apps/backend/services/asr \
  && uv sync --frozen --project apps/backend/services/translation \
  && uv sync --frozen --project apps/backend/services/tts \
  && uv sync --frozen --project apps/backend/services/orchestrator

# Expose the orchestrator (main API gateway)
EXPOSE 8000

# Set PYTHONPATH so services can resolve the shared libs root
ENV PYTHONPATH=/app/apps/backend:/app

# Default: run the orchestrator.
# Override CMD to run a different service.
CMD ["uv", "run", "--project", "apps/backend/services/orchestrator", \
     "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
