from __future__ import annotations

import asyncio
import contextvars
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from collections import deque
import httpx
import yaml

BASE = Path(__file__).resolve().parents[3]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

cfg_path = BASE / "libs" / "common-schemas" / "config" / "control_center.yaml"
with open(cfg_path, "r") as f:
    general_cfg = yaml.safe_load(f)

from fastapi import File, FastAPI, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.params import Param

from common_schemas.models import (
    ASRRequest,
    ASRResponse,
    Segment,
    SegmentAudioIn,
    TTSRequest,
    TTSResponse,
    TranslateRequest,
    TranscriptionReviewSession,
    SegmentAudioOut,
    TTSReviewSession,
    TranscriptionReviewRequest,
    AlignmentReviewRequest,
    TTSReviewRequest,
    TTSRegenerateRequest,
)
from common_schemas.utils import (
    alignerWrapper,
    attach_segment_audio_clips,
    map_by_text_overlap,
)
from media_processing.audio_processing import (
    concatenate_audio,
    get_audio_duration,
    overlay_on_background,
    trim_audio_with_vad,
)
from media_processing.final_pass import final
from media_processing.subtitles_handling import STYLE_PRESETS, build_subtitles_from_asr_result
from preprocessing.media_separation import (
    filter_supported_models_grouped,
    get_non_vocals_stem,
    separation,
)
from services.asr.app.registry import WORKERS as ASR_WORKERS
from services.translation.app.registry import WORKERS as TR_WORKERS
from services.tts.app.registry import WORKERS as TTS_WORKERS

logger = logging.getLogger("bluez.orchestrator")
if not logger.handlers:
    log_level = general_cfg.get("log_level", "INFO").upper()
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO))

API_PREFIX = "/api"
JOBS_PREFIX = f"{API_PREFIX}/jobs"
FILE_ROUTE = f"{JOBS_PREFIX}/file"
RELEASE_ROUTE = f"{JOBS_PREFIX}/release_media"
STOP_ROUTE = f"{JOBS_PREFIX}/stop"
RUN_ROUTE = f"{JOBS_PREFIX}/run"
OPTIONS_ROUTE = f"{API_PREFIX}/options"

app = FastAPI(title="orchestrator")

allowed_origins_raw = os.getenv("ORCHESTRATOR_ALLOWED_ORIGINS", "*").strip()
if allowed_origins_raw == "*":
    allowed_origins = ["*"]
else:
    allowed_origins = [origin.strip() for origin in allowed_origins_raw.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Service URLs — override via environment for Docker / container deployments.
# Defaults keep the original localhost:800x behaviour for bare-metal / Makefile use.
ASR_URL = os.getenv("ASR_URL", "http://localhost:8001/v1/transcribe")
TR_URL = os.getenv("TR_URL", "http://localhost:8002/v1/translate")
TTS_URL = os.getenv("TTS_URL", "http://localhost:8003/v1/synthesize")

OUTS = BASE / "outs"
SEPARATION_CACHE = BASE / "cache" / "audio_separation"
RAW_AUDIO_CACHE = BASE / "cache" / "audio_raw"
RAW_AUDIO_CACHE_FILENAME = "raw_audio.wav"
UPLOADS_DIR = BASE / "uploads"
UPLOAD_HASH_SUBDIR = "by_hash"
FILE_HASH_CHUNK_SIZE = 4 * 1024 * 1024

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")
TRANSLATION_STRATEGIES = general_cfg.get("TRANSLATION_STRATEGIES")
DUBBING_STRATEGIES = general_cfg.get("DUBBING_STRATEGIES")

PROGRESS_REPORTER: contextvars.ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = contextvars.ContextVar(
    "progress_reporter", default=None
)

ACTIVE_JOBS: Dict[str, asyncio.Task] = {}
TRANSCRIPTION_REVIEW_WAITERS: Dict[str, asyncio.Future[ASRResponse]] = {}
TRANSCRIPTION_REVIEW_SESSIONS: Dict[str, TranscriptionReviewSession] = {}
ALIGNMENT_REVIEW_WAITERS: Dict[str, asyncio.Future[ASRResponse]] = {}
TTS_REVIEW_WAITERS: Dict[tuple[str, str], asyncio.Future[bool]] = {}
TTS_REVIEW_SESSIONS: Dict[tuple[str, str], TTSReviewSession] = {}
TTS_REVIEW_QUEUES: Dict[str, deque[tuple[str, str]]] = {}
TRANSCRIPTION_SEGMENT_TOLERANCE = general_cfg.get("transcript_tolerance", 0.25)

app.mount("/outs", StaticFiles(directory=str(OUTS)), name="outs")

#-------------------------------------------------------------------------------------------------------------#
#----------------------- Helper functions used across the orchestrator service -------------------------------#
#-------------------------------------------------------------------------------------------------------------#

def resolve_cached_media_token(token: str) -> Path:
    if not token:
        raise HTTPException(400, "Cached media token must be provided.")
    uploads_dir = UPLOADS_DIR
    uploads_dir.mkdir(parents=True, exist_ok=True)
    uploads_root = uploads_dir.resolve()
    candidate = (uploads_dir / Path(token)).resolve()
    try:
        candidate.relative_to(uploads_root)
    except ValueError as exc:
        raise HTTPException(400, "Invalid cached media token.") from exc
    return candidate

def cleanup_cached_media_path(target: Path) -> None:
    uploads_dir = UPLOADS_DIR.resolve()
    if not target.exists():
        return
    if target.is_file():
        target.unlink(missing_ok=True)
    elif target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    current = target.parent
    while current != uploads_dir and current.exists():
        try:
            next(current.iterdir())
        except StopIteration:
            current.rmdir()
            current = current.parent
        else:
            break

def build_file_payload(path_str: str | Path | None, *, cache_bust: bool = False) -> Optional[Dict[str, str]]:
    if not path_str:
        return None
    resolved = Path(path_str).resolve()
    if not resolved.exists():
        return None
    try:
        resolved.relative_to(OUTS)
    except ValueError:
        return None
    query = urllib.parse.quote(str(resolved), safe="")
    url = f"{FILE_ROUTE}?path={query}"
    if cache_bust:
        url = f"{url}&v={uuid.uuid4().hex}"
    return {"path": str(resolved), "url": url}


def serialize_tts_review_segment(state: SegmentAudioOut) -> Dict[str, Any]:
    audio_payload = build_file_payload(state.audio_url, cache_bust=True)
    return {
        "segment_id": state.segment_id,
        "start": state.start,
        "end": state.end,
        "speaker_id": state.speaker_id,
        "text": state.text,
        "lang": state.lang,
        "audio": audio_payload,
        "sample_rate": state.sample_rate,
    }


def tts_session_key(run_id: str, language: Optional[str]) -> tuple[str, str]:
    return (run_id, language or "__default__")


def normalize_language_codes(languages: Iterable[Optional[str]]) -> List[str]:
    seen = set()
    normalized: List[str] = []
    for lang in languages:
        if not lang:
            continue
        candidate = lang.strip().lower()
        if not candidate:
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        normalized.append(candidate)
    return normalized


def ensure_segment_ids(response: ASRResponse) -> None:
    for segment in response.segments:
        if not segment.segment_id:
            segment.segment_id = str(uuid.uuid4())


def unwrap_param(value: Any) -> Any:
    if isinstance(value, Param):
        return value.default
    return value

def list_worker_models(workers: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for key, worker in workers.items():
        languages = getattr(worker, "languages", None)
        items.append(
            {
                "key": key,
                "languages": sorted(set(languages)) if languages else [],
            }
        )
    return items


def list_audio_separation_models() -> List[Dict[str, Any]]:
    grouped = filter_supported_models_grouped()
    response: List[Dict[str, Any]] = []
    for arch, configs in grouped.items():
        response.append(
            {
                "architecture": arch,
                "models": [{"filename": cfg.get("filename"), "stems": cfg.get("stems", [])} for cfg in configs],
            }
        )
    return response


def resolve_model_choice(
    requested: Optional[str],
    workers: Dict[str, Any],
    language: Optional[str] = None,
    fallback: Optional[str] = None,
) -> str:
    if not workers:
        raise HTTPException(500, "No models registered for requested service")

    if requested:
        normalized = requested.strip()
        if normalized and normalized.lower() != "auto":
            return normalized

    if language:
        for key, worker in workers.items():
            supported = getattr(worker, "languages", None)
            if supported and language in supported:
                return key

    if fallback and fallback in workers:
        return fallback

    return next(iter(workers))


def resolve_media_path(video_url: str) -> str:

    video_path = Path(video_url)
    if not video_path.is_absolute():
        video_path = BASE / video_url # relative to the backend root
    if not video_path.exists():
        raise HTTPException(404, f"Media file not found: {video_url}")
    return str(video_path)


def get_http_client() -> httpx.AsyncClient:
    client = getattr(app.state, "http_client", None)
    if client is None:
        raise RuntimeError("HTTP client not initialized; startup event did not run.")
    return client


async def separation_cache_key(raw_audio_path: Path, sep_model: str) -> str:
    digest = await run_in_thread(hash_file_contents, raw_audio_path)
    key = f"{digest}-{sep_model}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def parse_bool(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.lower() in {"1", "true", "on", "yes"}


def safe_filename(name: str) -> str:
    stem = Path(name or "upload").name
    return stem.replace(" ", "_") or "upload"


def infer_media_digest(path: Path) -> Optional[str]:
    uploads_hash_root = (UPLOADS_DIR / UPLOAD_HASH_SUBDIR).resolve()
    try:
        relative = path.resolve().relative_to(uploads_hash_root)
    except ValueError:
        return None
    parts = relative.parts
    if len(parts) < 3:
        return None
    digest = parts[1]
    filename = parts[2]
    if digest and filename.startswith(digest):
        return digest
    return None


def hash_file_contents(path: Path, *, chunk_size: int = FILE_HASH_CHUNK_SIZE) -> str:
    hasher = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _persist_uploaded_file_sync(file: UploadFile, uploads_dir: Path) -> Path:
    uploads_dir.mkdir(parents=True, exist_ok=True)
    temp_path = uploads_dir / f".tmp_{uuid.uuid4().hex}"
    hasher = hashlib.sha1()
    try:
        if hasattr(file.file, "seek"):
            try:
                file.file.seek(0)
            except (OSError, io.UnsupportedOperation, AttributeError):
                pass
        bytes_written = 0
        with temp_path.open("wb") as dest:
            while True:
                chunk = file.file.read(FILE_HASH_CHUNK_SIZE)
                if not chunk:
                    break
                dest.write(chunk)
                hasher.update(chunk)
                bytes_written += len(chunk)
        if bytes_written == 0:
            raise HTTPException(400, "Uploaded file is empty.")
        digest = hasher.hexdigest()
        digest_dir = uploads_dir / UPLOAD_HASH_SUBDIR / digest[:2] / digest
        existing_path: Optional[Path] = None
        if digest_dir.exists():
            existing_path = next((p for p in digest_dir.iterdir() if p.is_file()), None)
        if existing_path:
            temp_path.unlink(missing_ok=True)
            return existing_path

        suffix = Path(file.filename or "").suffix or Path(safe_filename(file.filename or "")).suffix or ".bin"
        digest_dir.mkdir(parents=True, exist_ok=True)
        final_path = digest_dir / f"{digest}{suffix.lower()}"
        temp_path.replace(final_path)
        return final_path
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        try:
            file.file.close()
        except Exception:  # noqa: BLE001
            pass


def raw_audio_cache_key(media_digest: str) -> str:
    return media_digest


def raw_audio_cache_path(cache_key: str) -> Path:
    prefix = cache_key[:2] if len(cache_key) >= 2 else "00"
    return RAW_AUDIO_CACHE / prefix / cache_key / RAW_AUDIO_CACHE_FILENAME

async def store_raw_audio_cache(cache_key: str, source_path: Path) -> None:
    cache_file = raw_audio_cache_path(cache_key)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    await run_in_thread(shutil.copy, source_path, cache_file)


def emit_progress(event: Dict[str, Any]) -> None:
    reporter = PROGRESS_REPORTER.get()
    if reporter is None:
        return
    try:
        reporter(event)
    except Exception:  # noqa: BLE001
        logger.debug("Progress reporter failed for %s", event, exc_info=True)

#-------------------------------------------------------------------------------------------------------------#
#----------------------- Orchestrator's Helper class and async functions -------------------------------------#
#-------------------------------------------------------------------------------------------------------------#

async def persist_uploaded_file(file: UploadFile, uploads_dir: Path) -> Path:
    return await asyncio.to_thread(_persist_uploaded_file_sync, file, uploads_dir)

async def load_cached_raw_audio(cache_key: str, target_path: Path) -> bool:
    cache_file = raw_audio_cache_path(cache_key)
    if not cache_file.exists():
        return False
    target_path.parent.mkdir(parents=True, exist_ok=True)
    await run_in_thread(shutil.copy, cache_file, target_path)
    return True

async def wait_for_transcription_review(run_id: str) -> ASRResponse:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[ASRResponse] = loop.create_future()
    TRANSCRIPTION_REVIEW_WAITERS[run_id] = future
    try:
        return await future
    finally:
        stored = TRANSCRIPTION_REVIEW_WAITERS.pop(run_id, None)
        if stored is future and not future.done():
            future.cancel()
        TRANSCRIPTION_REVIEW_SESSIONS.pop(run_id, None)


async def wait_for_alignment_review(run_id: str) -> ASRResponse:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[ASRResponse] = loop.create_future()
    ALIGNMENT_REVIEW_WAITERS[run_id] = future
    try:
        return await future
    finally:
        stored = ALIGNMENT_REVIEW_WAITERS.pop(run_id, None)
        if stored is future and not future.done():
            future.cancel()

@dataclass
class WorkspaceManager:
    workspace: Path
    workspace_id: str
    persist_intermediate: bool
    temp_dirs: List[Optional[Path]] = field(default_factory=list)

    @classmethod
    def create(cls, base: Path, persist_intermediate: bool) -> "WorkspaceManager":
        workspace_id = str(uuid.uuid4())
        workspace = base / workspace_id
        workspace.mkdir(parents=True, exist_ok=True)
        return cls(workspace=workspace, workspace_id=workspace_id, persist_intermediate=persist_intermediate)

    def ensure_dir(self, relative: str | Path) -> Path:
        path = self.workspace / Path(relative)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def file_path(self, relative: str | Path) -> Path:
        path = self.workspace / Path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def make_temp_dir(self, label: str) -> Path:
        if self.persist_intermediate:
            return self.ensure_dir(label)
        temp_root = self.ensure_dir("_temp")
        path = Path(tempfile.mkdtemp(prefix=f"bluez_{label}_", dir=temp_root))
        self.temp_dirs.append(path)
        return path

    def maybe_dump_json(self, relative: str | Path, payload: Any, *, force: bool = False) -> str:
        if self.persist_intermediate or force:
            path = self.file_path(relative)
            path.write_text(json.dumps(payload, indent=2))
            return str(path)
        return ""
    
    def temp_file(self, suffix=""):
        """Return a temporary file path for ephemeral use."""
        return tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    
class StepTimer:
    def __init__(self) -> None:
        self.timings: Dict[str, float] = {}

    @contextmanager
    def time(self, label: str):
        reporter = PROGRESS_REPORTER.get()
        if reporter:
            try:
                reporter({"type": "step", "event": "start", "step": label})
            except Exception:  # noqa: BLE001
                logger.debug("Progress reporter failed for start of %s", label, exc_info=True)
        start = time.perf_counter()
        try:
            yield
        finally:
            duration = time.perf_counter() - start
            self.timings[label] = duration
            logger.info("%s completed in %.2fs", label, duration)
            if reporter:
                try:
                    reporter({"type": "step", "event": "end", "step": label, "duration": duration})
                except Exception:  # noqa: BLE001
                    logger.debug("Progress reporter failed for end of %s", label, exc_info=True)


async def run_in_thread(func, *args, **kwargs):
    return await asyncio.to_thread(func, *args, **kwargs)


async def run_subprocess(cmd: List[str], *, description: str) -> subprocess.CompletedProcess:
    def _run():
        return subprocess.run(cmd, check=True, capture_output=True, text=True)

    try:
        return await asyncio.to_thread(_run)
    except subprocess.CalledProcessError as exc:
        logger.error("%s\nSTDOUT: %s\nSTDERR: %s", description, exc.stdout, exc.stderr)
        raise HTTPException(500, f"{description}: {exc.stderr}") from exc

async def has_video_stream(path: str | Path) -> bool:
    p = Path(path)
    if p.suffix.lower() in AUDIO_EXTENSIONS:
        return False
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(p),
    ]
    try:
        proc = await run_subprocess(cmd, description="ffprobe stream query failed")
        return bool(proc.stdout.strip())
    except HTTPException:
        return False 

async def download_media_to_workspace(source_url: str, download_dir: Path) -> Path:
    logger.info("Downloading remote media: %s", source_url)
    emit_progress({"type": "status", "event": "download_start", "url": source_url})

    def _download() -> Path:
        try:
            import yt_dlp  # noqa: WPS433
        except ImportError as exc:
            raise HTTPException(
                500,
                "yt-dlp is required to download remote media sources. "
                "Install it in the orchestrator environment (e.g., `uv add yt-dlp`).",
            ) from exc

        ydl_opts = {
            "outtmpl": str(download_dir / "%(id)s.%(ext)s"),
            "merge_output_format": "mp4",
            "format": "bv*+ba/b",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "progress_hooks": [
                lambda d: emit_progress(
                    {
                        "type": "status",
                        "event": "download_progress",
                        "url": source_url,
                        "downloaded": d.get("downloaded_bytes"),
                        "total": d.get("total_bytes") or d.get("total_bytes_estimate"),
                    }
                ),
            ],
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source_url, download=True)
            filename = ydl.prepare_filename(info)
            requested = info.get("requested_downloads") or []
            for entry in requested:
                filepath = entry.get("filepath")
                if filepath:
                    filename = filepath
                    break
            return Path(filename)

    download_dir.mkdir(parents=True, exist_ok=True)
    local_path = await run_in_thread(_download)
    if not local_path.exists():
        raise HTTPException(500, f"Failed to download media from {source_url}")
    logger.info("Remote media downloaded to %s", local_path)
    emit_progress({
        "type": "status",
        "event": "download_complete",
        "url": source_url,
        "path": str(local_path),
    })
    return local_path


async def prepare_media_source(
    source: str,
    workspace: WorkspaceManager,
) -> Tuple[Path, Optional[str]]:
    if not source:
        raise HTTPException(400, "video_url must be provided")

    source = source.strip()
    if source.startswith(("http://", "https://")):
        download_dir = workspace.ensure_dir("downloads") if workspace.persist_intermediate else workspace.make_temp_dir("downloads")
        local_path = await download_media_to_workspace(source, download_dir)
    else:
        local_path = Path(resolve_media_path(source))

    media_digest = infer_media_digest(local_path)
    if media_digest is None:
        media_digest = await run_in_thread(hash_file_contents, local_path)

    suffix = local_path.suffix or ".mp4"
    source_dir = workspace.ensure_dir("source")
    destination = source_dir / f"input{suffix}"
    if local_path.resolve() != destination.resolve():
        await run_in_thread(shutil.copy2, local_path, destination)

    preview_payload = build_file_payload(destination)
    if preview_payload:
        emit_progress({
            "type": "source_preview",
            "path": str(destination),
            "preview": preview_payload,
        })

    return destination, media_digest


async def extract_audio_to_workspace(source_url: str, raw_audio_path: Path) -> None:
    if source_url.endswith(VIDEO_EXTENSIONS):
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            source_url,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(raw_audio_path),
        ]
        await run_subprocess(cmd, description="FFmpeg audio extraction failed")
    elif source_url.endswith(AUDIO_EXTENSIONS):
        if source_url.endswith(".wav"):
            await run_in_thread(shutil.copy, source_url, raw_audio_path)
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                source_url,
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(raw_audio_path),
            ]
            await run_subprocess(cmd, description="FFmpeg audio conversion failed")
    else:
        raise HTTPException(400, f"Unsupported file format: {source_url}")

    if not raw_audio_path.exists() or raw_audio_path.stat().st_size == 0:
        raise HTTPException(500, "Audio extraction produced an empty file")
    

async def load_cached_separation(cache_key: str, vocals_target: Path, background_target: Path) -> bool:
    cache_dir = SEPARATION_CACHE / cache_key
    vocals_cache = cache_dir / "vocals.wav"
    background_cache = cache_dir / "background.wav"
    if not vocals_cache.exists() or not background_cache.exists():
        return False

    await run_in_thread(shutil.copy, vocals_cache, vocals_target)
    await run_in_thread(shutil.copy, background_cache, background_target)
    return True


async def store_separation_cache(cache_key: str, vocals_source: Path, background_source: Path) -> None:
    cache_dir = SEPARATION_CACHE / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    await run_in_thread(shutil.copy, vocals_source, cache_dir / "vocals.wav")
    await run_in_thread(shutil.copy, background_source, cache_dir / "background.wav")

async def maybe_run_audio_separation(
    preprocessing_dir: Path,
    raw_audio_path: Path,
    sep_model: str,
    audio_sep: bool,
    dubbing_strategy: str,
) -> Tuple[Optional[Path], Optional[Path], str]:
    if not audio_sep and dubbing_strategy != "full_replacement":
        return None, None, dubbing_strategy
    
    vocals_path = preprocessing_dir / "vocals.wav"
    background_path = preprocessing_dir / "background.wav"

    cache_key = await separation_cache_key(raw_audio_path, sep_model)

    if await load_cached_separation(cache_key, vocals_path, background_path):
        logger.info("Loaded separated stems from cache")
        return vocals_path, background_path, dubbing_strategy

    model_file_dir = BASE / "models_cache" / "audio-separator-models" / Path(sep_model).stem
    logger.info("Starting audio separation with model %s", sep_model)
    try:
        await run_in_thread(
            separation,
            input_file=str(raw_audio_path),
            output_dir=str(vocals_path.parent),
            model_filename=sep_model,
            output_format="WAV",
            custom_output_names={"vocals": "vocals", get_non_vocals_stem(sep_model): "background"},
            model_file_dir=str(model_file_dir),
        )
    except ValueError as exc:
        logger.error("Audio separation failed with %s", exc)
        logger.error("Supported models:\n%s", json.dumps(filter_supported_models_grouped(), indent=2))
        return None, None, "default"

    if not vocals_path.exists() or not background_path.exists():
        logger.warning("Separation completed but expected stems are missing; falling back to user original audio and translation over dubbing strategy")
        return None, None, "translation_over"

    await store_separation_cache(cache_key, vocals_path, background_path)
    return vocals_path, background_path, dubbing_strategy


async def run_asr_step(
    client: httpx.AsyncClient,
    raw_audio_path: Path,
    asr_model: str,
    source_lang: Optional[str],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    *,
    perform_alignment: bool = True,
    diarize: bool = True,
) -> Tuple[ASRResponse, Optional[ASRResponse]]:
    asr_req = ASRRequest(
        audio_url=str(raw_audio_path),
        language_hint=source_lang if source_lang else None,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )
    raw_resp = await client.post(
        ASR_URL,
        params={"model_key": asr_model, "runner_index": 0},
        json=asr_req.model_dump(),
    )
    if raw_resp.status_code != 200:
        raise HTTPException(500, f"ASR transcription failed: {raw_resp.text}")

    raw_result = ASRResponse(**raw_resp.json())
    ensure_segment_ids(raw_result)
    raw_result.audio_url = str(raw_audio_path)

    if min_speakers is not None:
        raw_result.extra["min_speakers"] = min_speakers
    if max_speakers is not None:
        raw_result.extra["max_speakers"] = max_speakers

    if not perform_alignment:
        return raw_result, None

    align_payload = ASRResponse(**raw_result.model_dump())
    align_payload.extra["enable_diarization"] = diarize

    aligned_result = await align_asr_transcription(client, asr_model, align_payload, diarize=diarize)
    ensure_segment_ids(aligned_result)
    return raw_result, aligned_result


async def align_asr_transcription(
    client: httpx.AsyncClient,
    asr_model: str,
    transcription: ASRResponse,
    diarize: bool,
) -> ASRResponse:
    payload = transcription.model_dump()
    response = await client.post(
        ASR_URL,
        params={"model_key": asr_model, "runner_index": 1, "diarize": diarize},
        json=payload,
    )
    if response.status_code != 200:
        raise HTTPException(500, f"ASR alignment failed: {response.text}")
    return ASRResponse(**response.json())


async def run_translation_step(
    client: httpx.AsyncClient,
    tr_model: str,
    segments: List[Dict[str, Any]],
    source_lang: Optional[str],
    target_lang: Optional[str],
) -> ASRResponse:
    tr_req = TranslateRequest(
        segments=segments,
        source_lang=source_lang if source_lang else None,
        target_lang=target_lang if target_lang else None,
        )
    response = await client.post(TR_URL, params={"model_key": tr_model}, json=tr_req.model_dump())
    if response.status_code != 200:
        error_log = (
            f"Translation service call failed (model={tr_model}, "
            f"segments={len(segments)}, source_lang={source_lang}, target_lang={target_lang}): {response.text}"
        )
        logger.error(error_log)
        raise HTTPException(500, f"Translation failed: {response.text}")
    return ASRResponse(**response.json())


async def align_translation_segments(
    tr_result: ASRResponse,
    raw_asr_result: ASRResponse,
    aligned_asr_result: ASRResponse,
    translation_strategy: str,
    target_lang: str,
) -> ASRResponse:
    mappings = map_by_text_overlap(raw_asr_result.model_dump()["segments"], aligned_asr_result.model_dump()["segments"])
    for idx, tr in zip(mappings.keys(), tr_result.segments):
        mappings[idx]["full_text"] = tr.text

    return alignerWrapper(mappings, translation_strategy, target_lang, max_look_distance=3, verbose=True)


async def synthesize_tts(
    client: httpx.AsyncClient,
    tts_model: str,
    tr_result: ASRResponse,
    target_lang: str,
    workspace_path: Path,
) -> TTSResponse:
    ensure_segment_ids(tr_result)
    tts_segments = [
        SegmentAudioIn(
            start=seg.start,
            end=seg.end,
            text=seg.text,
            speaker_id=seg.speaker_id,
            lang=tr_result.language or target_lang,
            audio_prompt_url=seg.audio_url if seg.speaker_id else None,
            segment_id=seg.segment_id,
        )
        for seg in tr_result.segments
    ]

    tts_req = TTSRequest(segments=tts_segments, workspace=str(workspace_path), language=target_lang)
    response = await client.post(TTS_URL, params={"model_key": tts_model}, json=tts_req.model_dump())
    if response.status_code != 200:
        raise HTTPException(500, f"TTS failed: {response.text}")
    return TTSResponse(**response.json())


async def run_tts_review_session(
    run_id: str,
    language: Optional[str],
    tts_model: str,
    workspace_path: Path,
    translation: ASRResponse,
    tts_result: TTSResponse,
) -> None:
    key = tts_session_key(run_id, language)
    if key in TTS_REVIEW_SESSIONS:
        raise HTTPException(409, "TTS review already in progress for this run and language.")

    translation_map: Dict[str, Segment] = {seg.segment_id: seg for seg in translation.segments if seg.segment_id}
    segments_state: Dict[str, SegmentAudioOut] = { seg.segment_id: seg for seg in tts_result.segments if seg.segment_id}
    
    worker = TTS_WORKERS.get(tts_model)
    available_languages = []
    if worker and getattr(worker, "languages", None):
        available_languages = sorted({(lang or "").lower() for lang in worker.languages if lang})

    loop = asyncio.get_running_loop()
    future: asyncio.Future[bool] = loop.create_future()
    activation_event = asyncio.Event()
    session = TTSReviewSession(
        run_id=run_id,
        language=language or "",
        tts_model=tts_model,
        workspace=workspace_path,
        translation=translation_map,
        tts_response=tts_result,
        segments=segments_state,
        lock=asyncio.Lock(),
        future=future,
        languages=available_languages,
        activate_event=activation_event,
    )

    TTS_REVIEW_SESSIONS[key] = session
    TTS_REVIEW_WAITERS[key] = future

    queue = TTS_REVIEW_QUEUES.setdefault(run_id, deque())
    queue.append(key)
    if queue[0] == key:
        activation_event.set()

    await activation_event.wait()

    emit_progress(
        {
            "type": "tts_review",
            "run_id": run_id,
            "language": language,
            "tts_model": tts_model,
            "languages": available_languages,
            "segments": [serialize_tts_review_segment(state) for state in segments_state.values()],
        }
    )
    emit_progress({"type": "status", "event": "awaiting_tts_review"})

    try:
        await future
    finally:
        stored_waiter = TTS_REVIEW_WAITERS.get(key)
        if stored_waiter is future and not future.done():
            future.cancel()
        TTS_REVIEW_WAITERS.pop(key, None)
        TTS_REVIEW_SESSIONS.pop(key, None)

        queue = TTS_REVIEW_QUEUES.get(run_id)
        if queue is not None:
            was_front = len(queue) > 0 and queue[0] == key
            try:
                queue.remove(key)
            except ValueError:
                was_front = False

            if was_front and queue:
                next_key = queue[0]
                next_session = TTS_REVIEW_SESSIONS.get(next_key)
                if next_session:
                    next_session.activate_event.set()

            if not queue:
                TTS_REVIEW_QUEUES.pop(run_id, None)


async def regenerate_tts_segment_audio(
    session: TTSReviewSession,
    segment_id: str,
    text: str,
    lang: Optional[str],
    audio_prompt_url: Optional[str] = None,
) -> SegmentAudioOut:
    seg_lock = session.segment_locks.get(segment_id)
    if seg_lock is None:
        seg_lock = asyncio.Lock()
        session.segment_locks[segment_id] = seg_lock

    async with seg_lock:
        async with session.lock:
            state = session.segments.get(segment_id)
            if state is None:
                raise HTTPException(404, "Segment not found in current TTS review session.")

            translation_segment = session.translation.get(segment_id)
            if translation_segment is None:
                raise HTTPException(404, "Segment not available for regeneration.")

            updated_text = text.strip()
            desired_lang = (lang or translation_segment.lang or session.language)
            fallback_audio = state.audio_url
            segment_language = desired_lang or state.lang or translation_segment.lang or session.language

            segment_input = SegmentAudioIn(
                start=state.start,
                end=state.end,
                text=updated_text,
                speaker_id=state.speaker_id,
                lang=segment_language,
                audio_prompt_url= audio_prompt_url or state.audio_prompt_url,
                segment_id=segment_id,
                legacy_audio_path=state.audio_url,
            )
            workspace_value = str(session.workspace)

        client = get_http_client()
        tts_req = TTSRequest(
            segments=[segment_input],
            workspace=workspace_value,
            language=segment_language,
        )
        response = await client.post(TTS_URL, params={"model_key": session.tts_model}, json=tts_req.model_dump())
        if response.status_code != 200:
            raise HTTPException(500, f"TTS regeneration failed: {response.text}")

        regenerated = TTSResponse(**response.json())
        if not regenerated.segments:
            raise HTTPException(500, "TTS regeneration yielded no audio segments.")
        regenerated_segment = regenerated.segments[0]
        audio_url = regenerated_segment.audio_url or fallback_audio

        async with session.lock:
            state = session.segments.get(segment_id)
            if state is None:
                raise HTTPException(404, "Segment no longer available for regeneration.")
            translation_segment = session.translation.get(segment_id)
            if translation_segment is None:
                raise HTTPException(404, "Segment not available for regeneration.")

            translation_segment.text = updated_text
            translation_segment.lang = desired_lang

            state.text = updated_text
            state.lang = desired_lang
            state.audio_url = audio_url
            state.sample_rate = regenerated_segment.sample_rate

            return state


async def trim_tts_segments(tts_result: TTSResponse, vad_dir: Path) -> TTSResponse:
    vad_dir.mkdir(parents=True, exist_ok=True)
    trimmed_segments = []
    for idx, seg in enumerate(tts_result.segments):
        original_audio = Path(seg.audio_url)
        trimmed_audio = vad_dir / f"trimmed_{idx}_{original_audio.stem}.wav"
        try:
            _, output_path = await run_in_thread(
                trim_audio_with_vad,
                audio_path=seg.audio_url,
                output_path=trimmed_audio,
            )
            seg.audio_url = str(output_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("VAD trimming failed for segment %s: %s", idx, exc)
        trimmed_segments.append(seg)
    tts_result.segments = trimmed_segments
    return tts_result


async def concatenate_segments(
    tts_segments: List[Dict[str, Any]],
    output_file: Path,
    target_duration: float,
    translation_segments: List[Dict[str, Any]],
) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
    return await run_in_thread(
        concatenate_audio,
        segments=tts_segments,
        output_file=str(output_file),
        target_duration=target_duration,
        alpha=general_cfg.get("concatenation", {}).get("alpha", 0.25),
        min_dur=general_cfg.get("concatenation", {}).get("min_dur", 0.4),
        translation_segments=translation_segments,
    )


async def overlay_segments_on_background(
    segments: List[Dict[str, Any]],
    background_path: Path,
    output_path: Path,
    sophisticated: bool,
    speech_track: Path,
) -> None:
    await run_in_thread(
        overlay_on_background,
        segments,
        background_path=str(background_path),
        output_path=str(output_path),
        ducking_db=general_cfg.get("overlay_on_background", {}).get("ducking_db", 0.0),
        sophisticated=sophisticated,
        speech_track=str(speech_track),
    )


async def align_dubbed_audio(
    client: httpx.AsyncClient,
    asr_model: str,
    tr_result: ASRResponse,
    translation_segments: Optional[List[Dict[str, Any]]],
    final_audio_path: Path,
) -> ASRResponse:
    tr_result.audio_url = str(final_audio_path)
    tr_dict = tr_result.model_dump()
    if translation_segments is not None:
        tr_dict["segments"] = translation_segments

    response = await client.post(
        ASR_URL,
        params={"model_key": asr_model, "runner_index": 1, "diarize": False},
        json=tr_dict,
    )
    if response.status_code != 200:
        raise HTTPException(500, f"Second alignment failed: {response.text}")
    return ASRResponse(**response.json())


async def finalize_media(
    video_path: str,
    audio_path: Optional[Path],
    dubbed_path: Path,
    output_path: Optional[Path],
    subtitle_path: Optional[Path],
    style: Optional[Any],
    mobile_optimized: bool,
    dubbing_strategy: str,
    orig_duck: float = general_cfg.get("finalize_media", {}).get("ducking_db", 0.02),
) -> None:
    await run_in_thread(
        final,
        video_path=video_path,
        audio_path=str(audio_path) if audio_path else "",
        dubbed_path=str(dubbed_path),
        output_path=str(output_path) if output_path else "",
        subtitle_path=str(subtitle_path) if subtitle_path else None,
        sub_style=style,
        mobile_optimized=mobile_optimized,
        dubbing_strategy=dubbing_strategy,
        orig_duck=orig_duck,
    )

#-------------------------------------------------------------------------------------------------------------#
#--------------------------------------------------------------------------------------------------------------#



@app.on_event("startup")
async def startup_event() -> None:
    timeout = httpx.Timeout(connect=10.0, read=1200.0, write=10.0, pool=None)
    app.state.http_client = httpx.AsyncClient(timeout=timeout)
    OUTS.mkdir(parents=True, exist_ok=True)
    SEPARATION_CACHE.mkdir(parents=True, exist_ok=True)
    RAW_AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("shutdown")
async def shutdown_event() -> None:
    client = getattr(app.state, "http_client", None)
    if client:
        await client.aclose()


@app.get(OPTIONS_ROUTE)
async def pipeline_options() -> JSONResponse:
    return JSONResponse(
        {
            "asr_models": list_worker_models(ASR_WORKERS),
            "translation_models": list_worker_models(TR_WORKERS),
            "tts_models": list_worker_models(TTS_WORKERS),
            "audio_separation_models": list_audio_separation_models(),
            "translation_strategies": TRANSLATION_STRATEGIES,
            "dubbing_strategies": DUBBING_STRATEGIES,
            "subtitle_styles": sorted(STYLE_PRESETS.keys()),
        }
    )


@app.get(FILE_ROUTE)
async def pipeline_file(path: str) -> FileResponse:
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(OUTS)
    except ValueError as exc:
        raise HTTPException(403, "Invalid path") from exc

    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(resolved)


@app.post(RELEASE_ROUTE)
async def pipeline_release_media(token: str = Form(...)) -> JSONResponse:
    token = (token or "").strip()
    if not token:
        return JSONResponse({"status": "ignored"})
    try:
        target = resolve_cached_media_token(token)
    except HTTPException:
        return JSONResponse({"status": "invalid"}, status_code=200)
    if target.exists():
        cleanup_cached_media_path(target)
        return JSONResponse({"status": "released"})
    return JSONResponse({"status": "missing"})


@app.post(STOP_ROUTE)
async def pipeline_stop(run_id: str = Form(...)) -> JSONResponse:
    run_id = (run_id or "").strip()
    if not run_id:
        raise HTTPException(400, "run_id is required")
    task = ACTIVE_JOBS.get(run_id)
    if task is None:
        return JSONResponse({"status": "missing"})
    if task.done():
        ACTIVE_JOBS.pop(run_id, None)
        return JSONResponse({"status": "completed"})
    task.cancel()
    return JSONResponse({"status": "cancelling"})


@app.post(f"{JOBS_PREFIX}/transcription_review")
async def pipeline_submit_transcription_review(review: TranscriptionReviewRequest) -> JSONResponse:
    run_id = (review.run_id or "").strip()
    if not run_id:
        raise HTTPException(400, "run_id is required")
    future = TRANSCRIPTION_REVIEW_WAITERS.get(run_id)
    if future is None:
        raise HTTPException(404, "No pending transcription review for this run.")
    if future.done():
        raise HTTPException(409, "Transcription review already submitted for this run.")
    session = TRANSCRIPTION_REVIEW_SESSIONS.get(run_id)
    audio_duration = session.audio_duration if session else None
    tolerance = session.tolerance if session else TRANSCRIPTION_SEGMENT_TOLERANCE
    if audio_duration is not None and audio_duration <= tolerance:
        audio_duration = None

    allowed_languages = set((session.languages or []) if session else [])
    segments = review.transcription.segments or []
    sanitized: List[Segment] = []
    for segment in segments:
        start_raw = segment.start if segment.start is not None else 0.0
        end_raw = segment.end if segment.end is not None else start_raw
        try:
            start = float(start_raw)
        except (TypeError, ValueError):
            raise HTTPException(400, f"Invalid start time for segment {segment.segment_id or '?'}")
        try:
            end = float(end_raw)
        except (TypeError, ValueError):
            raise HTTPException(400, f"Invalid end time for segment {segment.segment_id or '?'}")
        if audio_duration is not None:
            if start < -tolerance or start > audio_duration + tolerance:
                raise HTTPException(
                    400,
                    f"Segment start {start:.3f}s exceeds audio bounds (duration {audio_duration:.3f}s).",
                )
            if end < -tolerance or end > audio_duration + tolerance:
                raise HTTPException(
                    400,
                    f"Segment end {end:.3f}s exceeds audio bounds (duration {audio_duration:.3f}s).",
                )
            start = max(0.0, min(start, audio_duration + tolerance))
            end = max(0.0, min(end, audio_duration + tolerance))
        if end < start:
            if end + tolerance >= start:
                end = start
            else:
                raise HTTPException(400, f"Segment end {end:.3f}s precedes start {start:.3f}s.")
        text = (segment.text or "").strip()
        lang = (segment.lang or "").strip().lower() or None
        if lang:
            allowed_languages.add(lang)
        segment.start = round(start, 3)
        segment.end = round(end, 3)
        segment.text = text
        segment.lang = lang
        segment.words = None
        sanitized.append(segment)
    sanitized.sort(key=lambda seg: seg.start if seg.start is not None else 0.0)
    review.transcription.segments = sanitized
    ensure_segment_ids(review.transcription)
    TRANSCRIPTION_REVIEW_SESSIONS.pop(run_id, None)
    future.set_result(review.transcription)
    return JSONResponse({"status": "accepted"})


@app.post(f"{JOBS_PREFIX}/alignment_review")
async def pipeline_submit_alignment_review(review: AlignmentReviewRequest) -> JSONResponse:
    run_id = (review.run_id or "").strip()
    if not run_id:
        raise HTTPException(400, "run_id is required")
    future = ALIGNMENT_REVIEW_WAITERS.get(run_id)
    if future is None:
        raise HTTPException(404, "No pending alignment review for this run.")
    if future.done():
        raise HTTPException(409, "Alignment review already submitted for this run.")
    future.set_result(review.alignment)
    return JSONResponse({"status": "accepted"})


@app.post(f"{JOBS_PREFIX}/tts_review")
async def pipeline_submit_tts_review(review: TTSReviewRequest) -> JSONResponse:
    run_id = (review.run_id or "").strip()
    if not run_id:
        raise HTTPException(400, "run_id is required")
    key = tts_session_key(run_id, review.language)
    session = TTS_REVIEW_SESSIONS.get(key)
    if session is None:
        raise HTTPException(404, "No pending TTS review for this run and language.")
    future = session.future
    if future.done():
        raise HTTPException(409, "TTS review already submitted for this language.")

    updates = {item.segment_id: item for item in review.segments}
    async with session.lock:
        for segment in session.translation.values():
            if not segment.segment_id:
                continue
            update = updates.get(segment.segment_id)
            if not update:
                continue
            segment.text = update.text.strip()
            if update.lang:
                segment.lang = update.lang
            state = session.segments.get(segment.segment_id)
            if state:
                state.text = segment.text
                state.lang = segment.lang or state.lang
        for audio_segment in session.tts_response.segments:
            if not audio_segment.segment_id:
                continue
            update = updates.get(audio_segment.segment_id)
            if not update:
                continue
            if update.lang:
                audio_segment.lang = update.lang
    if not future.done():
        future.set_result(True)
    emit_progress(
        {
            "type": "tts_review_complete",
            "run_id": run_id,
            "language": review.language,
        }
    )
    return JSONResponse({"status": "accepted"})


@app.post(f"{JOBS_PREFIX}/tts_review/regenerate")
async def pipeline_regenerate_tts_segment(
    run_id: str = Form(...),
    segment_id: str = Form(...),
    text: str = Form(...),
    language: Optional[str] = Form(None),
    lang: Optional[str] = Form(None),
    audio_prompt_file: Optional[UploadFile] = File(None),
) -> JSONResponse:
    run_id = (run_id or "").strip()
    if not run_id:
        raise HTTPException(400, "run_id is required")
    if not segment_id:
        raise HTTPException(400, "segment_id is required")
    key = tts_session_key(run_id, language)
    session = TTS_REVIEW_SESSIONS.get(key)
    if session is None:
        raise HTTPException(404, "No pending TTS review for this run and language.")
    if session.future.done():
        raise HTTPException(409, "TTS review already submitted for this language.")

    audio_prompt_url = None
    if audio_prompt_file and audio_prompt_file.filename:
        try:
            audio_prompts_dir = session.workspace / "audio_prompts"
            audio_prompts_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"{segment_id}_{safe_filename(audio_prompt_file.filename)}"
            audio_prompt_path = audio_prompts_dir / safe_name
            with audio_prompt_path.open("wb") as dest:
                content = await audio_prompt_file.read()
                dest.write(content)
            audio_prompt_url = str(audio_prompt_path)
            logger.info(f"Custom audio prompt uploaded for segment {segment_id}: {audio_prompt_url}")
        except Exception as exc:
            logger.warning(f"Failed to process audio prompt upload: {exc}")

    state = await regenerate_tts_segment_audio(session, segment_id, text, lang, audio_prompt_url)
    segment_payload = serialize_tts_review_segment(state)
    emit_progress(
        {
            "type": "tts_review_regenerated",
            "run_id": run_id,
            "language": language,
            "segment": segment_payload,
        }
    )
    return JSONResponse({"status": "ok", "segment": segment_payload})


@app.post(RUN_ROUTE)
async def pipeline_run(
        file: UploadFile | None = File(None),
        video_url: Optional[str] = Form(None),
        target_work: str = Form("dub"),
        target_langs: Optional[List[str]] = Form(None),
        source_lang: Optional[str] = Form(None),
        min_speakers: Optional[int] = Form(None),
        max_speakers: Optional[int] = Form(None),
        reuse_media_token: Optional[str] = Form(None),
        asr_model: Optional[str] = Form("auto"),
        tr_model: Optional[str] = Form("auto"),
        tts_model: Optional[str] = Form("auto"),
        sep_model: Optional[str] = Form("auto"),
        audio_sep: str = Form("true"),
        perform_vad_trimming: str = Form("true"),
        translation_strategy: str = Form("default"),
        dubbing_strategy: str = Form("default"),
        sophisticated_dub_timing: str = Form("true"),
        subtitle_style: Optional[str] = Form(None),
        persist_intermediate: str = Form("false"),
        involve_mode: str = Form("false"),
    ) -> StreamingResponse:
        uploads_dir = UPLOADS_DIR
        uploads_dir.mkdir(parents=True, exist_ok=True)

        provided_video_url = (video_url or "").strip() or None
        source_media: Optional[str] = None
        upload_path: Optional[Path] = None
        upload_token: Optional[str] = None
        remote_input_used = False
        subtitle_style = (subtitle_style or "").strip() or None
        if sep_model == "auto":
            sep_model = general_cfg.get("default_models", {}).get("sep", "melband_roformer_big_beta5e.ckpt")

        if file and file.filename:
            upload_path = await persist_uploaded_file(file, uploads_dir)
            source_media = str(upload_path)
            upload_token = str(upload_path.relative_to(uploads_dir))
        elif provided_video_url:
            source_media = provided_video_url
            remote_input_used = True
        elif reuse_media_token:
            cached_path = resolve_cached_media_token(reuse_media_token)
            if not cached_path.exists():
                raise HTTPException(400, "Cached media not found; please re-upload your file.")
            source_media = str(cached_path)
            upload_token = str(Path(reuse_media_token))
        else:
            raise HTTPException(400, "Provide either a media file or a video link.")

        run_id = str(uuid.uuid4())
        queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

        def report(event: Dict[str, Any]) -> None:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.debug("Progress queue full; dropping event: %s", event)

        async def run_pipeline() -> None:
            nonlocal upload_token
            await queue.put({"type": "run_id", "run_id": run_id})
            token = PROGRESS_REPORTER.set(report)
            try:
                result = await dub(
                    video_url=str(source_media),
                    target_work=target_work,
                    target_langs=target_langs,
                    source_lang=source_lang,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    sep_model=sep_model,
                    asr_model=asr_model,
                    tr_model=tr_model,
                    tts_model=tts_model,
                    audio_sep=parse_bool(audio_sep),
                    perform_vad_trimming=parse_bool(perform_vad_trimming),
                    translation_strategy=translation_strategy,
                    dubbing_strategy=dubbing_strategy,
                    sophisticated_dub_timing=parse_bool(sophisticated_dub_timing),
                    subtitle_style=subtitle_style,
                    persist_intermediate=parse_bool(persist_intermediate),
                    involve_mode=parse_bool(involve_mode),
                    run_id=run_id,
                )
                if not upload_token:
                    local_source = Path(result.get("source_media_local_path", "") or "")
                    if local_source.exists():
                        if remote_input_used:
                            digest = hashlib.sha1((provided_video_url or str(local_source)).encode("utf-8")).hexdigest()
                            cache_dir = uploads_dir / "remote" / digest
                            cache_dir.mkdir(parents=True, exist_ok=True)
                            cache_target = cache_dir / local_source.name
                        else:
                            cache_target = uploads_dir / local_source.name
                        cache_target.parent.mkdir(parents=True, exist_ok=True)
                        if local_source.resolve() != cache_target.resolve():
                            await run_in_thread(shutil.copy2, local_source, cache_target)
                        upload_token = str(cache_target.relative_to(uploads_dir))
                languages_payload = {}
                language_outputs = result.get("language_outputs") or {}
                for lang, data in language_outputs.items():
                    subtitles_aligned = data.get("subtitles", {}).get("aligned", {})
                    intermediate_payload = {}
                    for key, value in (data.get("intermediate_files") or {}).items():
                        intermediate_payload[key] = build_file_payload(value)
                    languages_payload[lang] = {
                        "final_video": build_file_payload(data.get("final_video_path")),
                        "final_audio": build_file_payload(data.get("final_audio_path")),
                        "speech_track": build_file_payload(data.get("speech_track")),
                        "subtitles": {
                            "aligned": {
                                "srt": build_file_payload(subtitles_aligned.get("srt")),
                                "vtt": build_file_payload(subtitles_aligned.get("vtt")),
                            }
                        },
                        "intermediate_files": intermediate_payload,
                    }
                event: Dict[str, Any] = {
                    "type": "complete",
                    "run_id": run_id,
                    "workspace_id": result.get("workspace_id"),
                    "final_video": build_file_payload(result.get("final_video_path")),
                    "final_audio": build_file_payload(result.get("final_audio_path")),
                    "speech_track": build_file_payload(result.get("speech_track")),
                    "source_video": build_file_payload(result.get("source_video")),
                    "default_language": result.get("default_language"),
                    "available_languages": result.get("available_languages", []),
                    "language_outputs": languages_payload,
                    "models": result.get("models", {}),
                    "subtitles": {
                        "original": {
                            "srt": build_file_payload(result.get("subtitles", {}).get("original", {}).get("srt")),
                            "vtt": build_file_payload(result.get("subtitles", {}).get("original", {}).get("vtt")),
                        },
                        "aligned": {
                            "srt": build_file_payload(result.get("subtitles", {}).get("aligned", {}).get("srt")),
                            "vtt": build_file_payload(result.get("subtitles", {}).get("aligned", {}).get("vtt")),
                        },
                    },
                    "intermediate_files": {
                        key: build_file_payload(value)
                        for key, value in (result.get("intermediate_files") or {}).items()
                        if isinstance(value, (str, Path))
                    },
                    "timings": result.get("timings", {}),
                    "cached_media_token": upload_token,
                }
                await queue.put(event)
            except asyncio.CancelledError:
                await queue.put({"type": "cancelled", "run_id": run_id})
            except HTTPException as exc:
                await queue.put({"type": "error", "run_id": run_id, "detail": exc.detail})
            except Exception as exc:  # noqa: BLE001
                logger.exception("Pipeline run_pipeline failed unexpectedly")
                await queue.put({"type": "error", "run_id": run_id, "detail": str(exc)})
            finally:
                ACTIVE_JOBS.pop(run_id, None)
                PROGRESS_REPORTER.reset(token)

        task = asyncio.create_task(run_pipeline())
        ACTIVE_JOBS[run_id] = task

        async def event_stream():
            sentinel = object()
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                except asyncio.TimeoutError:
                    yield "event: ping\ndata: {}\n\n"
                    continue
                if event is sentinel:
                    break
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("type") in ("complete", "error", "cancelled"):
                    break

        return StreamingResponse(event_stream(), media_type="text/event-stream")
