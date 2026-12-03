"""FastAPI application and REST API endpoints for FAINTLESS."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.llm_client import (
    DeepSeekLLMClient,
    LLMClientError,
    LectureLLMClient,
    LectureSynthesisInput,
)
from backend.parsers import ParsedDeck, SlideParser, SlideParserError, get_slide_parser
from backend.pdf_exporter import (
    JinjaLecturePDFExporter,
    LecturePDFExporter,
    PDFExportError,
    PDFExportOptions,
)
from backend.schemas import (
    HealthResponse,
    LectureListResponse,
    LecturePayload,
    LectureRecord,
)
from backend.storage import LectureStorage
from backend.transcriber import (
    AudioTranscriber,
    GroqWhisperTranscriber,
    TranscriptResult,
    TranscriptionError,
)

APP_NAME = "FAINTLESS"
APP_VERSION = "0.1.0"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts"
ARTIFACTS_DIR_ENV_VAR = "FAINTLESS_ARTIFACTS_DIR"

logger = logging.getLogger("faintless")

_LECTURE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")


def load_env_file(dotenv_path: Path | str | None = None) -> bool:
    """Load variables from .env if present without overriding existing env vars."""
    path = Path(dotenv_path) if dotenv_path is not None else DEFAULT_ENV_PATH
    if not path.is_file():
        return False
    return bool(load_dotenv(dotenv_path=path, override=False))


def _is_env_configured(var_name: str) -> bool:
    return bool(os.getenv(var_name, "").strip())


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("FAINTLESS_CORS_ORIGINS", "").strip()
    if not raw:
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _clean_optional_str(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _sanitize_filename(raw_name: str | None, fallback: str) -> str:
    basename = Path(raw_name or "").name.strip()
    if not basename:
        return fallback
    cleaned = _SAFE_FILENAME_CHAR_RE.sub("_", basename).strip("._")
    return cleaned or fallback


def _resolve_lecture_dir(artifacts_root: Path, lecture_id: str) -> Path:
    if not _LECTURE_ID_RE.match(lecture_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid lecture ID.",
        )
    root_resolved = artifacts_root.resolve()
    lecture_dir = (root_resolved / lecture_id).resolve()
    if not lecture_dir.is_relative_to(root_resolved) or lecture_dir == root_resolved:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid lecture artifact directory.",
        )
    return lecture_dir


def _resolve_artifact_file(lecture_dir: Path, artifact_rel_path: str) -> Path:
    cleaned = artifact_rel_path.strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith("/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact path.",
        )

    rel = Path(cleaned)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal is not allowed.",
        )

    base = lecture_dir.resolve()
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal is not allowed.",
        )

    if not candidate.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact not found.",
        )
    return candidate


def _build_pdf_download_filename(title: str, lecture_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()
    if not slug:
        slug = f"faintless-{lecture_id[:8]}"
    return f"{slug[:80]}.pdf"


def get_storage(request: Request) -> LectureStorage:
    """Resolve the application-scoped LectureStorage instance."""
    return request.app.state.storage


def get_artifacts_dir(request: Request) -> Path:
    """Resolve the root directory for lecture uploads and rendered artifacts."""
    return request.app.state.artifacts_dir


def get_slide_parser_resolver(request: Request) -> Callable[[Path], SlideParser]:
    """Resolve the factory/selector returning a SlideParser for a slide path."""
    return request.app.state.slide_parser_resolver


def get_transcriber_factory(request: Request) -> Callable[[], AudioTranscriber]:
    """Resolve the factory creating an AudioTranscriber instance."""
    return request.app.state.transcriber_factory


def get_llm_client_factory(request: Request) -> Callable[[], LectureLLMClient]:
    """Resolve the factory creating a LectureLLMClient instance."""
    return request.app.state.llm_client_factory


def get_pdf_exporter_factory(request: Request) -> Callable[[Path], LecturePDFExporter]:
    """Resolve the factory creating a LecturePDFExporter bound to a lecture directory."""
    return request.app.state.pdf_exporter_factory


def get_pdf_engines_probe(request: Request) -> Callable[[], list[str]]:
    """Resolve the probe returning available PDF rendering engine names."""
    return request.app.state.pdf_engines_probe


def create_app(
    db_path: Path | str | None = None,
    artifacts_dir: Path | str | None = None,
    *,
    slide_parser_resolver: Callable[[Path], SlideParser] | None = None,
    transcriber_factory: Callable[[], AudioTranscriber] | None = None,
    llm_client_factory: Callable[[], LectureLLMClient] | None = None,
    pdf_exporter_factory: Callable[[Path], LecturePDFExporter] | None = None,
    pdf_engines_probe: Callable[[], list[str]] | None = None,
    load_env: bool = True,
) -> FastAPI:
    """Create and configure the FAINTLESS FastAPI application."""
    if load_env:
        load_env_file()

    storage = LectureStorage(db_path=db_path)

    if artifacts_dir is not None:
        resolved_artifacts = Path(artifacts_dir)
    else:
        env_artifacts = os.getenv(ARTIFACTS_DIR_ENV_VAR, "").strip()
        resolved_artifacts = Path(env_artifacts) if env_artifacts else DEFAULT_ARTIFACTS_DIR

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.storage.init_db()
        app.state.artifacts_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "%s v%s ready | db=%s | artifacts=%s | deepseek=%s | groq=%s | pdf_engines=%s",
            APP_NAME,
            APP_VERSION,
            app.state.storage.db_path,
            app.state.artifacts_dir,
            _is_env_configured("DEEPSEEK_API_KEY"),
            _is_env_configured("GROQ_API_KEY"),
            app.state.pdf_engines_probe(),
        )
        yield

    application = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description="Structured lecture synthesis, history, and exam prep API.",
        lifespan=lifespan,
    )
    application.state.storage = storage
    application.state.artifacts_dir = resolved_artifacts
    application.state.slide_parser_resolver = slide_parser_resolver or get_slide_parser
    application.state.transcriber_factory = transcriber_factory or GroqWhisperTranscriber
    application.state.llm_client_factory = llm_client_factory or DeepSeekLLMClient
    application.state.pdf_exporter_factory = pdf_exporter_factory or (
        lambda lecture_dir: JinjaLecturePDFExporter(artifacts_dir=lecture_dir)
    )
    application.state.pdf_engines_probe = (
        pdf_engines_probe or JinjaLecturePDFExporter.available_engines
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Frontend entry point not found.",
            )
        return FileResponse(index_path)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(
        store: LectureStorage = Depends(get_storage),
        probe_pdf_engines: Callable[[], list[str]] = Depends(get_pdf_engines_probe),
    ) -> HealthResponse:
        """Return service readiness, SQLite count, and backend service flags."""
        return HealthResponse(
            status="ok",
            service=APP_NAME,
            version=APP_VERSION,
            storage_backend="sqlite",
            lectures_count=store.count_lectures(),
            deepseek_configured=_is_env_configured("DEEPSEEK_API_KEY"),
            groq_configured=_is_env_configured("GROQ_API_KEY"),
            pdf_engines=probe_pdf_engines(),
        )

    @application.get(
        "/api/lectures",
        response_model=LectureListResponse,
        tags=["lectures"],
    )
    async def list_lectures(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        store: LectureStorage = Depends(get_storage),
    ) -> LectureListResponse:
        """List saved lectures ordered from newest to oldest."""
        return store.list_lectures(limit=limit, offset=offset)

    @application.post(
        "/api/lectures",
        response_model=LectureRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["lectures"],
    )
    async def create_lecture(
        payload: LecturePayload,
        store: LectureStorage = Depends(get_storage),
    ) -> LectureRecord:
        """Validate and persist a processed lecture payload."""
        return store.save_lecture(payload)

    @application.post(
        "/api/lectures/process",
        response_model=LectureRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["lectures"],
    )
    async def process_lecture(
        slides_file: UploadFile | None = File(default=None),
        audio_file: UploadFile | None = File(default=None),
        notes_text: str | None = Form(default=None),
        title: str | None = Form(default=None),
        course_name: str | None = Form(default=None),
        lecturer: str | None = Form(default=None),
        language: str = Form(default="en"),
        store: LectureStorage = Depends(get_storage),
        artifacts_root: Path = Depends(get_artifacts_dir),
        parser_resolver: Callable[[Path], SlideParser] = Depends(get_slide_parser_resolver),
        make_transcriber: Callable[[], AudioTranscriber] = Depends(get_transcriber_factory),
        make_llm_client: Callable[[], LectureLLMClient] = Depends(get_llm_client_factory),
    ) -> LectureRecord:
        """Process uploaded slides/audio/notes through the full FAINTLESS pipeline."""
        clean_notes = _clean_optional_str(notes_text)
        clean_title = _clean_optional_str(title)
        clean_course = _clean_optional_str(course_name)
        clean_lecturer = _clean_optional_str(lecturer)
        clean_language = (language or "en").strip()

        if not (2 <= len(clean_language) <= 16):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="language must be between 2 and 16 characters.",
            )

        has_slides = slides_file is not None and bool((slides_file.filename or "").strip())
        has_audio = audio_file is not None and bool((audio_file.filename or "").strip())
        if not has_slides and not has_audio and clean_notes is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one source: slides_file, audio_file, or notes_text.",
            )

        lecture_id = uuid4().hex
        lecture_dir = _resolve_lecture_dir(artifacts_root, lecture_id)
        uploads_dir = lecture_dir / "uploads"

        try:
            uploads_dir.mkdir(parents=True, exist_ok=True)
            deck: ParsedDeck | None = None
            transcript: TranscriptResult | None = None

            if has_slides and slides_file is not None:
                slide_bytes = await slides_file.read()
                if not slide_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Uploaded slides file is empty.",
                    )
                safe_slides_name = _sanitize_filename(slides_file.filename, "slides.pdf")
                slides_path = uploads_dir / safe_slides_name
                await asyncio.to_thread(slides_path.write_bytes, slide_bytes)

                try:
                    parser = parser_resolver(slides_path)
                    deck = await asyncio.to_thread(parser.parse, slides_path, lecture_dir)
                except SlideParserError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=str(exc),
                    ) from exc

            if has_audio and audio_file is not None:
                audio_bytes = await audio_file.read()
                if not audio_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Uploaded audio file is empty.",
                    )
                safe_audio_name = _sanitize_filename(audio_file.filename, "audio.mp3")
                audio_path = uploads_dir / safe_audio_name
                await asyncio.to_thread(audio_path.write_bytes, audio_bytes)

                try:
                    transcriber = make_transcriber()
                    transcript = await transcriber.transcribe(
                        audio_path,
                        language_hint=clean_language,
                    )
                except TranscriptionError as exc:
                    msg = str(exc)
                    if "Unsupported audio format" in msg or "is empty" in msg:
                        code = status.HTTP_422_UNPROCESSABLE_ENTITY
                    elif (
                        "GROQ_API_KEY" in msg
                        or "package is required" in msg
                        or "ffmpeg is required" in msg
                    ):
                        code = status.HTTP_503_SERVICE_UNAVAILABLE
                    else:
                        code = status.HTTP_502_BAD_GATEWAY
                    raise HTTPException(status_code=code, detail=msg) from exc

            try:
                synthesis_input = LectureSynthesisInput(
                    deck=deck,
                    transcript=transcript,
                    notes_text=clean_notes,
                    language=clean_language,
                    course_name=clean_course,
                    lecturer=clean_lecturer,
                    lecture_title=clean_title,
                )
            except ValidationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=exc.errors(),
                ) from exc

            try:
                llm_client = make_llm_client()
                payload = await llm_client.synthesize_lecture(synthesis_input)
            except LLMClientError as exc:
                msg = str(exc)
                code = (
                    status.HTTP_503_SERVICE_UNAVAILABLE
                    if "DEEPSEEK_API_KEY" in msg
                    else status.HTTP_502_BAD_GATEWAY
                )
                raise HTTPException(status_code=code, detail=msg) from exc

            return store.save_lecture(payload, lecture_id=lecture_id)
        except Exception:
            shutil.rmtree(lecture_dir, ignore_errors=True)
            raise

    @application.get(
        "/api/lectures/{lecture_id}",
        response_model=LectureRecord,
        tags=["lectures"],
    )
    async def get_lecture(
        lecture_id: str,
        store: LectureStorage = Depends(get_storage),
    ) -> LectureRecord:
        """Retrieve a full persisted lecture record by ID."""
        record = store.get_lecture(lecture_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Lecture '{lecture_id}' not found.",
            )
        return record

    @application.delete(
        "/api/lectures/{lecture_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["lectures"],
    )
    async def delete_lecture(
        lecture_id: str,
        store: LectureStorage = Depends(get_storage),
        artifacts_root: Path = Depends(get_artifacts_dir),
    ) -> Response:
        """Remove a persisted lecture record and its local artifact directory."""
        deleted = store.delete_lecture(lecture_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Lecture '{lecture_id}' not found.",
            )
        if _LECTURE_ID_RE.match(lecture_id):
            lecture_dir = _resolve_lecture_dir(artifacts_root, lecture_id)
            if lecture_dir.exists():
                shutil.rmtree(lecture_dir, ignore_errors=True)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @application.get(
        "/api/lectures/{lecture_id}/artifacts/{artifact_rel_path:path}",
        tags=["lectures"],
    )
    async def get_lecture_artifact(
        lecture_id: str,
        artifact_rel_path: str,
        store: LectureStorage = Depends(get_storage),
        artifacts_root: Path = Depends(get_artifacts_dir),
    ) -> FileResponse:
        """Serve an extracted slide image or artifact scoped strictly to lecture_id."""
        if store.get_lecture(lecture_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Lecture '{lecture_id}' not found.",
            )
        lecture_dir = _resolve_lecture_dir(artifacts_root, lecture_id)
        artifact_file = _resolve_artifact_file(lecture_dir, artifact_rel_path)
        return FileResponse(artifact_file)

    @application.get(
        "/api/lectures/{lecture_id}/pdf",
        tags=["lectures"],
    )
    async def export_lecture_pdf(
        lecture_id: str,
        include_glossary: bool = Query(default=True),
        include_exam_traps: bool = Query(default=True),
        include_quiz: bool = Query(default=True),
        include_quiz_answers: bool = Query(default=False),
        include_images: bool = Query(default=True),
        theme: Literal["light", "dark"] = Query(default="light"),
        page_size: Literal["A4", "Letter"] = Query(default="A4"),
        margin_mm: int = Query(default=16, ge=5, le=40),
        engine: Literal["auto", "weasyprint", "playwright"] = Query(default="auto"),
        store: LectureStorage = Depends(get_storage),
        artifacts_root: Path = Depends(get_artifacts_dir),
        make_pdf_exporter: Callable[[Path], LecturePDFExporter] = Depends(
            get_pdf_exporter_factory
        ),
    ) -> Response:
        """Render and download a PDF study pack for the specified lecture."""
        record = store.get_lecture(lecture_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Lecture '{lecture_id}' not found.",
            )

        options = PDFExportOptions(
            include_glossary=include_glossary,
            include_exam_traps=include_exam_traps,
            include_quiz=include_quiz,
            include_quiz_answers=include_quiz_answers,
            include_images=include_images,
            theme=theme,
            page_size=page_size,
            margin_mm=margin_mm,
            engine=engine,
        )
        lecture_dir = _resolve_lecture_dir(artifacts_root, lecture_id)
        exporter = make_pdf_exporter(lecture_dir)

        with tempfile.TemporaryDirectory(prefix="faintless_pdf_") as tmp_dir:
            tmp_pdf = Path(tmp_dir) / "study_pack.pdf"
            try:
                output_pdf = await asyncio.to_thread(
                    exporter.export,
                    record,
                    tmp_pdf,
                    options,
                )
            except PDFExportError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc

            pdf_bytes = await asyncio.to_thread(output_pdf.read_bytes)

        download_name = _build_pdf_download_filename(record.title, record.id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{download_name}"',
            },
        )

    return application


app = create_app()
