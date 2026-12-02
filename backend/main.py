"""FastAPI application and REST API endpoints for FAINTLESS."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    HealthResponse,
    LectureListResponse,
    LecturePayload,
    LectureRecord,
)
from backend.storage import LectureStorage

APP_NAME = "FAINTLESS"
APP_VERSION = "0.1.0"
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("FAINTLESS_CORS_ORIGINS", "").strip()
    if not raw:
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def get_storage(request: Request) -> LectureStorage:
    """Resolve the application-scoped LectureStorage instance."""
    return request.app.state.storage


def create_app(db_path: Path | str | None = None) -> FastAPI:
    """Create and configure the FAINTLESS FastAPI application."""
    storage = LectureStorage(db_path=db_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.storage.init_db()
        yield

    application = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description="Structured lecture synthesis, history, and exam prep API.",
        lifespan=lifespan,
    )
    application.state.storage = storage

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
    ) -> HealthResponse:
        """Return service readiness and SQLite history count."""
        return HealthResponse(
            status="ok",
            service=APP_NAME,
            version=APP_VERSION,
            storage_backend="sqlite",
            lectures_count=store.count_lectures(),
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
    ) -> Response:
        """Remove a persisted lecture record by ID."""
        deleted = store.delete_lecture(lecture_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Lecture '{lecture_id}' not found.",
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return application


app = create_app()
