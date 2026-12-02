"""SQLite-backed local persistence for FAINTLESS lecture records."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from backend.schemas import (
    LectureListResponse,
    LecturePayload,
    LectureRecord,
    LectureSummary,
    SourceMetadata,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "faintless.db"
DB_PATH_ENV_VAR = "FAINTLESS_DB_PATH"


class LectureStorage:
    """Thread-safe SQLite history store for processed lecture records."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is not None:
            resolved = Path(db_path)
        else:
            env_path = os.getenv(DB_PATH_ENV_VAR, "").strip()
            resolved = Path(env_path) if env_path else DEFAULT_DB_PATH
        self.db_path = resolved

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection, manage transaction, and always close it."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create the lectures table and ordering index if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lectures (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    tldr TEXT NOT NULL,
                    source_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    blocks_count INTEGER NOT NULL,
                    glossary_count INTEGER NOT NULL,
                    exam_traps_count INTEGER NOT NULL,
                    quiz_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_lectures_created_at
                ON lectures (created_at DESC)
                """
            )

    def save_lecture(
        self,
        payload: LecturePayload,
        lecture_id: str | None = None,
    ) -> LectureRecord:
        """Validate, assign metadata, and persist a lecture payload."""
        resolved_id = lecture_id or uuid4().hex
        now = datetime.now(timezone.utc)
        record = LectureRecord(
            id=resolved_id,
            created_at=now,
            updated_at=now,
            **payload.model_dump(),
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO lectures (
                    id,
                    title,
                    tldr,
                    source_json,
                    payload_json,
                    blocks_count,
                    glossary_count,
                    exam_traps_count,
                    quiz_count,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.title,
                    record.tldr,
                    record.source.model_dump_json(),
                    record.model_dump_json(),
                    len(record.blocks),
                    len(record.glossary),
                    len(record.exam_traps),
                    len(record.quiz),
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )

        return record

    def list_lectures(self, limit: int = 50, offset: int = 0) -> LectureListResponse:
        """Return paginated lecture summaries ordered from newest to oldest."""
        with self._connect() as conn:
            total_row = conn.execute("SELECT COUNT(*) AS cnt FROM lectures").fetchone()
            total = int(total_row["cnt"]) if total_row is not None else 0

            rows = conn.execute(
                """
                SELECT
                    id,
                    title,
                    tldr,
                    source_json,
                    blocks_count,
                    glossary_count,
                    exam_traps_count,
                    quiz_count,
                    created_at,
                    updated_at
                FROM lectures
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()

        items = [
            LectureSummary(
                id=row["id"],
                title=row["title"],
                tldr=row["tldr"],
                source=SourceMetadata.model_validate_json(row["source_json"]),
                blocks_count=row["blocks_count"],
                glossary_count=row["glossary_count"],
                exam_traps_count=row["exam_traps_count"],
                quiz_count=row["quiz_count"],
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]
        return LectureListResponse(items=items, total=total)

    def get_lecture(self, lecture_id: str) -> LectureRecord | None:
        """Load a full lecture record by its ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM lectures WHERE id = ?",
                (lecture_id,),
            ).fetchone()

        if row is None:
            return None
        return LectureRecord.model_validate_json(row["payload_json"])

    def delete_lecture(self, lecture_id: str) -> bool:
        """Delete a lecture by ID and return True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM lectures WHERE id = ?",
                (lecture_id,),
            )
            return cursor.rowcount > 0

    def count_lectures(self) -> int:
        """Return total number of stored lectures."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM lectures").fetchone()
            return int(row["cnt"]) if row is not None else 0
