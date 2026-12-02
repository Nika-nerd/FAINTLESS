"""Interface definitions for exporting FAINTLESS lecture notes to PDF."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import Field

from backend.schemas import LectureRecord, StrictModel


class PDFExportOptions(StrictModel):
    """Configuration flags controlling which sections appear in the exported PDF."""

    include_glossary: bool = Field(default=True)
    include_exam_traps: bool = Field(default=True)
    include_quiz: bool = Field(default=True)
    include_quiz_answers: bool = Field(default=False)
    theme: Literal["light", "dark"] = Field(default="light")


class PDFExportError(Exception):
    """Raised when rendering or writing the lecture PDF document fails."""


class LecturePDFExporter(ABC):
    """Contract for rendering a persisted LectureRecord into a printable PDF."""

    @abstractmethod
    def export(
        self,
        lecture: LectureRecord,
        output_path: Path,
        options: PDFExportOptions | None = None,
    ) -> Path:
        """Render lecture content to output_path and return the written file path.

        Implementations must raise PDFExportError if rendering fails or output_path
        cannot be written.
        """
