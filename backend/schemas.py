"""Strict Pydantic v2 data contracts for FAINTLESS lecture synthesis and API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
PositiveSlideNumber = Annotated[int, Field(ge=1)]


class StrictModel(BaseModel):
    """Base schema enforcing strict field validation and whitespace trimming."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class SourceMetadata(StrictModel):
    """Metadata describing the lecture input sources (slides, audio, language)."""

    slides_filename: str | None = Field(default=None, min_length=1, max_length=255)
    slides_format: Literal["pdf", "pptx"] | None = Field(default=None)
    slide_count: int | None = Field(default=None, ge=1)
    audio_filename: str | None = Field(default=None, min_length=1, max_length=255)
    audio_duration_seconds: float | None = Field(default=None, ge=0.0)
    language: str = Field(default="ru", min_length=2, max_length=16)
    course_name: str | None = Field(default=None, min_length=1, max_length=200)
    lecturer: str | None = Field(default=None, min_length=1, max_length=200)


class NoteBlock(StrictModel):
    """Structured lecture note section linked to slides, images, and formulas."""

    heading: str = Field(..., min_length=1, max_length=300)
    summary: str = Field(..., min_length=1)
    key_points: list[NonEmptyStr] = Field(default_factory=list)
    slide_refs: list[PositiveSlideNumber] = Field(default_factory=list)
    image_refs: list[NonEmptyStr] = Field(default_factory=list)
    latex_formulas: list[NonEmptyStr] = Field(default_factory=list)


class GlossaryTerm(StrictModel):
    """Key term definition anchored to its slide or lecture context."""

    term: str = Field(..., min_length=1, max_length=200)
    definition: str = Field(..., min_length=1)
    slide_or_context: str = Field(..., min_length=1, max_length=300)


class ExamTrap(StrictModel):
    """Common exam misconception or subtle edge case highlighted in the lecture."""

    trap: str = Field(..., min_length=1)
    why_it_matters: str = Field(..., min_length=1)
    slide_refs: list[PositiveSlideNumber] = Field(default_factory=list)


class QuizQuestion(StrictModel):
    """Multiple-choice self-check question with explanation."""

    question: str = Field(..., min_length=1)
    options: list[NonEmptyStr] = Field(..., min_length=2, max_length=6)
    correct_index: int = Field(..., ge=0)
    explanation: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_correct_index(self) -> QuizQuestion:
        """Ensure correct_index points to an existing option."""
        if not (0 <= self.correct_index < len(self.options)):
            raise ValueError(
                f"correct_index ({self.correct_index}) must be in range [0, {len(self.options) - 1}]"
            )
        return self


class LecturePayload(StrictModel):
    """Complete structured output produced by the lecture processing pipeline."""

    title: str = Field(..., min_length=1, max_length=300)
    tldr: str = Field(..., min_length=1, max_length=2000)
    source: SourceMetadata = Field(default_factory=SourceMetadata)
    blocks: list[NoteBlock] = Field(..., min_length=1)
    glossary: list[GlossaryTerm] = Field(default_factory=list)
    exam_traps: list[ExamTrap] = Field(default_factory=list)
    quiz: list[QuizQuestion] = Field(default_factory=list)


class LectureRecord(LecturePayload):
    """Persisted lecture record with server-assigned identifier and timestamps."""

    id: str = Field(..., min_length=1, max_length=64)
    created_at: datetime
    updated_at: datetime


class LectureSummary(StrictModel):
    """Lightweight projection of a persisted lecture for history listings."""

    id: str
    title: str
    tldr: str
    source: SourceMetadata
    blocks_count: int = Field(..., ge=0)
    glossary_count: int = Field(..., ge=0)
    exam_traps_count: int = Field(..., ge=0)
    quiz_count: int = Field(..., ge=0)
    created_at: datetime
    updated_at: datetime


class LectureListResponse(StrictModel):
    """Paginated response wrapper for lecture history queries."""

    items: list[LectureSummary]
    total: int = Field(..., ge=0)


class HealthResponse(StrictModel):
    """Service health and storage readiness status."""

    status: Literal["ok"]
    service: str
    version: str
    storage_backend: Literal["sqlite"]
    lectures_count: int = Field(..., ge=0)
    deepseek_configured: bool = Field(default=False)
    groq_configured: bool = Field(default=False)
    pdf_engines: list[str] = Field(default_factory=list)
