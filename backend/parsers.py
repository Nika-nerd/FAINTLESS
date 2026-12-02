"""Interface definitions for lecture slide deck parsers (PDF / PPTX)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import Field

from backend.schemas import NonEmptyStr, PositiveSlideNumber, StrictModel


class ExtractedImage(StrictModel):
    """Image asset extracted from a slide and saved into the lecture artifacts folder."""

    image_ref: NonEmptyStr
    slide_number: PositiveSlideNumber
    caption_hint: str | None = Field(default=None, min_length=1, max_length=500)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)


class ParsedSlide(StrictModel):
    """Normalized representation of a single slide from PDF or PPTX."""

    slide_number: PositiveSlideNumber
    title: str | None = Field(default=None, min_length=1, max_length=300)
    text: str = Field(default="")
    speaker_notes: str = Field(default="")
    images: list[ExtractedImage] = Field(default_factory=list)


class ParsedDeck(StrictModel):
    """Structured output produced by a slide parser implementation."""

    filename: NonEmptyStr
    format: Literal["pdf", "pptx"]
    slide_count: int = Field(..., ge=1)
    slides: list[ParsedSlide] = Field(..., min_length=1)


class SlideParserError(Exception):
    """Raised when a slide deck cannot be opened, validated, or parsed."""


class SlideParser(ABC):
    """Contract for slide parsers converting PDF/PPTX files into ParsedDeck."""

    @abstractmethod
    def supports(self, file_path: Path) -> bool:
        """Return True if this parser handles the given file extension or format."""

    @abstractmethod
    def parse(self, file_path: Path, artifacts_dir: Path) -> ParsedDeck:
        """Extract slide text, speaker notes, and image assets into artifacts_dir.

        Implementations must raise SlideParserError on unreadable or invalid files
        and never silently fabricate missing slides.
        """
