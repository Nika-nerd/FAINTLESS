"""Interface definitions for lecture audio transcription providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import Field, model_validator

from backend.schemas import NonEmptyStr, StrictModel


class TranscriptSegment(StrictModel):
    """Time-aligned segment of a transcribed lecture audio track."""

    start_seconds: float = Field(..., ge=0.0)
    end_seconds: float = Field(..., ge=0.0)
    text: NonEmptyStr
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_time_bounds(self) -> TranscriptSegment:
        """Ensure segment end timestamp does not precede start timestamp."""
        if self.end_seconds < self.start_seconds:
            raise ValueError(
                f"end_seconds ({self.end_seconds}) must be >= start_seconds ({self.start_seconds})"
            )
        return self


class TranscriptResult(StrictModel):
    """Normalized output returned by an audio transcription backend."""

    filename: NonEmptyStr
    language: str = Field(..., min_length=2, max_length=16)
    duration_seconds: float = Field(..., ge=0.0)
    full_text: NonEmptyStr
    segments: list[TranscriptSegment] = Field(default_factory=list)


class TranscriptionError(Exception):
    """Raised when audio preprocessing or speech-to-text transcription fails."""


class AudioTranscriber(ABC):
    """Contract for asynchronous lecture speech-to-text transcribers."""

    @abstractmethod
    async def transcribe(
        self,
        audio_path: Path,
        language_hint: str | None = None,
    ) -> TranscriptResult:
        """Transcribe an audio file into a time-segmented TranscriptResult.

        Implementations must raise TranscriptionError on unsupported codecs,
        missing files, or upstream API failures.
        """
