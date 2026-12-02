"""Interface definitions for LLM-based structured lecture synthesis."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import Field, model_validator

from backend.parsers import ParsedDeck
from backend.schemas import LecturePayload, StrictModel
from backend.transcriber import TranscriptResult


class LectureSynthesisInput(StrictModel):
    """Validated input bundle passed to the LLM lecture synthesizer."""

    deck: ParsedDeck | None = Field(default=None)
    transcript: TranscriptResult | None = Field(default=None)
    language: str = Field(default="ru", min_length=2, max_length=16)
    course_name: str | None = Field(default=None, min_length=1, max_length=200)
    lecturer: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def validate_has_input_source(self) -> LectureSynthesisInput:
        """Require at least a parsed slide deck or an audio transcript."""
        if self.deck is None and self.transcript is None:
            raise ValueError("At least one of 'deck' or 'transcript' must be provided.")
        return self


class LLMClientError(Exception):
    """Raised when the LLM provider fails or returns schema-invalid output."""


class LectureLLMClient(ABC):
    """Contract for LLM clients generating LecturePayload from lecture materials."""

    @abstractmethod
    async def synthesize_lecture(
        self,
        synthesis_input: LectureSynthesisInput,
    ) -> LecturePayload:
        """Transform parsed slides and/or transcript into a strict LecturePayload.

        Implementations must validate the model response against LecturePayload
        and raise LLMClientError if generation or validation fails.
        """
