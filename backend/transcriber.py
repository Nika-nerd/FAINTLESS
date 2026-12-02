"""Audio transcription providers and Groq Whisper implementation."""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from backend.schemas import NonEmptyStr, StrictModel

DEFAULT_GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
DEFAULT_MAX_FILE_BYTES = 24 * 1024 * 1024
DEFAULT_CHUNK_DURATION_SECONDS = 600
SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg", ".flac"}
)

_LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    "english": "en",
    "russian": "ru",
    "malay": "ms",
    "indonesian": "id",
    "chinese": "zh",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "arabic": "ar",
    "japanese": "ja",
    "korean": "ko",
    "kazakh": "kk",
}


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


class GroqWhisperTranscriber(AudioTranscriber):
    """AudioTranscriber backed by Groq Whisper (`whisper-large-v3-turbo`) with ffmpeg chunking."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_GROQ_WHISPER_MODEL,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        chunk_duration_seconds: int = DEFAULT_CHUNK_DURATION_SECONDS,
        client: Any | None = None,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
    ) -> None:
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive.")
        if chunk_duration_seconds <= 0:
            raise ValueError("chunk_duration_seconds must be positive.")

        self.model = model
        self.max_file_bytes = max_file_bytes
        self.chunk_duration_seconds = chunk_duration_seconds
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

        if client is not None:
            self._api_key = api_key or ""
            self._client: Any | None = client
        else:
            resolved_key = (
                api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
            ).strip()
            if not resolved_key:
                raise TranscriptionError(
                    "GROQ_API_KEY is missing. Pass api_key explicitly or set GROQ_API_KEY in the environment."
                )
            self._api_key = resolved_key
            self._client = None

    def _get_client(self) -> Any:
        """Lazily instantiate the AsyncGroq SDK client."""
        if self._client is not None:
            return self._client
        try:
            from groq import AsyncGroq
        except ImportError as exc:
            raise TranscriptionError(
                "The 'groq' package is required for GroqWhisperTranscriber."
            ) from exc
        self._client = AsyncGroq(api_key=self._api_key)
        return self._client

    @staticmethod
    def _normalize_language(raw: str | None, fallback: str | None) -> str:
        """Convert Whisper language labels (e.g. 'english') into short ISO-like codes."""
        for candidate in (raw, fallback, "en"):
            if not candidate:
                continue
            cleaned = candidate.strip().lower()
            if not cleaned:
                continue
            mapped = _LANGUAGE_NAME_TO_CODE.get(cleaned, cleaned)
            if len(mapped) >= 2:
                return mapped[:16]
        return "en"

    @staticmethod
    def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @classmethod
    def _parse_segments(
        cls,
        raw_segments: Any,
        offset_seconds: float,
    ) -> list[TranscriptSegment]:
        """Parse Groq verbose_json segments and shift timestamps by offset_seconds."""
        segments: list[TranscriptSegment] = []
        for raw_seg in raw_segments or []:
            text = str(cls._extract_field(raw_seg, "text", "") or "").strip()
            if not text:
                continue

            start = round(
                max(0.0, float(cls._extract_field(raw_seg, "start", 0.0))) + offset_seconds,
                3,
            )
            end_candidate = round(
                max(0.0, float(cls._extract_field(raw_seg, "end", 0.0))) + offset_seconds,
                3,
            )
            end = max(start, end_candidate)

            confidence: float | None = None
            raw_confidence = cls._extract_field(raw_seg, "confidence", None)
            if isinstance(raw_confidence, (int, float)):
                confidence = round(min(1.0, max(0.0, float(raw_confidence))), 4)
            else:
                avg_logprob = cls._extract_field(raw_seg, "avg_logprob", None)
                if isinstance(avg_logprob, (int, float)):
                    confidence = round(min(1.0, max(0.0, math.exp(float(avg_logprob)))), 4)

            segments.append(
                TranscriptSegment(
                    start_seconds=start,
                    end_seconds=end,
                    text=text,
                    confidence=confidence,
                )
            )
        return segments

    def _probe_duration_seconds(self, audio_path: Path) -> float | None:
        """Inspect media duration in seconds using ffprobe, returning None if unavailable."""
        try:
            proc = subprocess.run(
                [
                    self.ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            return None

        if proc.returncode != 0:
            return None
        try:
            duration = float(proc.stdout.strip())
            return duration if duration >= 0.0 else None
        except ValueError:
            return None

    def _split_audio_to_chunks(
        self,
        audio_path: Path,
        temp_dir: Path,
    ) -> list[tuple[Path, float]]:
        """Split oversized audio into size-compliant MP3 chunks with cumulative start offsets."""
        output_pattern = temp_dir / "chunk_%04d.mp3"
        cmd = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-f",
            "segment",
            "-segment_time",
            str(self.chunk_duration_seconds),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "64k",
            "-reset_timestamps",
            "1",
            str(output_pattern),
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except FileNotFoundError as exc:
            raise TranscriptionError(
                "ffmpeg is required to split audio files exceeding the Groq upload limit."
            ) from exc

        if proc.returncode != 0:
            stderr = proc.stderr.strip() or "unknown ffmpeg error"
            raise TranscriptionError(f"ffmpeg failed to split audio '{audio_path.name}': {stderr}")

        chunk_paths = sorted(temp_dir.glob("chunk_*.mp3"))
        if not chunk_paths:
            raise TranscriptionError(f"ffmpeg produced no audio chunks for '{audio_path.name}'.")

        chunks_with_offsets: list[tuple[Path, float]] = []
        offset = 0.0
        for chunk_path in chunk_paths:
            chunk_size = chunk_path.stat().st_size
            if chunk_size > self.max_file_bytes:
                raise TranscriptionError(
                    f"Audio chunk '{chunk_path.name}' ({chunk_size} bytes) still exceeds max_file_bytes ({self.max_file_bytes})."
                )
            chunks_with_offsets.append((chunk_path, round(offset, 3)))
            probed = self._probe_duration_seconds(chunk_path)
            offset += probed if probed is not None else float(self.chunk_duration_seconds)

        return chunks_with_offsets

    async def _transcribe_file(
        self,
        file_path: Path,
        language_hint: str | None,
        offset_seconds: float,
    ) -> tuple[str, str | None, float | None, list[TranscriptSegment]]:
        """Send a single audio file to Groq Whisper and normalize its response."""
        client = self._get_client()
        audio_bytes = await asyncio.to_thread(file_path.read_bytes)

        request_kwargs: dict[str, Any] = {
            "file": (file_path.name, audio_bytes),
            "model": self.model,
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment"],
        }
        if language_hint and language_hint.strip():
            request_kwargs["language"] = language_hint.strip()

        try:
            response = client.audio.transcriptions.create(**request_kwargs)
            if inspect.isawaitable(response):
                response = await response
        except Exception as exc:
            raise TranscriptionError(
                f"Groq Whisper transcription failed for '{file_path.name}': {exc}"
            ) from exc

        text = str(self._extract_field(response, "text", "") or "").strip()
        raw_language = self._extract_field(response, "language", None)
        raw_duration = self._extract_field(response, "duration", None)
        duration = float(raw_duration) if isinstance(raw_duration, (int, float)) else None
        raw_segments = self._extract_field(response, "segments", None)
        segments = self._parse_segments(raw_segments, offset_seconds=offset_seconds)

        return text, raw_language, duration, segments

    async def transcribe(
        self,
        audio_path: Path,
        language_hint: str | None = None,
    ) -> TranscriptResult:
        """Transcribe an audio file, splitting into chunks automatically if oversized."""
        if not audio_path.is_file():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        suffix = audio_path.suffix.lower()
        if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
            raise TranscriptionError(
                f"Unsupported audio format '{suffix or '<none>'}' for '{audio_path.name}'."
            )

        file_size = audio_path.stat().st_size
        if file_size == 0:
            raise TranscriptionError(f"Audio file '{audio_path.name}' is empty.")

        text_parts: list[str] = []
        all_segments: list[TranscriptSegment] = []
        detected_language: str | None = None
        total_duration = 0.0

        if file_size <= self.max_file_bytes:
            text, raw_lang, chunk_duration, segments = await self._transcribe_file(
                audio_path,
                language_hint=language_hint,
                offset_seconds=0.0,
            )
            if text:
                text_parts.append(text)
            all_segments.extend(segments)
            detected_language = raw_lang
            if chunk_duration is not None and chunk_duration >= 0.0:
                total_duration = chunk_duration
            elif segments:
                total_duration = segments[-1].end_seconds
            else:
                probed = await asyncio.to_thread(self._probe_duration_seconds, audio_path)
                total_duration = probed if probed is not None else 0.0
        else:
            with tempfile.TemporaryDirectory(prefix="faintless_audio_chunks_") as tmp_dir:
                chunks = await asyncio.to_thread(
                    self._split_audio_to_chunks,
                    audio_path,
                    Path(tmp_dir),
                )
                for chunk_path, offset_seconds in chunks:
                    text, raw_lang, chunk_duration, segments = await self._transcribe_file(
                        chunk_path,
                        language_hint=language_hint,
                        offset_seconds=offset_seconds,
                    )
                    if text:
                        text_parts.append(text)
                    all_segments.extend(segments)
                    if detected_language is None and raw_lang:
                        detected_language = raw_lang

                    chunk_end = offset_seconds + (
                        chunk_duration if chunk_duration is not None and chunk_duration >= 0.0 else 0.0
                    )
                    if segments:
                        chunk_end = max(chunk_end, segments[-1].end_seconds)
                    total_duration = max(total_duration, chunk_end)

        full_text = " ".join(part for part in text_parts if part).strip()
        if not full_text:
            raise TranscriptionError(
                f"Groq Whisper returned an empty transcription for '{audio_path.name}'."
            )

        return TranscriptResult(
            filename=audio_path.name,
            language=self._normalize_language(detected_language, language_hint),
            duration_seconds=round(max(0.0, total_duration), 3),
            full_text=full_text,
            segments=all_segments,
        )
