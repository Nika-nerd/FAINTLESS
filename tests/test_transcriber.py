"""Unit tests for GroqWhisperTranscriber with mock Groq SDK and audio chunking."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.transcriber import (
    DEFAULT_GROQ_WHISPER_MODEL,
    GroqWhisperTranscriber,
    TranscriptionError,
)


class _FakeTranscriptionsResource:
    def __init__(self, responses: list[Any] | None = None, error: Exception | None = None) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


class _FakeGroqClient:
    def __init__(self, responses: list[Any] | None = None, error: Exception | None = None) -> None:
        self.transcriptions = _FakeTranscriptionsResource(responses=responses, error=error)
        self.audio = SimpleNamespace(transcriptions=self.transcriptions)


def test_transcriber_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(TranscriptionError):
        GroqWhisperTranscriber()

    transcriber = GroqWhisperTranscriber(api_key="gsk_test_key")
    assert transcriber.model == DEFAULT_GROQ_WHISPER_MODEL


def test_transcriber_validation_errors(tmp_path: Path) -> None:
    fake_client = _FakeGroqClient()
    transcriber = GroqWhisperTranscriber(client=fake_client)

    with pytest.raises(TranscriptionError):
        asyncio.run(transcriber.transcribe(tmp_path / "missing.mp3"))

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(TranscriptionError):
        asyncio.run(transcriber.transcribe(bad_ext))

    empty_mp3 = tmp_path / "empty.mp3"
    empty_mp3.write_bytes(b"")
    with pytest.raises(TranscriptionError):
        asyncio.run(transcriber.transcribe(empty_mp3))


def test_transcriber_single_file_with_mock_client(tmp_path: Path) -> None:
    audio_file = tmp_path / "lecture_01.mp3"
    audio_file.write_bytes(b"ID3_FAKE_MP3_PAYLOAD")

    mock_response = SimpleNamespace(
        text="Welcome to neural networks.",
        language="english",
        duration=42.5,
        segments=[
            {"start": 0.0, "end": 4.2, "text": " Welcome to ", "avg_logprob": -0.2},
            {"start": 4.2, "end": 8.5, "text": "neural networks.", "avg_logprob": -0.1},
        ],
    )
    fake_client = _FakeGroqClient(responses=[mock_response])
    transcriber = GroqWhisperTranscriber(client=fake_client)

    result = asyncio.run(transcriber.transcribe(audio_file, language_hint="en"))

    assert result.filename == "lecture_01.mp3"
    assert result.language == "en"
    assert result.duration_seconds == 42.5
    assert result.full_text == "Welcome to neural networks."
    assert len(result.segments) == 2
    assert result.segments[0].start_seconds == 0.0
    assert result.segments[0].end_seconds == 4.2
    assert result.segments[0].text == "Welcome to"
    assert result.segments[0].confidence is not None
    assert 0.0 <= result.segments[0].confidence <= 1.0

    assert len(fake_client.transcriptions.calls) == 1
    call = fake_client.transcriptions.calls[0]
    assert call["model"] == DEFAULT_GROQ_WHISPER_MODEL
    assert call["response_format"] == "verbose_json"
    assert call["language"] == "en"


def test_transcriber_chunks_oversized_file_and_shifts_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    big_audio = tmp_path / "long_lecture.m4a"
    big_audio.write_bytes(b"0" * 200)

    chunk0 = tmp_path / "chunk_0000.mp3"
    chunk1 = tmp_path / "chunk_0001.mp3"
    chunk0.write_bytes(b"chunk0")
    chunk1.write_bytes(b"chunk1")

    responses = [
        {
            "text": "First segment.",
            "language": "english",
            "duration": 15.25,
            "segments": [{"start": 0.5, "end": 4.0, "text": "First segment."}],
        },
        {
            "text": "Second segment.",
            "language": "english",
            "duration": 6.0,
            "segments": [{"start": 1.0, "end": 5.5, "text": "Second segment."}],
        },
    ]
    fake_client = _FakeGroqClient(responses=responses)
    transcriber = GroqWhisperTranscriber(client=fake_client, max_file_bytes=64)

    monkeypatch.setattr(
        transcriber,
        "_split_audio_to_chunks",
        lambda audio_path, temp_dir: [(chunk0, 0.0), (chunk1, 15.25)],
    )

    result = asyncio.run(transcriber.transcribe(big_audio))

    assert len(fake_client.transcriptions.calls) == 2
    assert result.full_text == "First segment. Second segment."
    assert result.language == "en"
    assert len(result.segments) == 2
    assert result.segments[0].start_seconds == 0.5
    assert result.segments[0].end_seconds == 4.0
    assert result.segments[1].start_seconds == 16.25
    assert result.segments[1].end_seconds == 20.75
    assert result.duration_seconds == 21.25


def test_transcriber_real_ffmpeg_split_when_available(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not installed")

    audio_path = tmp_path / "silence.mp3"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "3",
            "-c:a",
            "libmp3lame",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"ffmpeg could not synthesize test mp3: {proc.stderr}")

    transcriber = GroqWhisperTranscriber(
        client=_FakeGroqClient(),
        max_file_bytes=1024 * 1024,
        chunk_duration_seconds=1,
    )
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    chunks = transcriber._split_audio_to_chunks(audio_path, chunks_dir)

    assert len(chunks) >= 2
    offsets = [offset for _, offset in chunks]
    assert offsets[0] == 0.0
    assert all(b > a for a, b in zip(offsets, offsets[1:]))
    assert all(path.is_file() and path.stat().st_size > 0 for path, _ in chunks)


def test_transcriber_wraps_groq_api_error(tmp_path: Path) -> None:
    audio_file = tmp_path / "lecture.mp3"
    audio_file.write_bytes(b"fake-audio")

    fake_client = _FakeGroqClient(error=RuntimeError("rate limit"))
    transcriber = GroqWhisperTranscriber(client=fake_client)

    with pytest.raises(TranscriptionError, match="rate limit"):
        asyncio.run(transcriber.transcribe(audio_file))
