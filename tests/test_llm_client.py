"""Unit tests for IlmuCodeLLMClient prompt construction, validation, repair, and HTTP error handling."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from backend.llm_client import (
    DEFAULT_ILMUCODE_BASE_URL,
    DEFAULT_ILMUCODE_MODEL,
    IlmuCodeLLMClient,
    LLMClientError,
    LectureSynthesisInput,
    extract_json_text,
)
from backend.parsers import ExtractedImage, ParsedDeck, ParsedSlide
from backend.transcriber import TranscriptResult, TranscriptSegment


def _build_synthesis_input(language: str = "en") -> LectureSynthesisInput:
    deck = ParsedDeck(
        filename="compilers_04.pdf",
        format="pdf",
        slide_count=2,
        slides=[
            ParsedSlide(
                slide_number=1,
                title="Lexical Analysis",
                text="Tokenizing source code using deterministic finite automata.",
                speaker_notes="Emphasize longest-match rule during scanning.",
                images=[
                    ExtractedImage(
                        image_ref="slide_001.png",
                        slide_number=1,
                        caption_hint="DFA transition diagram",
                        width=800,
                        height=600,
                    )
                ],
            ),
            ParsedSlide(
                slide_number=2,
                title="LL(1) Parsing",
                text="FIRST and FOLLOW sets determine predictive parsing table entries.",
                speaker_notes="",
                images=[],
            ),
        ],
    )
    transcript = TranscriptResult(
        filename="compilers_04.m4a",
        language="en",
        duration_seconds=125.0,
        full_text="Remember that left recursion breaks top-down LL(1) parsers.",
        segments=[
            TranscriptSegment(
                start_seconds=12.0,
                end_seconds=25.5,
                text="Remember that left recursion breaks top-down LL(1) parsers.",
            )
        ],
    )
    return LectureSynthesisInput(
        deck=deck,
        transcript=transcript,
        language=language,
        course_name="COMP3002 Compilers",
        lecturer="Dr. Tan",
        lecture_title="Lexical & Syntax Analysis",
    )


def _valid_payload_dict(image_refs: list[str] | None = None) -> dict[str, Any]:
    return {
        "title": "Lexical & Syntax Analysis",
        "tldr": "Covers DFA-based scanning and LL(1) predictive parsing with FIRST/FOLLOW sets.",
        "source": {
            "slides_filename": "compilers_04.pdf",
            "slides_format": "pdf",
            "slide_count": 2,
            "audio_filename": "compilers_04.m4a",
            "audio_duration_seconds": 125.0,
            "language": "en",
            "course_name": "COMP3002 Compilers",
            "lecturer": "Dr. Tan",
        },
        "blocks": [
            {
                "heading": "Lexical Analysis with DFAs",
                "summary": "Scanners group characters into tokens using maximal munch.",
                "key_points": ["Longest-match rule resolves token ambiguity"],
                "slide_refs": [1],
                "image_refs": image_refs if image_refs is not None else ["slide_001.png"],
                "latex_formulas": [r"\delta: Q \times \Sigma \to Q"],
            }
        ],
        "glossary": [
            {
                "term": "Maximal Munch",
                "definition": "Always match the longest valid token prefix.",
                "slide_or_context": "Slide 1 speaker notes",
            }
        ],
        "exam_traps": [
            {
                "trap": "Leaving direct left recursion in an LL(1) grammar.",
                "why_it_matters": "Predictive top-down parsers enter infinite recursion.",
                "slide_refs": [2],
            }
        ],
        "quiz": [
            {
                "question": "Why must left recursion be eliminated before building an LL(1) parser?",
                "options": [
                    "It causes infinite recursion in top-down prediction",
                    "It doubles the size of the DFA alphabet",
                ],
                "correct_index": 0,
                "explanation": "Top-down parsers expand the leftmost non-terminal repeatedly without consuming input.",
            }
        ],
    }


def _chat_completion_body(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def test_llm_client_configuration_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ILMUCODE_API_KEY", raising=False)
    with pytest.raises(LLMClientError, match="ILMUCODE_API_KEY"):
        IlmuCodeLLMClient()

    monkeypatch.setenv("ILMUCODE_API_KEY", "env-key-123")
    monkeypatch.setenv("ILMUCODE_BASE_URL", "https://custom.ilmu.example/v1/")
    monkeypatch.setenv("ILMUCODE_MODEL", "ilmu-pro-test")

    client = IlmuCodeLLMClient()
    assert client.api_key == "env-key-123"
    assert client.base_url == "https://custom.ilmu.example/v1"
    assert client.chat_completions_url == "https://custom.ilmu.example/v1/chat/completions"
    assert client.model == "ilmu-pro-test"

    monkeypatch.delenv("ILMUCODE_BASE_URL", raising=False)
    monkeypatch.delenv("ILMUCODE_MODEL", raising=False)
    default_client = IlmuCodeLLMClient(api_key="explicit-key")
    assert default_client.base_url == DEFAULT_ILMUCODE_BASE_URL
    assert default_client.model == DEFAULT_ILMUCODE_MODEL


def test_prompt_includes_metadata_slides_notes_images_and_transcript() -> None:
    client = IlmuCodeLLMClient(api_key="test-key")
    synthesis_input = _build_synthesis_input(language="en")
    messages = client.build_messages(synthesis_input)

    assert len(messages) == 2
    system_msg = messages[0]["content"]
    user_msg = messages[1]["content"]

    assert "UNM" in system_msg
    assert "NEVER invent, guess, or alter `image_refs`" in system_msg
    assert "Lexical & Syntax Analysis" in user_msg
    assert "COMP3002 Compilers" in user_msg
    assert "Dr. Tan" in user_msg
    assert 'image_ref: "slide_001.png" | slide_number: 1 | caption: "DFA transition diagram"' in user_msg
    assert "Emphasize longest-match rule during scanning." in user_msg
    assert "[00:12 - 00:25] Remember that left recursion breaks top-down LL(1) parsers." in user_msg


def test_extract_json_text_handles_fences_and_surrounding_prose() -> None:
    fenced = 'Here is your JSON:\n```json\n{"a": 1, "b": {"c": "}"}}\n```\nDone.'
    assert json.loads(extract_json_text(fenced)) == {"a": 1, "b": {"c": "}"}}

    prose = 'Sure! {"title": "OK", "count": 2} Hope that helps.'
    assert json.loads(extract_json_text(prose)) == {"title": "OK", "count": 2}


def test_synthesize_lecture_success_with_fenced_json() -> None:
    captured_requests: list[dict[str, Any]] = []
    payload_json = json.dumps(_valid_payload_dict())

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json=_chat_completion_body(f"```json\n{payload_json}\n```"),
        )

    client = IlmuCodeLLMClient(
        api_key="secret-ilmu-key",
        base_url="https://mock.ilmucode.test/v1",
        model="ilmu-large",
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["url"] == "https://mock.ilmucode.test/v1/chat/completions"
    assert req["auth"] == "Bearer secret-ilmu-key"
    assert req["body"]["model"] == "ilmu-large"
    assert req["body"]["response_format"] == {"type": "json_object"}

    assert result.title == "Lexical & Syntax Analysis"
    assert result.blocks[0].image_refs == ["slide_001.png"]
    assert result.quiz[0].correct_index == 0


def test_synthesize_lecture_repairs_invalid_json() -> None:
    calls: list[dict[str, Any]] = []
    valid_json = json.dumps(_valid_payload_dict())

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json=_chat_completion_body('{"title": "Broken"'))
        return httpx.Response(200, json=_chat_completion_body(valid_json))

    client = IlmuCodeLLMClient(
        api_key="test-key",
        max_repair_attempts=2,
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert len(calls) == 2
    second_messages = calls[1]["messages"]
    assert second_messages[-2]["role"] == "assistant"
    assert second_messages[-1]["role"] == "user"
    assert "failed strict LecturePayload validation" in second_messages[-1]["content"]
    assert result.title == "Lexical & Syntax Analysis"


def test_synthesize_lecture_repairs_validation_and_hallucinated_image_ref() -> None:
    calls: list[dict[str, Any]] = []
    bad_payload = _valid_payload_dict(image_refs=["invented_diagram.png"])
    bad_payload["quiz"][0]["correct_index"] = 99
    good_payload = _valid_payload_dict(image_refs=["slide_001.png"])

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(200, json=_chat_completion_body(json.dumps(bad_payload)))
        if len(calls) == 2:
            # First repair fixed quiz index, still hallucinated image_ref
            almost_good = _valid_payload_dict(image_refs=["invented_diagram.png"])
            return httpx.Response(200, json=_chat_completion_body(json.dumps(almost_good)))
        return httpx.Response(200, json=_chat_completion_body(json.dumps(good_payload)))

    client = IlmuCodeLLMClient(
        api_key="test-key",
        max_repair_attempts=2,
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert len(calls) == 3
    assert "Disallowed image_refs" in calls[2]["messages"][-1]["content"]
    assert result.blocks[0].image_refs == ["slide_001.png"]


def test_synthesize_lecture_exhausts_repair_attempts() -> None:
    call_count = 0
    invalid_payload = _valid_payload_dict()
    invalid_payload["blocks"] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(200, json=_chat_completion_body(json.dumps(invalid_payload)))

    client = IlmuCodeLLMClient(
        api_key="test-key",
        max_repair_attempts=2,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(LLMClientError, match="2 repair attempt"):
        asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert call_count == 3


def test_synthesize_lecture_http_401_fails_without_retry() -> None:
    call_count = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    client = IlmuCodeLLMClient(
        api_key="bad-key",
        max_retries=2,
        retry_backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(LLMClientError, match="HTTP 401"):
        asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert call_count == 1


def test_synthesize_lecture_http_500_retries_and_fails() -> None:
    call_count = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, text="Internal Server Error")

    client = IlmuCodeLLMClient(
        api_key="test-key",
        max_retries=2,
        retry_backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(LLMClientError, match="HTTP 500"):
        asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert call_count == 3


def test_synthesize_lecture_retries_transient_500_then_succeeds() -> None:
    call_count = 0
    valid_json = json.dumps(_valid_payload_dict())

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, json=_chat_completion_body(valid_json))

    client = IlmuCodeLLMClient(
        api_key="test-key",
        max_retries=2,
        retry_backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(client.synthesize_lecture(_build_synthesis_input()))
    assert call_count == 2
    assert result.title == "Lexical & Syntax Analysis"


def test_synthesize_lecture_timeout_maps_to_llm_client_error() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ReadTimeout("request timed out", request=request)

    client = IlmuCodeLLMClient(
        api_key="test-key",
        max_retries=1,
        retry_backoff_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(LLMClientError, match="failed after 2 attempt"):
        asyncio.run(client.synthesize_lecture(_build_synthesis_input()))

    assert call_count == 2
