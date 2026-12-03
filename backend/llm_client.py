"""LLM lecture synthesis contract and DeepSeek OpenAI-compatible client."""

from __future__ import annotations

import asyncio
import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import Field, ValidationError, model_validator

from backend.parsers import ExtractedImage, ParsedDeck
from backend.schemas import LecturePayload, SourceMetadata, StrictModel
from backend.transcriber import TranscriptResult

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_TIMEOUT_SECONDS = 90.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_REPAIR_ATTEMPTS = 2
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*(.*?)\s*```",
    re.IGNORECASE | re.DOTALL,
)

_LANGUAGE_LABELS: dict[str, str] = {
    "en": "English (suitable for University of Nottingham Malaysia / UNM students)",
    "ru": "Russian (Русский)",
    "kk": "Kazakh (Қазақша)",
    "ms": "Malay (Bahasa Melayu)",
    "id": "Indonesian (Bahasa Indonesia)",
    "zh": "Chinese",
}


class LectureSynthesisInput(StrictModel):
    """Validated input bundle passed to the LLM lecture synthesizer."""

    deck: ParsedDeck | None = Field(default=None)
    transcript: TranscriptResult | None = Field(default=None)
    language: str = Field(default="ru", min_length=2, max_length=16)
    course_name: str | None = Field(default=None, min_length=1, max_length=200)
    lecturer: str | None = Field(default=None, min_length=1, max_length=200)
    lecture_title: str | None = Field(default=None, min_length=1, max_length=300)
    notes_text: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_has_input_source(self) -> LectureSynthesisInput:
        """Require at least a parsed slide deck, an audio transcript, or notes_text."""
        if self.deck is None and self.transcript is None and not self.notes_text:
            raise ValueError(
                "At least one of 'deck', 'transcript', or 'notes_text' must be provided."
            )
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


def _format_timestamp(seconds: float) -> str:
    """Format non-negative seconds as MM:SS or H:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def extract_json_text(raw_content: str) -> str:
    """Extract a JSON object string from raw LLM output or markdown code fences."""
    cleaned = raw_content.strip()
    if not cleaned:
        raise json.JSONDecodeError("Empty response from LLM.", cleaned, 0)

    for match in _FENCED_JSON_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        if candidate.startswith("{"):
            return candidate

    decoder = json.JSONDecoder()
    for index, ch in enumerate(cleaned):
        if ch == "{":
            try:
                _, end_idx = decoder.raw_decode(cleaned, index)
                return cleaned[index:end_idx]
            except json.JSONDecodeError:
                first_brace = cleaned.find("{")
                last_brace = cleaned.rfind("}")
                if last_brace > first_brace:
                    return cleaned[first_brace : last_brace + 1]
                break

    raise json.JSONDecodeError("No JSON object found in LLM response.", cleaned, 0)


def build_source_metadata(synthesis_input: LectureSynthesisInput) -> SourceMetadata:
    """Build accurate SourceMetadata from parsed slide deck and/or transcript."""
    deck = synthesis_input.deck
    transcript = synthesis_input.transcript
    return SourceMetadata(
        slides_filename=deck.filename if deck is not None else None,
        slides_format=deck.format if deck is not None else None,
        slide_count=deck.slide_count if deck is not None else None,
        audio_filename=transcript.filename if transcript is not None else None,
        audio_duration_seconds=transcript.duration_seconds if transcript is not None else None,
        language=synthesis_input.language,
        course_name=synthesis_input.course_name,
        lecturer=synthesis_input.lecturer,
    )


def collect_allowed_image_refs(synthesis_input: LectureSynthesisInput) -> list[ExtractedImage]:
    """Collect all extracted image descriptors from the slide deck."""
    if synthesis_input.deck is None:
        return []
    images: list[ExtractedImage] = []
    for slide in synthesis_input.deck.slides:
        images.extend(slide.images)
    return images


def _format_validation_error(exc: Exception) -> str:
    """Summarize JSON/Pydantic validation errors concisely for the repair prompt."""
    if isinstance(exc, ValidationError):
        lines = []
        for err in exc.errors()[:10]:
            loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
            msg = err.get("msg", "validation error")
            lines.append(f"- {loc}: {msg}")
        return "\n".join(lines)
    return str(exc)


class DeepSeekLLMClient(LectureLLMClient):
    """OpenAI-compatible async client for DeepSeek lecture synthesis with JSON auto-repair."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_repair_attempts: int = DEFAULT_MAX_REPAIR_ATTEMPTS,
        temperature: float = 0.2,
        retry_backoff_seconds: float = 0.5,
        use_json_response_format: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise LLMClientError(
                "DEEPSEEK_API_KEY is missing. Pass api_key explicitly or set DEEPSEEK_API_KEY in the environment."
            )

        resolved_base_url = (
            base_url
            if base_url is not None
            else os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)
        ).strip().rstrip("/")
        if not resolved_base_url:
            raise LLMClientError("DEEPSEEK_BASE_URL cannot be empty.")

        resolved_model = (
            model if model is not None else os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        ).strip()
        if not resolved_model:
            raise LLMClientError("DEEPSEEK_MODEL cannot be empty.")

        if timeout_seconds is not None:
            resolved_timeout = float(timeout_seconds)
        else:
            raw_timeout = os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "").strip()
            try:
                resolved_timeout = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_SECONDS
            except ValueError as exc:
                raise LLMClientError(
                    f"Invalid DEEPSEEK_TIMEOUT_SECONDS value: '{raw_timeout}'."
                ) from exc

        if resolved_timeout <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if max_repair_attempts < 0:
            raise ValueError("max_repair_attempts must be >= 0.")
        if retry_backoff_seconds < 0.0:
            raise ValueError("retry_backoff_seconds must be >= 0.")

        self.api_key = resolved_key
        self.base_url = resolved_base_url
        self.model = resolved_model
        self.timeout_seconds = resolved_timeout
        self.max_retries = max_retries
        self.max_repair_attempts = max_repair_attempts
        self.temperature = temperature
        self.retry_backoff_seconds = retry_backoff_seconds
        self.use_json_response_format = use_json_response_format
        self._transport = transport
        self._http_client = http_client

        if self.base_url.endswith("/chat/completions"):
            self.chat_completions_url = self.base_url
        else:
            self.chat_completions_url = f"{self.base_url}/chat/completions"

    def _resolve_title_hint(self, synthesis_input: LectureSynthesisInput) -> str:
        if synthesis_input.lecture_title:
            return synthesis_input.lecture_title
        if synthesis_input.deck is not None:
            for slide in synthesis_input.deck.slides:
                if slide.title:
                    return slide.title
            return synthesis_input.deck.filename
        if synthesis_input.transcript is not None:
            return synthesis_input.transcript.filename
        return "Untitled Lecture"

    def build_messages(self, synthesis_input: LectureSynthesisInput) -> list[dict[str, str]]:
        """Build system and user chat messages from LectureSynthesisInput."""
        target_lang_desc = _LANGUAGE_LABELS.get(
            synthesis_input.language.lower(),
            synthesis_input.language,
        )
        schema_json = json.dumps(LecturePayload.model_json_schema(), ensure_ascii=False)

        system_prompt = (
            "You are FAINTLESS, an academic lecture synthesizer for university students "
            "(including University of Nottingham Malaysia / UNM students).\n"
            "Your task is to convert raw lecture slides, speaker notes, and audio transcripts into "
            "a rigorous, detailed, exam-oriented study pack returned as a single JSON object.\n\n"
            "STRICT RULES:\n"
            "1. Output ONLY a valid JSON object matching the LecturePayload JSON schema below. "
            "Do not add extra keys anywhere (`extra=\"forbid\"`).\n"
            f"2. Write all generated prose (title, tldr, blocks, glossary, exam_traps, quiz) in target language: {target_lang_desc} (code: '{synthesis_input.language}').\n"
            "3. Preserve the provided SourceMetadata values accurately in `source`.\n"
            "4. Ground `slide_refs` in the 1-based slide numbers present in the input deck (or [] if no slides were provided).\n"
            "5. NEVER invent, guess, or alter `image_refs`. Every entry in `blocks[*].image_refs` MUST be copied verbatim from the provided `Available image_refs` list (or [] if none match or none are available).\n"
            "6. PRESERVE CONCRETE FACTUAL DETAIL (NO OVER-COMPRESSION): In every `NoteBlock` (`summary` and `key_points`), retain concrete examples, exact numbers, dates, percentages, thresholds, specific tool/platform/software/hardware/device names, lecturer anecdotes, caveats, and explicit distinctions/comparisons from the slides, speaker notes, transcript, or notes rather than collapsing them into vague high-level summaries.\n"
            "7. Produce thorough, exam-ready study sections: comprehensive `glossary` definitions (including acronyms and named concepts anchored to slide/context), high-yield `exam_traps` (common misconceptions, caveats, subtle distinctions, edge cases), and `quiz` items where `2 <= len(options) <= 6` and `0 <= correct_index < len(options)` with clear explanations.\n"
            "8. PLAIN READABLE PROSE vs. FORMULAS: Write all prose fields (`tldr`, `summary`, `key_points`, `glossary`, `exam_traps`, `quiz`) in clean, plain readable text. Do NOT wrap simple numbers, binary bits, units, or short tokens in raw `$...$` LaTeX delimiters (e.g., write `0/1`, `64-bit`, `100%` as plain text, NOT `$0/1$`). Put only genuine mathematical equations or symbolic expressions in `latex_formulas` as clean LaTeX strings without outer `$` or `$$` delimiters.\n\n"
            f"LecturePayload JSON Schema:\n{schema_json}"
        )

        source_metadata = build_source_metadata(synthesis_input)
        allowed_images = collect_allowed_image_refs(synthesis_input)
        title_hint = self._resolve_title_hint(synthesis_input)

        user_sections: list[str] = [
            f"Lecture title hint: {title_hint}",
            f"Target output language: {synthesis_input.language} ({target_lang_desc})",
            (
                "Synthesis Depth Guidance: Merge complementary details across slides, speaker notes, "
                "transcript, and additional notes. Keep concrete examples, exact numbers/durations, "
                "named tools/platforms/devices, and lecturer caveats intact."
            ),
            f"SourceMetadata (JSON):\n{source_metadata.model_dump_json(indent=2)}",
        ]

        if allowed_images:
            img_lines = [
                f'- image_ref: "{img.image_ref}" | slide_number: {img.slide_number} | caption: "{img.caption_hint or "N/A"}"'
                for img in allowed_images
            ]
            user_sections.append(
                "Available image_refs (ONLY these exact strings are allowed in NoteBlock.image_refs):\n"
                + "\n".join(img_lines)
            )
        else:
            user_sections.append(
                "Available image_refs: NONE (every NoteBlock.image_refs MUST be an empty list [])."
            )

        if synthesis_input.deck is not None:
            slide_blocks: list[str] = []
            for slide in synthesis_input.deck.slides:
                header = f"--- Slide {slide.slide_number}: {slide.title or '(untitled)'} ---"
                parts = [header]
                if slide.text:
                    parts.append(f"Text:\n{slide.text}")
                if slide.speaker_notes:
                    parts.append(f"Speaker notes:\n{slide.speaker_notes}")
                if slide.images:
                    refs = ", ".join(
                        f"{img.image_ref} ({img.caption_hint or 'image'})"
                        for img in slide.images
                    )
                    parts.append(f"Images on slide: {refs}")
                slide_blocks.append("\n".join(parts))
            user_sections.append("Slides Content:\n" + "\n\n".join(slide_blocks))

        if synthesis_input.transcript is not None:
            transcript = synthesis_input.transcript
            if transcript.segments:
                seg_lines = [
                    f"[{_format_timestamp(seg.start_seconds)} - {_format_timestamp(seg.end_seconds)}] {seg.text}"
                    for seg in transcript.segments
                ]
                transcript_body = "\n".join(seg_lines)
            else:
                transcript_body = transcript.full_text
            user_sections.append(
                f"Audio Transcript (detected language: {transcript.language}, duration: {_format_timestamp(transcript.duration_seconds)}):\n"
                + transcript_body
            )

        if synthesis_input.notes_text:
            user_sections.append(
                "Additional Lecture Notes / Context:\n" + synthesis_input.notes_text
            )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(user_sections)},
        ]

    @staticmethod
    def _extract_message_content(response_json: Any) -> str:
        """Extract assistant text content from an OpenAI-compatible chat completion response."""
        try:
            choices = response_json["choices"]
            content = choices[0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"Malformed chat completion response structure: {exc}") from exc

        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            text = "\n".join(parts).strip()
        else:
            raise LLMClientError(f"Unexpected message content type: {type(content).__name__}")

        if not text:
            raise LLMClientError("LLM returned an empty completion message.")
        return text

    async def _send_chat_request(
        self,
        client: httpx.AsyncClient,
        headers: dict[str, str],
        body: dict[str, Any],
    ) -> str:
        """Execute POST /chat/completions with exponential backoff on transient failures."""
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.post(
                    self.chat_completions_url,
                    headers=headers,
                    json=body,
                )
            except (httpx.TimeoutException, httpx.HTTPError) as exc:
                if attempt < self.max_retries:
                    if self.retry_backoff_seconds > 0:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                raise LLMClientError(
                    f"LLM request failed after {attempt + 1} attempt(s): {exc}"
                ) from exc

            if response.status_code >= 400:
                snippet = response.text[:400].strip()
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    if self.retry_backoff_seconds > 0:
                        await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                raise LLMClientError(
                    f"LLM API returned HTTP {response.status_code}: {snippet or 'no body'}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise LLMClientError(f"LLM API returned non-JSON HTTP body: {exc}") from exc

            return self._extract_message_content(payload)

        raise LLMClientError("LLM request failed after exhausting retries.")

    async def _request_completion(self, messages: list[dict[str, str]]) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.use_json_response_format:
            body["response_format"] = {"type": "json_object"}

        if self._http_client is not None:
            return await self._send_chat_request(self._http_client, headers, body)

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            return await self._send_chat_request(client, headers, body)

    @staticmethod
    def _parse_and_validate(
        raw_content: str,
        allowed_image_refs: set[str],
    ) -> LecturePayload:
        """Parse JSON from completion text, validate LecturePayload, and check image_refs."""
        json_text = extract_json_text(raw_content)
        data = json.loads(json_text)
        payload = LecturePayload.model_validate(data)

        used_refs = {ref for block in payload.blocks for ref in block.image_refs}
        disallowed = sorted(used_refs - allowed_image_refs)
        if disallowed:
            allowed_desc = sorted(allowed_image_refs) if allowed_image_refs else "NONE (must be [])"
            raise ValueError(
                f"Disallowed image_refs detected: {disallowed}. Allowed image_refs: {allowed_desc}."
            )

        return payload

    async def synthesize_lecture(
        self,
        synthesis_input: LectureSynthesisInput,
    ) -> LecturePayload:
        """Generate and strictly validate a LecturePayload, auto-repairing invalid JSON/schema."""
        allowed_image_refs = {
            img.image_ref for img in collect_allowed_image_refs(synthesis_input)
        }
        messages = self.build_messages(synthesis_input)

        for repair_attempt in range(self.max_repair_attempts + 1):
            raw_content = await self._request_completion(messages)
            try:
                return self._parse_and_validate(raw_content, allowed_image_refs)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                if repair_attempt >= self.max_repair_attempts:
                    raise LLMClientError(
                        f"Failed to obtain valid LecturePayload after {repair_attempt} repair attempt(s): {exc}"
                    ) from exc

                error_summary = _format_validation_error(exc)
                allowed_list = (
                    ", ".join(sorted(allowed_image_refs))
                    if allowed_image_refs
                    else "NONE (use [])"
                )
                repair_prompt = (
                    "Your previous JSON output failed strict LecturePayload validation:\n"
                    f"{error_summary}\n\n"
                    "Fix ONLY the invalid parts and return a single valid JSON object matching "
                    f"LecturePayload with no extra keys. Allowed image_refs: {allowed_list}."
                )
                messages.append({"role": "assistant", "content": raw_content})
                messages.append({"role": "user", "content": repair_prompt})

        raise LLMClientError("Failed to synthesize lecture.")
