"""Integration tests for full FAINTLESS pipeline API endpoints."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.llm_client import LLMClientError, LectureLLMClient, LectureSynthesisInput
from backend.main import create_app
from backend.parsers import (
    ExtractedImage,
    ParsedDeck,
    ParsedSlide,
    SlideParser,
    SlideParserError,
)
from backend.pdf_exporter import (
    JinjaLecturePDFExporter,
    LecturePDFExporter,
    PDFExportError,
    PDFExportOptions,
)
from backend.schemas import LecturePayload, LectureRecord
from backend.transcriber import AudioTranscriber, TranscriptResult, TranscriptSegment, TranscriptionError

MINIMAL_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


class _StubSlideParser(SlideParser):
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[Path] = []

    def supports(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in {".pdf", ".pptx"}

    def parse(self, file_path: Path, artifacts_dir: Path) -> ParsedDeck:
        self.calls.append(file_path)
        if self.error is not None:
            raise self.error
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "slide_001.png").write_bytes(MINIMAL_PNG_BYTES)
        return ParsedDeck(
            filename=file_path.name,
            format="pdf",
            slide_count=1,
            slides=[
                ParsedSlide(
                    slide_number=1,
                    title="Intro to Graphs",
                    text="BFS explores vertices level by level.",
                    speaker_notes="Contrast BFS with DFS.",
                    images=[
                        ExtractedImage(
                            image_ref="slide_001.png",
                            slide_number=1,
                            caption_hint="Rendered slide 1",
                            width=1,
                            height=1,
                        )
                    ],
                )
            ],
        )


class _StubTranscriber(AudioTranscriber):
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[Path, str | None]] = []

    async def transcribe(
        self,
        audio_path: Path,
        language_hint: str | None = None,
    ) -> TranscriptResult:
        self.calls.append((audio_path, language_hint))
        if self.error is not None:
            raise self.error
        return TranscriptResult(
            filename=audio_path.name,
            language=language_hint or "en",
            duration_seconds=95.0,
            full_text="Breadth-first search uses a FIFO queue.",
            segments=[
                TranscriptSegment(
                    start_seconds=0.0,
                    end_seconds=5.5,
                    text="Breadth-first search uses a FIFO queue.",
                )
            ],
        )


class _StubLLMClient(LectureLLMClient):
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.inputs: list[LectureSynthesisInput] = []

    async def synthesize_lecture(
        self,
        synthesis_input: LectureSynthesisInput,
    ) -> LecturePayload:
        self.inputs.append(synthesis_input)
        if self.error is not None:
            raise self.error

        image_refs = (
            [synthesis_input.deck.slides[0].images[0].image_ref]
            if synthesis_input.deck and synthesis_input.deck.slides[0].images
            else []
        )
        return LecturePayload(
            title=synthesis_input.lecture_title or "Graph Traversal",
            tldr="BFS uses a FIFO queue to find shortest paths in unweighted graphs.",
            source={
                "slides_filename": synthesis_input.deck.filename if synthesis_input.deck else None,
                "slides_format": synthesis_input.deck.format if synthesis_input.deck else None,
                "slide_count": synthesis_input.deck.slide_count if synthesis_input.deck else None,
                "audio_filename": synthesis_input.transcript.filename if synthesis_input.transcript else None,
                "audio_duration_seconds": (
                    synthesis_input.transcript.duration_seconds if synthesis_input.transcript else None
                ),
                "language": synthesis_input.language,
                "course_name": synthesis_input.course_name,
                "lecturer": synthesis_input.lecturer,
            },
            blocks=[
                {
                    "heading": "Breadth-First Search",
                    "summary": "Explores neighbors layer by layer using a queue.",
                    "key_points": ["Time complexity O(V + E)"],
                    "slide_refs": [1] if synthesis_input.deck else [],
                    "image_refs": image_refs,
                    "latex_formulas": [r"O(|V| + |E|)"],
                }
            ],
            glossary=[],
            exam_traps=[],
            quiz=[],
        )


class _StubPDFExporter(LecturePDFExporter):
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, PDFExportOptions | None]] = []

    def export(
        self,
        lecture: LectureRecord,
        output_path: Path,
        options: PDFExportOptions | None = None,
    ) -> Path:
        self.calls.append((lecture.id, options))
        if self.error is not None:
            raise self.error
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"%PDF-1.4\n%stub\n%%EOF\n")
        return output_path


def test_process_lecture_requires_at_least_one_source(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "test.db",
        artifacts_dir=tmp_path / "artifacts",
    )
    with TestClient(app) as client:
        resp = client.post("/api/lectures/process", data={"language": "en"})
        assert resp.status_code == 400
        assert "at least one source" in resp.json()["detail"].lower()

        bad_lang = client.post(
            "/api/lectures/process",
            data={"language": "x", "notes_text": "Some notes"},
        )
        assert bad_lang.status_code == 422


def test_process_lecture_full_pipeline_and_artifact_serving(tmp_path: Path) -> None:
    parser = _StubSlideParser()
    transcriber = _StubTranscriber()
    llm_client = _StubLLMClient()
    artifacts_root = tmp_path / "artifacts"

    app = create_app(
        db_path=tmp_path / "test.db",
        artifacts_dir=artifacts_root,
        slide_parser_resolver=lambda _: parser,
        transcriber_factory=lambda: transcriber,
        llm_client_factory=lambda: llm_client,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/lectures/process",
            data={
                "title": "Graphs & BFS",
                "course_name": "COMP2001",
                "lecturer": "Dr. Lee",
                "language": "en",
                "notes_text": "Focus on queue invariant.",
            },
            files={
                "slides_file": ("graphs.pdf", b"%PDF-fake", "application/pdf"),
                "audio_file": ("graphs.mp3", b"ID3-fake", "audio/mpeg"),
            },
        )
        assert resp.status_code == 201
        created = resp.json()
        lecture_id = created["id"]

        assert created["title"] == "Graphs & BFS"
        assert created["source"]["slides_filename"] == "graphs.pdf"
        assert created["source"]["audio_filename"] == "graphs.mp3"
        assert created["blocks"][0]["image_refs"] == ["slide_001.png"]

        assert len(parser.calls) == 1
        assert len(transcriber.calls) == 1
        assert transcriber.calls[0][1] == "en"
        assert len(llm_client.inputs) == 1
        assert llm_client.inputs[0].notes_text == "Focus on queue invariant."

        artifact_resp = client.get(f"/api/lectures/{lecture_id}/artifacts/slide_001.png")
        assert artifact_resp.status_code == 200
        assert artifact_resp.content == MINIMAL_PNG_BYTES

        del_resp = client.delete(f"/api/lectures/{lecture_id}")
        assert del_resp.status_code == 204
        assert not (artifacts_root / lecture_id).exists()


def test_process_lecture_notes_only_skips_parser_and_transcriber(tmp_path: Path) -> None:
    parser = _StubSlideParser()
    transcriber = _StubTranscriber()
    llm_client = _StubLLMClient()

    app = create_app(
        db_path=tmp_path / "test.db",
        artifacts_dir=tmp_path / "artifacts",
        slide_parser_resolver=lambda _: parser,
        transcriber_factory=lambda: transcriber,
        llm_client_factory=lambda: llm_client,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/lectures/process",
            data={
                "title": "Notes Only Lecture",
                "language": "en",
                "notes_text": "Eigenvalues satisfy Av = lambda v.",
            },
        )
        assert resp.status_code == 201
        assert parser.calls == []
        assert transcriber.calls == []
        assert len(llm_client.inputs) == 1
        assert llm_client.inputs[0].deck is None
        assert llm_client.inputs[0].transcript is None
        assert llm_client.inputs[0].notes_text == "Eigenvalues satisfy Av = lambda v."


def test_process_lecture_error_mapping_and_cleanup(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "artifacts"

    app_bad_pdf = create_app(
        db_path=tmp_path / "db1.db",
        artifacts_dir=artifacts_root,
        slide_parser_resolver=lambda _: _StubSlideParser(error=SlideParserError("Corrupt PDF")),
        transcriber_factory=lambda: _StubTranscriber(),
        llm_client_factory=lambda: _StubLLMClient(),
    )
    with TestClient(app_bad_pdf) as client:
        resp = client.post(
            "/api/lectures/process",
            files={"slides_file": ("bad.pdf", b"%PDF-broken", "application/pdf")},
        )
        assert resp.status_code == 422
        assert "Corrupt PDF" in resp.json()["detail"]
        assert list(artifacts_root.iterdir()) == []

    app_missing_groq = create_app(
        db_path=tmp_path / "db2.db",
        artifacts_dir=artifacts_root,
        transcriber_factory=lambda: _StubTranscriber(
            error=TranscriptionError("GROQ_API_KEY is missing.")
        ),
        llm_client_factory=lambda: _StubLLMClient(),
    )
    with TestClient(app_missing_groq) as client:
        resp = client.post(
            "/api/lectures/process",
            files={"audio_file": ("lec.mp3", b"audio", "audio/mpeg")},
        )
        assert resp.status_code == 503

    app_llm_fail = create_app(
        db_path=tmp_path / "db3.db",
        artifacts_dir=artifacts_root,
        llm_client_factory=lambda: _StubLLMClient(error=LLMClientError("Upstream 500")),
    )
    with TestClient(app_llm_fail) as client:
        resp = client.post(
            "/api/lectures/process",
            data={"notes_text": "Valid notes"},
        )
        assert resp.status_code == 502

    app_missing_deepseek = create_app(
        db_path=tmp_path / "db4.db",
        artifacts_dir=artifacts_root,
        llm_client_factory=lambda: _StubLLMClient(
            error=LLMClientError("DEEPSEEK_API_KEY is missing.")
        ),
    )
    with TestClient(app_missing_deepseek) as client:
        resp = client.post(
            "/api/lectures/process",
            data={"notes_text": "Valid notes"},
        )
        assert resp.status_code == 503
        assert list(artifacts_root.iterdir()) == []


def test_artifact_endpoint_path_traversal_and_not_found(tmp_path: Path) -> None:
    artifacts_root = tmp_path / "artifacts"
    (tmp_path / "secret.png").write_bytes(b"SECRET")
    artifacts_root.mkdir(parents=True, exist_ok=True)
    (artifacts_root / "outside.png").write_bytes(b"OUTSIDE")

    app = create_app(
        db_path=tmp_path / "test.db",
        artifacts_dir=artifacts_root,
        llm_client_factory=lambda: _StubLLMClient(),
    )

    with TestClient(app) as client:
        missing_lecture = client.get("/api/lectures/unknown-id/artifacts/slide_001.png")
        assert missing_lecture.status_code == 404

        created = client.post(
            "/api/lectures/process",
            data={"notes_text": "Sample"},
        ).json()
        lecture_id = created["id"]

        missing_file = client.get(f"/api/lectures/{lecture_id}/artifacts/missing.png")
        assert missing_file.status_code == 404

        traversal_encoded = client.get(
            f"/api/lectures/{lecture_id}/artifacts/..%2Foutside.png"
        )
        assert traversal_encoded.status_code == 400

        traversal_nested = client.get(
            f"/api/lectures/{lecture_id}/artifacts/sub%2F..%2F..%2Foutside.png"
        )
        assert traversal_nested.status_code == 400


def test_pdf_export_endpoint_success_options_and_503(tmp_path: Path) -> None:
    exporter = _StubPDFExporter()
    app = create_app(
        db_path=tmp_path / "test.db",
        artifacts_dir=tmp_path / "artifacts",
        llm_client_factory=lambda: _StubLLMClient(),
        pdf_exporter_factory=lambda _: exporter,
    )

    with TestClient(app) as client:
        missing_resp = client.get("/api/lectures/missing-id/pdf")
        assert missing_resp.status_code == 404

        created = client.post(
            "/api/lectures/process",
            data={"title": "Neural Networks 101", "notes_text": "Backprop notes"},
        ).json()
        lecture_id = created["id"]

        pdf_resp = client.get(
            f"/api/lectures/{lecture_id}/pdf",
            params={
                "include_quiz": "false",
                "include_images": "false",
                "include_quiz_answers": "true",
                "theme": "dark",
                "page_size": "Letter",
                "engine": "playwright",
            },
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert "attachment; filename=\"neural-networks-101.pdf\"" in pdf_resp.headers["content-disposition"]
        assert pdf_resp.content.startswith(b"%PDF-")

        assert len(exporter.calls) == 1
        called_id, opts = exporter.calls[0]
        assert called_id == lecture_id
        assert opts is not None
        assert opts.include_quiz is False
        assert opts.include_images is False
        assert opts.include_quiz_answers is True
        assert opts.theme == "dark"
        assert opts.page_size == "Letter"
        assert opts.engine == "playwright"

    failing_exporter = _StubPDFExporter(error=PDFExportError("No PDF engine installed"))
    app_fail = create_app(
        db_path=tmp_path / "test_fail.db",
        artifacts_dir=tmp_path / "artifacts_fail",
        llm_client_factory=lambda: _StubLLMClient(),
        pdf_exporter_factory=lambda _: failing_exporter,
    )
    with TestClient(app_fail) as client:
        created = client.post(
            "/api/lectures/process",
            data={"notes_text": "Some notes"},
        ).json()
        fail_resp = client.get(f"/api/lectures/{created['id']}/pdf")
        assert fail_resp.status_code == 503
        assert "No PDF engine installed" in fail_resp.json()["detail"]


def test_pdf_export_endpoint_real_pdf_when_engine_available(tmp_path: Path) -> None:
    engines = JinjaLecturePDFExporter.available_engines()
    if not engines:
        pytest.skip("No PDF rendering engine is available on this host")

    app = create_app(
        db_path=tmp_path / "real_pdf.db",
        artifacts_dir=tmp_path / "real_pdf_artifacts",
        llm_client_factory=lambda: _StubLLMClient(),
    )
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["pdf_engines"] == engines

        created = client.post(
            "/api/lectures/process",
            data={"title": "Real PDF Lecture", "notes_text": "Eigenvalues and eigenvectors."},
        ).json()

        pdf_resp = client.get(f"/api/lectures/{created['id']}/pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        assert len(pdf_resp.content) > 500
        assert pdf_resp.content.startswith(b"%PDF-")


def test_frontend_index_contains_pipeline_controls_and_katex(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "test.db",
        artifacts_dir=tmp_path / "artifacts",
    )
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        for token in (
            "katex.min.css",
            "katex.min.js",
            "process-form",
            "download-pdf-btn",
            "Lecture History",
            "DeepSeek",
            "ex-FAINT",
        ):
            assert token in html
        assert "ILMUcode" not in html
