"""Unit tests for JinjaLecturePDFExporter, Jinja2 template rendering, and PDF engines."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.pdf_exporter import (
    JinjaLecturePDFExporter,
    PDFExportError,
    PDFExportOptions,
    _EngineUnavailableError,
    resolve_image_ref,
)
from backend.schemas import LectureRecord

# Valid 1x1 transparent PNG
MINIMAL_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def _sample_record(
    *,
    tldr: str = "Covers DFA scanning, LL(1) parsing, and common exam pitfalls.",
    image_refs: list[str] | None = None,
) -> LectureRecord:
    now = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    return LectureRecord(
        id="lec-pdf-001",
        created_at=now,
        updated_at=now,
        title="Compilers: Lexical & Syntax Analysis",
        tldr=tldr,
        source={
            "slides_filename": "compilers_04.pdf",
            "slides_format": "pdf",
            "slide_count": 20,
            "audio_filename": "compilers_04.m4a",
            "audio_duration_seconds": 185.0,
            "language": "en",
            "course_name": "COMP3002 Compilers",
            "lecturer": "Dr. Tan",
        },
        blocks=[
            {
                "heading": "Deterministic Finite Automata",
                "summary": "Scanners recognize longest valid prefixes in linear time.",
                "key_points": [
                    "Maximal munch resolves prefix ambiguity",
                    "Priority order breaks ties between keywords and identifiers",
                ],
                "slide_refs": [2, 3],
                "image_refs": image_refs if image_refs is not None else ["slide_001.png"],
                "latex_formulas": [r"\delta: Q \times \Sigma \to Q"],
            }
        ],
        glossary=[
            {
                "term": "Maximal Munch",
                "definition": "Consume the longest prefix matching any token pattern.",
                "slide_or_context": "Slide 3",
            }
        ],
        exam_traps=[
            {
                "trap": "Forgetting to eliminate direct left recursion before LL(1).",
                "why_it_matters": "Top-down predictive parsers loop infinitely on left-recursive rules.",
                "slide_refs": [11],
            }
        ],
        quiz=[
            {
                "question": "What happens if an LL(1) grammar has left recursion?",
                "options": [
                    "Top-down parser enters infinite recursion",
                    "DFA minimization fails",
                ],
                "correct_index": 0,
                "explanation": "Predictive expansion keeps choosing the same non-terminal without advancing input.",
            }
        ],
    )


def test_render_html_includes_all_sections_and_print_css(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "slide_001.png").write_bytes(MINIMAL_PNG_BYTES)

    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)
    html = exporter.render_html(_sample_record())

    assert "Compilers: Lexical &amp; Syntax Analysis" in html
    assert "COMP3002 Compilers" in html
    assert "Dr. Tan" in html
    assert "Covers DFA scanning, LL(1) parsing, and common exam pitfalls." in html
    assert "@page" in html
    assert "break-inside: avoid;" in html
    assert "Slide 2" in html
    assert "data:image/png;base64," in html
    assert r"\delta: Q \times \Sigma \to Q" in html
    assert "Maximal Munch" in html
    assert "Forgetting to eliminate direct left recursion before LL(1)." in html
    assert "What happens if an LL(1) grammar has left recursion?" in html
    assert "Quiz Answer Key" not in html


def test_render_html_respects_options_and_escapes_html(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "slide_001.png").write_bytes(MINIMAL_PNG_BYTES)

    record = _sample_record(tldr='<script>alert("xss")</script> Summary note.')
    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)

    hidden_html = exporter.render_html(
        record,
        PDFExportOptions(
            include_glossary=False,
            include_exam_traps=False,
            include_quiz=False,
            include_images=False,
            theme="dark",
            page_size="Letter",
            margin_mm=20,
        ),
    )

    assert "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;" in hidden_html
    assert "<script>alert" not in hidden_html
    assert "size: Letter;" in hidden_html
    assert "margin: 20mm;" in hidden_html
    assert "data:image/png;base64," not in hidden_html
    assert "<h2>Glossary</h2>" not in hidden_html
    assert "Exam Traps" not in hidden_html
    assert "Mini Quiz" not in hidden_html

    answers_html = exporter.render_html(
        record,
        PDFExportOptions(include_quiz=True, include_quiz_answers=True),
    )
    assert "Quiz Answer Key" in answers_html
    assert "Predictive expansion keeps choosing the same non-terminal" in answers_html


def test_image_refs_handles_missing_file_and_blocks_path_traversal(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    secret_file = tmp_path / "secret.png"
    secret_file.write_bytes(MINIMAL_PNG_BYTES)

    for bad_ref in ("../secret.png", "/etc/passwd", "missing_slide.png", "bad\x00ref.png"):
        resolved = resolve_image_ref(bad_ref, artifacts_dir)
        assert resolved.available is False
        assert resolved.data_uri is None

    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)
    record = _sample_record(image_refs=["../secret.png", "missing_slide.png"])
    html = exporter.render_html(record)

    assert "data:image/png;base64," not in html
    assert "Image unavailable:" in html
    assert "Path traversal blocked" in html
    assert "Image file not found" in html


def test_export_raises_when_no_engine_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = JinjaLecturePDFExporter()

    def _unavailable(*args: object, **kwargs: object) -> Path:
        raise _EngineUnavailableError("engine missing")

    monkeypatch.setattr(exporter, "_render_with_weasyprint", _unavailable)
    monkeypatch.setattr(exporter, "_render_with_playwright", _unavailable)

    with pytest.raises(PDFExportError, match="No PDF rendering engine is available"):
        exporter.export(_sample_record(), tmp_path / "out.pdf")


def test_export_wraps_engine_failure_and_validates_pdf_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = JinjaLecturePDFExporter()
    out_pdf = tmp_path / "nested" / "lecture.pdf"

    def _crash(*args: object, **kwargs: object) -> Path:
        raise PDFExportError("render crash")

    monkeypatch.setattr(exporter, "_render_with_weasyprint", _crash)
    with pytest.raises(PDFExportError, match="render crash"):
        exporter.export(
            _sample_record(),
            out_pdf,
            PDFExportOptions(engine="weasyprint"),
        )

    def _bad_bytes(html: str, dest: Path, opts: PDFExportOptions) -> Path:
        dest.write_bytes(b"<html>not a pdf</html>")
        return dest

    monkeypatch.setattr(exporter, "_render_with_weasyprint", _bad_bytes)
    with pytest.raises(PDFExportError, match="not a valid PDF"):
        exporter.export(
            _sample_record(),
            out_pdf,
            PDFExportOptions(engine="weasyprint"),
        )

    def _good_pdf(html: str, dest: Path, opts: PDFExportOptions) -> Path:
        assert "%PDF-" not in html[:10]
        dest.write_bytes(b"%PDF-1.4\n%fake-test-pdf\n%%EOF\n")
        return dest

    monkeypatch.setattr(exporter, "_render_with_weasyprint", _good_pdf)
    result = exporter.export(
        _sample_record(),
        out_pdf,
        PDFExportOptions(engine="weasyprint"),
    )
    assert result == out_pdf
    assert out_pdf.is_file()
    assert out_pdf.read_bytes().startswith(b"%PDF-")


def test_export_auto_falls_back_to_second_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = JinjaLecturePDFExporter()
    out_pdf = tmp_path / "fallback.pdf"

    def _no_weasyprint(*args: object, **kwargs: object) -> Path:
        raise _EngineUnavailableError("weasyprint missing libs")

    def _playwright_ok(html: str, dest: Path, opts: PDFExportOptions) -> Path:
        dest.write_bytes(b"%PDF-1.7\n%%EOF\n")
        return dest

    monkeypatch.setattr(exporter, "_render_with_weasyprint", _no_weasyprint)
    monkeypatch.setattr(exporter, "_render_with_playwright", _playwright_ok)

    result = exporter.export(_sample_record(), out_pdf, PDFExportOptions(engine="auto"))
    assert result == out_pdf
    assert out_pdf.read_bytes().startswith(b"%PDF-")


def test_export_real_pdf_when_engine_available(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "slide_001.png").write_bytes(MINIMAL_PNG_BYTES)

    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)
    if not exporter.available_engines():
        pytest.skip("Neither WeasyPrint nor Playwright runtime is available on this host")

    out_pdf = tmp_path / "real_lecture.pdf"
    try:
        result = exporter.export(_sample_record(), out_pdf)
    except PDFExportError as exc:
        if "No PDF rendering engine is available" in str(exc):
            pytest.skip(str(exc))
        raise

    assert result == out_pdf
    data = out_pdf.read_bytes()
    assert len(data) > 500
    assert data.startswith(b"%PDF-")
