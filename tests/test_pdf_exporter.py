"""Unit tests for JinjaLecturePDFExporter, Jinja2 template rendering, and PDF engines."""

from __future__ import annotations

import base64
import builtins
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import fitz
import pytest

from backend.pdf_exporter import (
    IMAGE_METADATA_FILENAME,
    JinjaLecturePDFExporter,
    PDFExportError,
    PDFExportOptions,
    _EngineUnavailableError,
    _ensure_macos_library_path,
    format_image_caption,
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


def test_ensure_macos_library_path_adds_homebrew_and_ignores_non_darwin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    homebrew_lib = tmp_path / "opt_homebrew_lib"
    local_lib = tmp_path / "usr_local_lib"
    homebrew_lib.mkdir()
    local_lib.mkdir()

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("DYLD_FALLBACK_LIBRARY_PATH", raising=False)

    updated = _ensure_macos_library_path((str(homebrew_lib), str(local_lib)))
    assert updated == f"{homebrew_lib}:{local_lib}:/usr/lib"
    assert os.environ["DYLD_FALLBACK_LIBRARY_PATH"] == updated

    # Calling again is idempotent (no duplicate directories)
    assert _ensure_macos_library_path((str(homebrew_lib), str(local_lib))) == updated

    # Existing custom entries stay at the front
    monkeypatch.setenv("DYLD_FALLBACK_LIBRARY_PATH", "/custom/lib")
    preserved = _ensure_macos_library_path((str(homebrew_lib), str(local_lib)))
    assert preserved == f"/custom/lib:{homebrew_lib}:{local_lib}"

    # Non-darwin platforms are untouched
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DYLD_FALLBACK_LIBRARY_PATH", raising=False)
    assert _ensure_macos_library_path((str(homebrew_lib), str(local_lib))) is None
    assert "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ


def test_weasyprint_oserror_message_does_not_leak_internal_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = JinjaLecturePDFExporter()
    real_import = builtins.__import__

    def _mock_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "weasyprint":
            raise OSError(
                "cannot load library 'libgobject-2.0-0': dlopen(/Users/secret/path/lib.dylib)"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _mock_import)

    with pytest.raises(PDFExportError) as exc_info:
        exporter.export(
            _sample_record(),
            tmp_path / "out.pdf",
            PDFExportOptions(engine="weasyprint"),
        )

    msg = str(exc_info.value)
    assert "WeasyPrint native libraries" in msg
    assert "/Users/secret" not in msg
    assert "dlopen" not in msg


def test_format_image_caption_humanizes_slide_and_figure_filenames() -> None:
    assert format_image_caption("slide_008_img_01.jpg") == "Slide 8 — Figure 1"
    assert format_image_caption("slide_001.png") == "Slide 1"
    assert format_image_caption("slide_04_loss_surface.png") == "Slide 4 — Loss Surface"
    assert (
        format_image_caption(
            "slide_008_img_01.jpg",
            slide_title="Backpropagation",
            caption_hint="Picture 3",
        )
        == "Slide 8 — Figure 1: Backpropagation"
    )
    assert (
        format_image_caption(
            "slide_008_img_01.jpg",
            slide_title="Backpropagation",
            caption_hint="Loss contour plot",
        )
        == "Slide 8 — Figure 1: Loss contour plot"
    )
    assert format_image_caption("custom_chart.png") == "custom_chart.png"


def test_render_html_pagination_rules_and_figure_layout(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "slide_008_img_01.jpg").write_bytes(MINIMAL_PNG_BYTES)
    (artifacts_dir / "slide_008_img_02.jpg").write_bytes(MINIMAL_PNG_BYTES)
    (artifacts_dir / IMAGE_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "slide_008_img_01.jpg": {
                    "slide_number": 8,
                    "slide_title": "Syntax Trees",
                    "caption_hint": "Picture 1",
                }
            }
        ),
        encoding="utf-8",
    )

    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)

    single_html = exporter.render_html(_sample_record(image_refs=["slide_008_img_01.jpg"]))
    note_block_css = re.search(r"\.note-block\s*\{[^}]*\}", single_html)
    assert note_block_css is not None
    assert "break-inside: avoid" not in note_block_css.group(0)

    block_header_css = re.search(r"\.block-header\s*\{[^}]*\}", single_html)
    assert block_header_css is not None
    assert "break-inside: avoid;" in block_header_css.group(0)
    assert "break-after: avoid;" in block_header_css.group(0)

    for selector in (
        r"\.figure-card\s*\{",
        r"\.key-points li\s*\{",
        r"\.formula-box\s*\{",
        r"\.exam-trap-card\s*\{",
        r"\.quiz-item\s*\{",
        r"table tr,\s*\.glossary-table tr\s*\{",
    ):
        match = re.search(selector + r"[^}]*\}", single_html)
        assert match is not None, f"Missing CSS block for {selector}"
        assert "break-inside: avoid;" in match.group(0)

    assert "display: table-header-group;" in single_html
    assert "figure-cell" not in single_html
    assert "is-pair-row" not in single_html
    assert '<div class="slide-images-container">' in single_html
    assert "<figcaption class=\"figure-caption\">Slide 8 — Figure 1: Syntax Trees</figcaption>" in single_html

    multi_html = exporter.render_html(
        _sample_record(image_refs=["slide_008_img_01.jpg", "slide_008_img_02.jpg"])
    )
    assert '<div class="slide-images-container">' in multi_html
    assert "Slide 8 — Figure 2" in multi_html


def test_real_pdf_page1_contains_study_notes_without_empty_gap(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "slide_001.png").write_bytes(MINIMAL_PNG_BYTES)
    (artifacts_dir / "slide_002_img_01.jpg").write_bytes(MINIMAL_PNG_BYTES)

    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)
    if not exporter.available_engines():
        pytest.skip("No PDF rendering engine is available on this host")

    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    blocks = [
        {
            "heading": f"Section {idx}: Core Compiler Phases & Guarantees",
            "summary": (
                "Detailed analysis of lexical scanning, predictive parsing tables, AST construction, "
                "and semantic type-checking invariants across multi-pass translation pipelines. "
            )
            * 4,
            "key_points": [
                f"Key insight {idx}.1 explaining token precedence and maximal munch behavior.",
                f"Key insight {idx}.2 covering grammar transformations and LL(1) lookahead sets.",
                f"Key insight {idx}.3 summarizing symbol table scoping and error recovery.",
            ],
            "slide_refs": [idx],
            "image_refs": ["slide_001.png"] if idx == 1 else (["slide_002_img_01.jpg"] if idx == 2 else []),
            "latex_formulas": [r"\text{FIRST}(\alpha) \cap \text{FOLLOW}(A) = \emptyset"],
        }
        for idx in range(1, 5)
    ]
    record = LectureRecord(
        id="lec-dense-001",
        created_at=now,
        updated_at=now,
        title="Compilers: Dense Multi-Page Layout Verification",
        tldr="End-to-end overview of scanning, LL(1) parsing, semantic checks, and IR lowering.",
        source={
            "slides_filename": "compilers_full.pdf",
            "slides_format": "pdf",
            "slide_count": 24,
            "language": "en",
            "course_name": "COMP3002",
            "lecturer": "Dr. Tan",
        },
        blocks=blocks,
        glossary=[
            {
                "term": f"Compiler Term {i}",
                "definition": "Concise definition covering grammar rules, derivations, and ambiguity.",
                "slide_or_context": f"Slide {i}",
            }
            for i in range(1, 9)
        ],
        exam_traps=[
            {
                "trap": f"Exam Trap {i}: Confusing FIRST and FOLLOW sets during table construction.",
                "why_it_matters": "Nullable non-terminals require FOLLOW set entries for epsilon transitions.",
                "slide_refs": [i, i + 1],
            }
            for i in range(1, 4)
        ],
        quiz=[
            {
                "question": f"Question {i}: Which condition guarantees an LL(1) grammar has no conflicts?",
                "options": [
                    "Disjoint FIRST sets and disjoint FIRST/FOLLOW when nullable",
                    "Right-recursive productions only",
                ],
                "correct_index": 0,
                "explanation": "Disjoint lookahead sets ensure deterministic single-token prediction.",
            }
            for i in range(1, 4)
        ],
    )

    out_pdf = tmp_path / "dense_lecture.pdf"
    exporter.export(record, out_pdf)

    data = out_pdf.read_bytes()
    assert data.startswith(b"%PDF-")

    doc = fitz.open(str(out_pdf))
    try:
        assert len(doc) >= 1
        page1_text = doc[0].get_text("text")
        assert "Compilers: Dense Multi-Page Layout Verification" in page1_text
        assert "Study Notes" in page1_text
        assert "Section 1: Core Compiler Phases & Guarantees" in page1_text
    finally:
        doc.close()


def test_real_pdf_figures_do_not_overlap_text_or_clip_captions(tmp_path: Path) -> None:
    from PIL import Image

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    Image.new("RGB", (1200, 800), (40, 90, 160)).save(artifacts_dir / "slide_001.png")
    Image.new("RGB", (800, 1100), (160, 70, 90)).save(artifacts_dir / "slide_002_img_01.jpg")
    Image.new("RGB", (1400, 700), (50, 130, 95)).save(artifacts_dir / "slide_002_img_02.jpg")
    Image.new("RGB", (1000, 750), (120, 100, 50)).save(artifacts_dir / "slide_003_img_01.jpg")

    exporter = JinjaLecturePDFExporter(artifacts_dir=artifacts_dir)
    if not exporter.available_engines():
        pytest.skip("No PDF rendering engine is available on this host")

    now = datetime(2026, 12, 4, 1, 0, tzinfo=timezone.utc)
    blocks = [
        {
            "heading": "Single Landscape Slide Figure",
            "summary": "Covers single-figure full-width layout below bullet points. " * 4,
            "key_points": [
                f"Point 1.{j}: Concrete metric 64-bit / 1024 bytes and platform example."
                for j in range(1, 6)
            ],
            "slide_refs": [1],
            "image_refs": ["slide_001.png"],
            "latex_formulas": [],
        },
        {
            "heading": "Paired Figures with Portrait Aspect",
            "summary": "Covers paired 2-column table-row figure placement without overlap. " * 4,
            "key_points": [
                f"Point 2.{j}: Binary representation 0/1 and hardware detail."
                for j in range(1, 5)
            ],
            "slide_refs": [2],
            "image_refs": ["slide_002_img_01.jpg", "slide_002_img_02.jpg"],
            "latex_formulas": [],
        },
        {
            "heading": "Three Figures Across Two Rows",
            "summary": "Covers multi-row figures (pair row + trailing single row). " * 3,
            "key_points": [
                f"Point 3.{j}: Multi-device comparison across server and laptop."
                for j in range(1, 5)
            ],
            "slide_refs": [3],
            "image_refs": ["slide_002_img_01.jpg", "slide_002_img_02.jpg", "slide_003_img_01.jpg"],
            "latex_formulas": [],
        },
    ]
    record = LectureRecord(
        id="lec-fig-layout-001",
        created_at=now,
        updated_at=now,
        title="Figure Flow & Caption Bounds Verification",
        tldr="Verifies non-overlapping slide images, bullets, and captions across pages.",
        source={
            "slides_filename": "figures.pdf",
            "slides_format": "pdf",
            "slide_count": 3,
            "language": "en",
        },
        blocks=blocks,
    )

    out_pdf = tmp_path / "figures_flow.pdf"
    exporter.export(record, out_pdf)

    data = out_pdf.read_bytes()
    assert data.startswith(b"%PDF-")

    doc = fitz.open(str(out_pdf))
    try:
        assert len(doc) >= 2
        total_images = 0
        seen_captions: dict[str, tuple[int, float, float]] = {}
        expected_captions = (
            "Slide 1",
            "Slide 2 — Figure 1",
            "Slide 2 — Figure 2",
            "Slide 3 — Figure 1",
        )
        # Printable vertical bounds inside 16mm (~45.35pt) A4 margins
        top_bound = 40.0
        for pno, page in enumerate(doc, 1):
            bottom_bound = page.rect.height - 40.0
            imgs = page.get_image_info(xrefs=True)
            total_images += len(imgs)
            text_blocks = page.get_text("blocks")
            img_rects = [fitz.Rect(im["bbox"]) for im in imgs]

            for img_rect in img_rects:
                assert top_bound <= img_rect.y0 < img_rect.y1 <= bottom_bound
                assert 40.0 <= img_rect.x0 < img_rect.x1 <= page.rect.width - 40.0
                for tb in text_blocks:
                    txt_rect = fitz.Rect(tb[:4])
                    inter = img_rect & txt_rect
                    assert inter.is_empty or inter.get_area() <= 1.0

            for tb in text_blocks:
                txt = tb[4].strip()
                txt_y0, txt_y1 = tb[1], tb[3]
                for cap in expected_captions:
                    if txt == cap:
                        assert top_bound <= txt_y0 < txt_y1 <= bottom_bound
                        assert any(ir.y1 <= txt_y0 + 1.0 for ir in img_rects)
                        seen_captions[cap] = (pno, txt_y0, txt_y1)

        assert total_images == 6
        for cap in expected_captions:
            assert cap in seen_captions, f"Caption {cap!r} was not rendered unclipped"
    finally:
        doc.close()
