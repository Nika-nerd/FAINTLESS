"""Unit tests for PDFSlideParser, PPTXSlideParser, and parser selection."""

from __future__ import annotations

import base64
from pathlib import Path

import fitz
import pytest
from pptx import Presentation
from pptx.util import Inches

from backend.parsers import (
    PDFSlideParser,
    PPTXSlideParser,
    SlideParserError,
    get_slide_parser,
)

# Valid 1x1 transparent PNG
MINIMAL_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def test_pdf_parser_extracts_text_and_renders_pngs(tmp_path: Path) -> None:
    pdf_path = tmp_path / "lecture_sample.pdf"
    artifacts_dir = tmp_path / "artifacts_pdf"

    doc = fitz.open()
    page1 = doc.new_page(width=640, height=480)
    page1.insert_text((72, 72), "Gradient Descent\nMinimizing loss with iterative updates.")
    page2 = doc.new_page(width=640, height=480)
    page2.insert_text((72, 72), "Regularization\nL1 promotes sparsity while L2 shrinks weights.")
    doc.save(str(pdf_path))
    doc.close()

    parser = PDFSlideParser(render_dpi=72)
    deck = parser.parse(pdf_path, artifacts_dir)

    assert deck.filename == "lecture_sample.pdf"
    assert deck.format == "pdf"
    assert deck.slide_count == 2
    assert len(deck.slides) == 2

    s1, s2 = deck.slides
    assert s1.slide_number == 1
    assert s1.title == "Gradient Descent"
    assert "Minimizing loss" in s1.text
    assert len(s1.images) == 1
    assert s1.images[0].slide_number == 1
    assert s1.images[0].width and s1.images[0].width > 0
    assert s1.images[0].height and s1.images[0].height > 0
    assert (artifacts_dir / s1.images[0].image_ref).is_file()

    assert s2.slide_number == 2
    assert s2.title == "Regularization"
    assert "sparsity" in s2.text
    assert (artifacts_dir / s2.images[0].image_ref).is_file()


def test_pptx_parser_extracts_text_tables_notes_and_images(tmp_path: Path) -> None:
    pptx_path = tmp_path / "lecture_sample.pptx"
    img_path = tmp_path / "tiny.png"
    img_path.write_bytes(MINIMAL_PNG_BYTES)
    artifacts_dir = tmp_path / "artifacts_pptx"

    prs = Presentation()
    layout_title_content = prs.slide_layouts[1]

    slide1 = prs.slides.add_slide(layout_title_content)
    slide1.shapes.title.text = "Linear Algebra Refresher"
    slide1.placeholders[1].text = "Eigenvalues and eigenvectors\nSpectral theorem overview"

    table_shape = slide1.shapes.add_table(2, 2, Inches(1), Inches(3.5), Inches(5), Inches(1.5))
    table = table_shape.table
    table.cell(0, 0).text = "Matrix"
    table.cell(0, 1).text = "Property"
    table.cell(1, 0).text = "Symmetric"
    table.cell(1, 1).text = "Real eigenvalues"

    notes_tf = slide1.notes_slide.notes_text_frame
    notes_tf.text = "Remind students about orthogonal eigenvectors."

    slide2 = prs.slides.add_slide(prs.slide_layouts[5])
    slide2.shapes.title.text = "Visualizing Projections"
    slide2.shapes.add_picture(str(img_path), Inches(1), Inches(2), width=Inches(1), height=Inches(1))

    prs.save(str(pptx_path))

    parser = PPTXSlideParser()
    deck = parser.parse(pptx_path, artifacts_dir)

    assert deck.filename == "lecture_sample.pptx"
    assert deck.format == "pptx"
    assert deck.slide_count == 2
    assert len(deck.slides) == 2

    parsed_s1, parsed_s2 = deck.slides
    assert parsed_s1.slide_number == 1
    assert parsed_s1.title == "Linear Algebra Refresher"
    assert "Eigenvalues and eigenvectors" in parsed_s1.text
    assert "Matrix | Property" in parsed_s1.text
    assert "Symmetric | Real eigenvalues" in parsed_s1.text
    assert parsed_s1.speaker_notes == "Remind students about orthogonal eigenvectors."
    assert parsed_s1.images == []

    assert parsed_s2.slide_number == 2
    assert parsed_s2.title == "Visualizing Projections"
    assert len(parsed_s2.images) == 1
    extracted = parsed_s2.images[0]
    assert extracted.slide_number == 2
    assert extracted.width == 1
    assert extracted.height == 1
    assert (artifacts_dir / extracted.image_ref).is_file()


def test_get_slide_parser_selection_and_errors(tmp_path: Path) -> None:
    assert isinstance(get_slide_parser(Path("slides.pdf")), PDFSlideParser)
    assert isinstance(get_slide_parser("SLIDES.PDF"), PDFSlideParser)
    assert isinstance(get_slide_parser(Path("deck.pptx")), PPTXSlideParser)
    assert isinstance(get_slide_parser("DECK.PPTX"), PPTXSlideParser)

    with pytest.raises(SlideParserError):
        get_slide_parser(Path("notes.docx"))

    with pytest.raises(SlideParserError):
        get_slide_parser(Path("no_extension"))

    missing_pdf = tmp_path / "missing.pdf"
    with pytest.raises(SlideParserError):
        PDFSlideParser().parse(missing_pdf, tmp_path / "out")

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a pdf")
    with pytest.raises(SlideParserError):
        PDFSlideParser().parse(corrupt_pdf, tmp_path / "out_pdf")

    corrupt_pptx = tmp_path / "corrupt.pptx"
    corrupt_pptx.write_bytes(b"not a pptx")
    with pytest.raises(SlideParserError):
        PPTXSlideParser().parse(corrupt_pptx, tmp_path / "out_pptx")
